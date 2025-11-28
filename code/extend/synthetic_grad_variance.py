# synthetic_grad_variance.py
# -------------------------------------------------------------
# FedProx 논문 Figure 2 재현용:
#   - Synthetic-IID
#   - Synthetic (0,0)
#   - Synthetic (0.5,0.5)
#   - Synthetic (1,1)
#
# 각 설정마다
#   * FedAvg(FedProx, mu=0)
#   * FedProx(mu>0)
# 에 대해
#   - Training Loss
#   - Variance of Local Gradients
# 을 round 별로 기록해 2×4 패널로 그림.
# -------------------------------------------------------------

import math
import random
from copy import deepcopy
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# ==============================================
# 공통 설정
# ==============================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

K_CLIENTS = 100               # 클라이언트 수
DIM = 60                      # feature 차원
NUM_CLASSES = 10
SAMPLES_PER_CLIENT = 1000
BATCH_SIZE = 32

ROUNDS = 200
LOCAL_EPOCHS = 20             # ★ local epoch 크게 → 차이 확 나게
LR = 0.01
MU_FEDPROX = 0.01             # ★ FedProx proximal 강도

GRAD_BATCH_SIZE = 1024        # gradient 계산용 배치


# ==============================================
# 1) Synthetic Dataset (FedProx Appendix C.1 근사)
# ==============================================
class FedProxSyntheticDataset:
    """
    각 클라이언트 k 에 대해
      x ~ N(v_k, Σ)
      y = argmax(softmax(W_k x))

    - v_k : 클러스터 중심 (통계적 이질성)
    - W_k : weight matrix (클라이언트별 로컬 optimum 차이)
    alpha, beta 를 크게 줄수록 non-IID 가 심해짐.
    """

    def __init__(self, K=K_CLIENTS, alpha=0.0, beta=0.0,
                 iid=False, samples_per_client=SAMPLES_PER_CLIENT):
        self.K = K
        self.alpha = alpha
        self.beta = beta
        self.iid = iid
        self.samples_per_client = samples_per_client

        self.dim = DIM
        self.num_classes = NUM_CLASSES

        self._build()

    def _build(self):
        # 공통 공분산 (diagonal, 감소하는 분산)
        eig = np.array([j ** (-1.2) for j in range(1, self.dim + 1)])
        self.Sigma = np.diag(eig)

        # global weight
        W_global = np.random.normal(0, 1, size=(self.num_classes, self.dim))

        self.client_data = []

        if self.iid:
            # IID: 모든 client 가 같은 v, 같은 W 사용
            v = np.zeros(self.dim)
            W = W_global
            for _ in range(self.K):
                X, y = self._sample_client_data(v, W, self.samples_per_client)
                self.client_data.append((X, y))
            return

        # Non-IID
        for _ in range(self.K):
            # 통계적 이질성 (클러스터 중심)
            u_k = np.random.normal(0, self.alpha, size=self.dim)
            v_k = u_k + np.random.normal(0, 1, size=self.dim)

            # 모델 이질성 (weight perturbation)
            B_k = np.random.normal(0, self.beta,
                                   size=(self.num_classes, self.dim))
            W_k = W_global + B_k

            X, y = self._sample_client_data(v_k, W_k, self.samples_per_client)
            self.client_data.append((X, y))

    def _sample_client_data(self, v, W, n):
        # x ~ N(v, Σ)
        X = np.random.multivariate_normal(mean=v, cov=self.Sigma, size=n)
        # logits = W x
        logits = X @ W.T
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = probs / probs.sum(axis=1, keepdims=True)
        labels = np.array(
            [np.random.choice(self.num_classes, p=p) for p in probs]
        )
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(labels, dtype=torch.long)
        return X_t, y_t

    def get_client_dataset(self, k):
        X, y = self.client_data[k]
        return TensorDataset(X, y)


# ==============================================
# 2) 모델: 간단한 Linear Softmax
# ==============================================
class SimpleLinear(nn.Module):
    def __init__(self, in_dim=DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


# ==============================================
# 3) gradient & variance 계산
# ==============================================
def compute_gradient(model, dataset):
    """
    dataset 전체(or 큰 배치)에 대해 평균 gradient 벡터를 계산
    (no_grad 쓰면 안 됨! autograd 켜져 있어야 함)
    """
    model.zero_grad()
    crit = nn.CrossEntropyLoss()

    loader = DataLoader(dataset, batch_size=GRAD_BATCH_SIZE, shuffle=False)
    total_n = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        loss = crit(logits, yb)
        bs = xb.size(0)
        total_n += bs
        loss.backward()

    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.detach().view(-1))
    g_vec = torch.cat(grads)
    return g_vec / total_n


def variance_of_gradients(model, client_datasets, selected_ids):
    """
    선택된 client 들 각각의 gradient g_k 를 구해서
      Var = 1/m ∑ ||g_k - g_bar||^2
    를 계산.
    """
    grads = []
    for cid in selected_ids:
        g_k = compute_gradient(model, client_datasets[cid]).cpu()
        grads.append(g_k)

    G = torch.stack(grads, dim=0)  # (m, d)
    g_mean = G.mean(dim=0, keepdim=True)
    var = ((G - g_mean) ** 2).sum(dim=1).mean().item()
    return var


# ==============================================
# 4) FedAvg / FedProx 로컬 업데이트 & 라운드
# ==============================================
def local_update(model, dataset, epochs, lr, mu, global_params):
    local_model = deepcopy(model).to(DEVICE)
    opt = torch.optim.SGD(local_model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    global_params = [p.detach() for p in global_params]

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    total_loss = 0.0
    total_n = 0

    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = local_model(xb)
            loss = crit(logits, yb)

            if mu > 0:
                prox = 0.0
                for lp, gp in zip(local_model.parameters(), global_params):
                    prox += ((lp - gp) ** 2).sum()
                loss = loss + 0.5 * mu * prox

            loss.backward()
            opt.step()

            bs = xb.size(0)
            total_loss += loss.item() * bs
            total_n += bs

    avg_loss = total_loss / total_n
    return local_model.state_dict(), avg_loss, total_n


def fed_round(model, client_datasets, lr, mu):
    """
    systems heterogeneity 제거를 위해 모든 client 가
    동일 epoch 수(LOCAL_EPOCHS)로 학습.
    """
    K = len(client_datasets)
    global_params = [p.data.clone() for p in model.parameters()]

    local_states = []
    total_loss = 0.0
    total_n = 0.0

    for k in range(K):
        ds = client_datasets[k]
        sd, loss, n = local_update(
            model, ds, LOCAL_EPOCHS, lr, mu, global_params
        )
        local_states.append((sd, n))
        total_loss += loss * n
        total_n += n

    # 가중 평균
    new_state = {}
    for key in local_states[0][0].keys():
        s = 0.0
        for sd, n in local_states:
            s += sd[key] * (n / total_n)
        new_state[key] = s

    model.load_state_dict(new_state)
    avg_loss = total_loss / total_n
    return model, avg_loss


# ==============================================
# 5) 하나의 설정(alpha,beta,iid)에 대한 전체 실험
# ==============================================
def run_single_setting(name, alpha, beta, iid=False):
    print(f"\n=== {name} (alpha={alpha}, beta={beta}, iid={iid}) ===")

    dataset = FedProxSyntheticDataset(
        K=K_CLIENTS,
        alpha=alpha,
        beta=beta,
        iid=iid,
        samples_per_client=SAMPLES_PER_CLIENT,
    )
    client_datasets = [dataset.get_client_dataset(k)
                       for k in range(K_CLIENTS)]

    # 공통 초기 모델
    base_model = SimpleLinear().to(DEVICE)
    base_state = deepcopy(base_model.state_dict())

    # FedAvg / FedProx 두 알고리즘
    algos = {
        "FedAvg": {
            "mu": 0.0,
            "model": SimpleLinear().to(DEVICE),
            "train_loss": [],
            "grad_var": [],
        },
        "FedProx": {
            "mu": MU_FEDPROX,
            "model": SimpleLinear().to(DEVICE),
            "train_loss": [],
            "grad_var": [],
        },
    }
    for v in algos.values():
        v["model"].load_state_dict(base_state)

    for r in range(1, ROUNDS + 1):
        for key, info in algos.items():
            model = info["model"]
            mu = info["mu"]

            # ★ no_grad 쓰면 안 됨! (autograd 필요)
            ids_all = list(range(K_CLIENTS))
            grad_var = variance_of_gradients(model, client_datasets, ids_all)
            info["grad_var"].append(grad_var)

            # 한 라운드 FedAvg/FedProx 업데이트
            model, avg_loss = fed_round(model, client_datasets, LR, mu)
            info["train_loss"].append(avg_loss)

        if r == 1 or r % 20 == 0:
            print(f"  Round {r}/{ROUNDS} | "
                  f"Loss(FedAvg)={algos['FedAvg']['train_loss'][-1]:.4f}, "
                  f"Loss(FedProx)={algos['FedProx']['train_loss'][-1]:.4f}")

    return algos


# ==============================================
# 6) 메인: 네 가지 설정 + 그래프
# ==============================================
def main():
    settings = [
        ("Synthetic-IID", 0.0, 0.0, True),
        ("Synthetic (0,0)", 0.0, 0.0, False),
        ("Synthetic (0.5,0.5)", 0.5, 0.5, False),
        ("Synthetic (1,1)", 1.0, 1.0, False),
    ]

    all_results = {}

    for name, a, b, iid in settings:
        res = run_single_setting(name, a, b, iid)
        all_results[name] = res

    # -------------------------------
    # 그림 그리기 (2 x 4 패널)
    # -------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(16, 5), sharex="row")

    names_for_plot = [
        "Synthetic-IID",
        "Synthetic (0,0)",
        "Synthetic (0.5,0.5)",
        "Synthetic (1,1)",
    ]

    colors = {
        "FedAvg": ("orange", "--"),
        "FedProx": ("teal", "-"),
    }

    rounds_axis = range(1, ROUNDS + 1)

    # 위: Training Loss
    for j, name in enumerate(names_for_plot):
        ax = axes[0, j]
        res = all_results[name]
        for key in ["FedAvg", "FedProx"]:
            c, ls = colors[key]
            label = "FedAvg (FedProx, μ=0)" if key == "FedAvg" else "FedProx, μ>0"
            ax.plot(
                rounds_axis,
                res[key]["train_loss"],
                color=c,
                linestyle=ls,
                linewidth=1.5,
                label=label,
            )
        ax.set_title(name)
        if j == 0:
            ax.set_ylabel("Training Loss")
            ax.legend(frameon=False, fontsize=9)

    # 아래: Variance of Local Grad.
    for j, name in enumerate(names_for_plot):
        ax = axes[1, j]
        res = all_results[name]
        for key in ["FedAvg", "FedProx"]:
            c, ls = colors[key]
            ax.plot(
                rounds_axis,
                res[key]["grad_var"],
                color=c,
                linestyle=ls,
                linewidth=1.5,
            )
        ax.set_xlabel("# Rounds")
        if j == 0:
            ax.set_ylabel("Variance of Local Grad.")

    fig.suptitle(
        "Federated Optimization in Heterogeneous Networks (Synthetic)",
        fontsize=14,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


if __name__ == "__main__":
    main()
