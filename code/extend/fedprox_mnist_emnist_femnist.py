import copy
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# ============================================================
# 공통 설정
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# 연합 학습 기본 설정 (논문 경향을 보기 위한 값들)
NUM_CLIENTS = 50              # 각 데이터셋 당 클라이언트 수
ROUNDS = 200                   # 라운드 수
FRAC = 0.2                    # 매 라운드 참여 비율 C
LOCAL_EPOCHS = 5              # non-straggler 의 local epoch 수
BATCH_SIZE = 32
LR = 0.05
MU_FEDPROX = 0.01             # FedProx 의 μ (>0)
ALPHA_DIRICHLET = 0.5         # non-IID 정도 (작을수록 더 non-IID)

# ============================================================
# 1) non-IID partition 함수 (Dirichlet 분포 사용)
# ============================================================

def dirichlet_partition(labels, num_clients, alpha):
    """
    각 클래스 별로 Dirichlet(alpha) 비율을 샘플링해서
    client 에 분배하는 non-IID partition.
    labels: numpy array (N,)
    """
    num_classes = int(labels.max()) + 1
    label_indices = [np.where(labels == c)[0] for c in range(num_classes)]

    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idxs = label_indices[c]
        np.random.shuffle(idxs)

        # Dirichlet 로 각 클라이언트 비율 샘플
        proportions = np.random.dirichlet([alpha] * num_clients)
        proportions = (proportions * len(idxs)).astype(int)

        # rounding 오차 보정
        diff = len(idxs) - proportions.sum()
        for i in range(diff):
            proportions[i % num_clients] += 1

        start = 0
        for cid in range(num_clients):
            cnt = proportions[cid]
            client_indices[cid].extend(idxs[start:start + cnt])
            start += cnt

    return client_indices


# ============================================================
# 2) 데이터셋별 클라이언트 묶음 만들기
#    - MNIST
#    - EMNIST "letters"
#    - FEMNIST-like: EMNIST "balanced"
# ============================================================

def build_mnist_clients(alpha=ALPHA_DIRICHLET, num_clients=NUM_CLIENTS):
    print("Building MNIST clients...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = datasets.MNIST(root="./data", train=True,
                               download=True, transform=transform)
    labels = np.array(train_set.targets)
    client_idxs = dirichlet_partition(labels, num_clients, alpha)

    client_loaders = {}
    for cid, idxs in enumerate(client_idxs):
        subset = Subset(train_set, idxs)
        client_loaders[cid] = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)

    num_classes = 10
    return client_loaders, num_classes


def build_emnist_letters_clients(alpha=ALPHA_DIRICHLET, num_clients=NUM_CLIENTS):
    """
    EMNIST letters (26개 알파벳) → EMNIST 실험용
    """
    print("Building EMNIST-letters clients...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = datasets.EMNIST(root="./data", split="letters",
                                train=True, download=True, transform=transform)
    labels = np.array(train_set.targets)
    client_idxs = dirichlet_partition(labels, num_clients, alpha)

    client_loaders = {}
    for cid, idxs in enumerate(client_idxs):
        subset = Subset(train_set, idxs)
        client_loaders[cid] = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)

    num_classes = len(train_set.classes)  # 26
    return client_loaders, num_classes


def build_femnist_like_clients(alpha=ALPHA_DIRICHLET, num_clients=NUM_CLIENTS):
    """
    FEMNIST를 직접 쓰긴 어려우니,
    EMNIST balanced 를 이용해 FEMNIST-like 데이터셋으로 사용.
    (Digit + 문자 포함 47 classes)
    """
    print("Building FEMNIST-like (EMNIST-balanced) clients...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = datasets.EMNIST(root="./data", split="balanced",
                                train=True, download=True, transform=transform)
    labels = np.array(train_set.targets)
    client_idxs = dirichlet_partition(labels, num_clients, alpha)

    client_loaders = {}
    for cid, idxs in enumerate(client_idxs):
        subset = Subset(train_set, idxs)
        client_loaders[cid] = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)

    num_classes = len(train_set.classes)  # 47
    return client_loaders, num_classes


# ============================================================
# 3) 공통 CNN 모델
# ============================================================

class SimpleCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)

        # ⚡ 여기서 CNN 출력 feature size 자동 계산
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 28, 28)
            h = F.relu(self.conv1(dummy))
            h = F.max_pool2d(F.relu(self.conv2(h)), 2)
            flatten_dim = h.numel()

        self.flat_dim = flatten_dim
        self.fc1 = nn.Linear(self.flat_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ============================================================
# 4) FedAvg / FedProx 연합 학습 루프
# ============================================================

def get_model_params(model):
    return [p.data.clone() for p in model.parameters()]


def set_model_params(model, params):
    for p, w in zip(model.parameters(), params):
        p.data = w.clone()


def local_train_fedprox(model, global_params, loader, epochs, lr, mu):
    """
    하나의 client에 대해 FedProx local update 수행
    (mu=0 이면 FedAvg 와 동일)
    """
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    last_loss = 0.0
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)

            # FedProx 정규화 항
            if mu > 0:
                prox_term = 0.0
                for w, w0 in zip(model.parameters(), global_params):
                    prox_term += ((w - w0) ** 2).sum()
                loss = loss + (mu / 2.0) * prox_term

            loss.backward()
            optimizer.step()
            last_loss = loss.item()

    return last_loss


def federated_training(client_loaders,
                       model_fn,
                       rounds,
                       frac,
                       local_epochs,
                       lr,
                       mu,
                       straggler_rate=0.0):
    """
    하나의 알고리즘(FedAvg/FedProx)에 대해 training loss curve 반환
    """
    num_clients = len(client_loaders)
    m = max(1, int(frac * num_clients))

    global_model = model_fn().to(device)
    train_losses = []

    for r in range(1, rounds + 1):
        selected = np.random.choice(range(num_clients), m, replace=False)
        global_params = get_model_params(global_model)

        new_params_accum = [torch.zeros_like(w) for w in global_params]
        loss_sum = 0.0
        used_clients = 0

        for cid in selected:
            loader = client_loaders[cid]
            local_model = model_fn().to(device)
            set_model_params(local_model, global_params)

            # straggler 반영: 일정 확률로 epoch=1 만 돌리게
            if np.random.rand() < straggler_rate:
                epochs = 1
            else:
                epochs = local_epochs

            last_loss = local_train_fedprox(
                local_model, global_params, loader, epochs, lr, mu
            )

            loss_sum += last_loss
            used_clients += 1

            local_params = get_model_params(local_model)
            for acc, lp in zip(new_params_accum, local_params):
                acc += lp

        # FedAvg aggregation
        for p, acc in zip(global_model.parameters(), new_params_accum):
            p.data = acc / used_clients

        avg_loss = loss_sum / used_clients
        train_losses.append(avg_loss)

        if r % max(1, rounds // 5) == 0:
            print(f"  Round {r}/{rounds} | mu={mu:.3f}, strag={int(straggler_rate*100)}% "
                  f"| loss={avg_loss:.4f}")

    return train_losses


# ============================================================
# 5) 전체 실험 실행 & 3×3 Figure 생성
# ============================================================

def run_all():
    # ---------- 데이터셋 3개 준비 ----------
    mnist_clients, mnist_classes = build_mnist_clients()
    def mnist_model(): return SimpleCNN(in_channels=1, num_classes=mnist_classes)

    emnistL_clients, emnistL_classes = build_emnist_letters_clients()
    def emnistL_model(): return SimpleCNN(in_channels=1, num_classes=emnistL_classes)

    femnist_clients, femnist_classes = build_femnist_like_clients()
    def femnist_model(): return SimpleCNN(in_channels=1, num_classes=femnist_classes)

    # ★ 데이터셋별 라운드 수 (논문 감각 맞추기용)
    ROUNDS_MNIST   = 100
    ROUNDS_EMNISTL = 100
    ROUNDS_FEMNIST = 200

    datasets_info = [
        ("MNIST",          mnist_clients,   mnist_model,   ROUNDS_MNIST),
        ("EMNIST-letters", emnistL_clients, emnistL_model, ROUNDS_EMNISTL),
        ("FEMNIST-like",   femnist_clients, femnist_model, ROUNDS_FEMNIST),
    ]

    straggler_rates = [0.0, 0.5, 0.9]
    strag_labels = ["0% stragglers", "50% stragglers", "90% stragglers"]

    # 결과 기록: results[(dataset_name, strag, algo)] = loss list
    results = defaultdict(list)

    # ---------- 학습 루프 ----------
    for ds_name, clients, model_fn, rounds_for_ds in datasets_info:
        print(f"\n=== {ds_name} Experiments ===")

        for s in straggler_rates:
            print(f"\n  >> straggler rate = {int(s*100)}%")

            # FedAvg (mu=0)
            losses_fedavg = federated_training(
                clients,
                model_fn,
                rounds=rounds_for_ds,      # 👈 데이터셋별 round 적용
                frac=FRAC,
                local_epochs=LOCAL_EPOCHS,
                lr=LR,
                mu=0.0,
                straggler_rate=s,
            )
            results[(ds_name, s, "FedAvg")] = losses_fedavg

            # FedProx (mu>0)
            losses_fedprox = federated_training(
                clients,
                model_fn,
                rounds=rounds_for_ds,      # 👈 동일 적용
                frac=FRAC,
                local_epochs=LOCAL_EPOCHS,
                lr=LR,
                mu=MU_FEDPROX,
                straggler_rate=s,
            )
            results[(ds_name, s, "FedProx")] = losses_fedprox

    # ---------- 3×3 그래프 그리기 ----------
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=False, sharey=False)
    fig.suptitle(
        "MNIST / EMNIST-letters / FEMNIST-like — FedAvg vs FedProx\n"
        "(Training Loss, straggler 비율별)", fontsize=14
    )

    dataset_order = ["MNIST", "EMNIST-letters", "FEMNIST-like"]

    for row, s in enumerate(straggler_rates):
        for col, ds_name in enumerate(dataset_order):
            ax = axes[row][col]
            y_fa = np.array(results[(ds_name, s, "FedAvg")])
            y_fp = np.array(results[(ds_name, s, "FedProx")])
            x = np.arange(1, len(y_fa) + 1)

            ax.plot(x, y_fa, linestyle="--", label="FedAvg (μ=0)")
            ax.plot(x, y_fp, linestyle="-",  label=f"FedProx (μ={MU_FEDPROX})")

            if row == 0:
                ax.set_title(ds_name, fontsize=11)
            if col == 0:
                ax.set_ylabel(f"{strag_labels[row]}\nTraining Loss")

            ax.set_xlabel("# Rounds")
            ax.grid(True, alpha=0.3)

            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_name = "figure_mnist_emnist_femnist.png"
    plt.savefig(out_name, dpi=200)
    print(f"\nSaved figure as '{out_name}'")


if __name__ == "__main__":
    run_all()
