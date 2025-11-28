import math
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# ============================================================
# 공통 설정
# ============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if device == "cuda":
    torch.cuda.manual_seed_all(SEED)

STRAGGLERS = [0.0, 0.5, 0.9]  # 0%, 50%, 90%
ALGOS = {
    "FedAvg": {"use_prox": False, "mu": 0.0},
    "FedProx(mu=0)": {"use_prox": True, "mu": 0.0},
    "FedProx(mu>0)": {"use_prox": True, "mu": 0.01},  # 논문 μ≈0.01 수준
}


# ============================================================
# 모델 정의
# ============================================================
class SyntheticMLP(nn.Module):
    def __init__(self, input_dim=60, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        # x: (B, 60)
        return self.net(x)


class SimpleCNN(nn.Module):
    """MNIST / EMNIST용 간단 CNN"""

    def __init__(self, num_classes: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ============================================================
# Federated utilities
# ============================================================
def get_model_params(model: nn.Module):
    return [p.detach().cpu().clone() for p in model.parameters()]


def set_model_params(model: nn.Module, params):
    for p, q in zip(model.parameters(), params):
        p.data = q.to(p.device).data.clone()


def federated_train(
    model_fn,
    client_loaders,
    rounds: int,
    straggler_rate: float,
    algo_name: str,
    mu: float,
    C: float = 0.1,
    local_epochs: int = 1,
    lr: float = 0.01,
):
    """
    간단 FedAvg / FedProx 구현
    - model_fn: 새 모델을 반환하는 함수
    - client_loaders: 각 client별 DataLoader 리스트
    """
    num_clients = len(client_loaders)
    m = max(1, int(C * num_clients))

    global_model = model_fn().to(device)
    global_params = get_model_params(global_model)

    ce_loss = nn.CrossEntropyLoss(reduction="sum")  # 합으로 모아서 평균 계산

    train_losses = []

    for r in range(rounds):
        # ---- 클라이언트 선택 + straggler 반영 ----
        selected = np.random.choice(num_clients, m, replace=False)
        num_active = max(1, int((1.0 - straggler_rate) * len(selected)))
        active_clients = selected[:num_active]

        local_solutions = []
        total_samples = 0

        # ---- 로컬 학습 ----
        for cid in active_clients:
            model = model_fn().to(device)
            set_model_params(model, global_params)
            opt = optim.SGD(model.parameters(), lr=lr)

            loader = client_loaders[cid]
            n = len(loader.dataset)
            total_samples += n

            # FedProx용 global 파라미터 (prox term 계산에 사용)
            global_params_device = [p.to(device) for p in global_params]

            for _ in range(local_epochs):
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad()
                    out = model(x)
                    loss = ce_loss(out, y)

                    if ALGOS[algo_name]["use_prox"] and mu > 0.0:
                        prox = 0.0
                        for w, w0 in zip(model.parameters(), global_params_device):
                            prox = prox + ((w - w0) ** 2).sum()
                        loss = loss + (mu / 2.0) * prox

                    loss.backward()
                    opt.step()

            new_params = get_model_params(model)
            local_solutions.append((n, new_params))

        # ---- 서버에서 가중 평균 ----
        new_global = []
        for i in range(len(global_params)):
            agg = 0.0
            for n, params in local_solutions:
                agg = agg + n * params[i]
            agg = agg / float(total_samples)
            new_global.append(agg)

        global_params = new_global
        set_model_params(global_model, global_params)

        # ---- Training loss 계산 (선택된 클라이언트 기준) ----
        with torch.no_grad():
            total_loss = 0.0
            total_count = 0
            for cid in active_clients:
                for x, y in client_loaders[cid]:
                    x, y = x.to(device), y.to(device)
                    out = global_model(x)
                    loss = ce_loss(out, y)
                    total_loss += loss.item()
                    total_count += y.size(0)
        train_losses.append(total_loss / total_count)

        print(
            f"[{algo_name}] round {r+1}/{rounds}, strag={int(straggler_rate*100)}%, "
            f"train_loss={train_losses[-1]:.4f}"
        )

    return train_losses


# ============================================================
# 데이터셋 생성
# ============================================================
def build_synthetic(num_clients=100, dim=60, num_classes=10, samples_per_client=200):
    """
    간단 synthetic: 공통 W를 기준으로 softmax 분류
    """
    W_true = torch.randn(dim, num_classes)

    client_loaders = []
    for _ in range(num_clients):
        x = torch.randn(samples_per_client, dim)
        logits = x @ W_true
        y = torch.argmax(logits, dim=1)
        ds = TensorDataset(x, y)
        loader = DataLoader(ds, batch_size=32, shuffle=True)
        client_loaders.append(loader)

    return client_loaders, dim, num_classes


def partition_dirichlet(dataset, num_clients=100, alpha=0.5, batch_size=32):
    """
    label 분포를 Dirichlet(α)로 나눠서 non-IID partition
    """
    targets = np.array(dataset.targets)
    num_classes = int(targets.max() + 1)
    idxs = np.arange(len(dataset))

    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx_c = idxs[targets == c]
        np.random.shuffle(idx_c)
        proportions = np.random.dirichlet(alpha * np.ones(num_clients))
        # class c 전체를 clients에 비율대로 분배
        proportions = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        splits = np.split(idx_c, proportions)
        for cid, idx_split in enumerate(splits):
            client_indices[cid].extend(idx_split.tolist())

    client_loaders = []
    for cid in range(num_clients):
        sub = Subset(dataset, client_indices[cid])
        loader = DataLoader(sub, batch_size=batch_size, shuffle=True)
        client_loaders.append(loader)

    return client_loaders, num_classes


def build_mnist(num_clients=100, alpha=0.5, batch_size=32):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
        ]
    )
    trainset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    client_loaders, num_classes = partition_dirichlet(
        trainset, num_clients=num_clients, alpha=alpha, batch_size=batch_size
    )
    return client_loaders, num_classes


def build_femnist_like(num_clients=100, alpha=0.5, batch_size=32):
    """
    FEMNIST 대신 EMNIST Balanced 사용 (구조만 비슷하게)
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
        ]
    )
    trainset = datasets.EMNIST(
        "./data",
        split="balanced",
        train=True,
        download=True,
        transform=transform,
    )
    client_loaders, num_classes = partition_dirichlet(
        trainset, num_clients=num_clients, alpha=alpha, batch_size=batch_size
    )
    return client_loaders, num_classes


# ============================================================
# 전체 실험 & 그림 그리기
# ============================================================
def run_dataset_block(
    dataset_name: str,
    build_fn,
    model_fn,
    rounds: int,
    C: float,
    local_epochs: int,
    lr: float,
):
    """
    하나의 데이터셋에 대해
    - straggler 0/50/90
    - FedAvg, FedProx(mu=0), FedProx(mu>0)
    의 training loss curve 계산
    """
    print(f"\n=== {dataset_name} 데이터 준비 ===")
    if dataset_name == "Synthetic":
        client_loaders, dim, num_classes = build_fn()
        model_builder = lambda: model_fn(input_dim=dim, num_classes=num_classes)
    else:
        client_loaders, num_classes = build_fn()
        model_builder = lambda: model_fn(num_classes=num_classes)

    results = {s: {} for s in STRAGGLERS}

    for s in STRAGGLERS:
        for algo_name, cfg in ALGOS.items():
            print(
                f"\n[{dataset_name}] stragglers={int(s*100)}%, algo={algo_name}, rounds={rounds}"
            )
            history = federated_train(
                model_builder,
                client_loaders,
                rounds=rounds,
                straggler_rate=s,
                algo_name=algo_name,
                mu=cfg["mu"],
                C=C,
                local_epochs=local_epochs,
                lr=lr,
            )
            results[s][algo_name] = history

    return results


def plot_all(results_dict, dataset_configs):
    """
    results_dict: {dataset_name: {straggler: {algo_name: [losses...]}}}
    dataset_configs: [(name, rounds), ...]
    """
    num_rows = len(STRAGGLERS)
    num_cols = len(dataset_configs)

    fig, axes = plt.subplots(
        num_rows, num_cols, figsize=(4 * num_cols, 3.5 * num_rows), sharey=False
    )

    if num_rows == 1:
        axes = np.expand_dims(axes, 0)
    if num_cols == 1:
        axes = np.expand_dims(axes, 1)

    algo_style = {
        "FedAvg": {"ls": ":", "lw": 2.0, "color": "orange"},
        "FedProx(mu=0)": {"ls": "--", "lw": 2.0, "color": "magenta"},
        "FedProx(mu>0)": {"ls": "-", "lw": 2.0, "color": "teal"},
    }

    for col, (dname, rounds) in enumerate(dataset_configs):
        for row, s in enumerate(STRAGGLERS):
            ax = axes[row, col]
            data = results_dict[dname][s]

            for algo_name in ALGOS.keys():
                losses = data[algo_name]
                style = algo_style[algo_name]
                xs = np.arange(1, len(losses) + 1)
                label = algo_name if (row == 0) else None
                ax.plot(xs, losses, label=label, **style)

            if row == 0:
                ax.set_title(dname, fontsize=12)
            if col == 0:
                ax.set_ylabel(f"{int(s*100)}% stragglers\nTraining Loss", fontsize=10)
            else:
                ax.set_ylabel("")
            if row == num_rows - 1:
                ax.set_xlabel("# Rounds")
            ax.grid(True, alpha=0.3)

    # 범례는 전체 그림 아래쪽에 한 번만
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=11,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("Federated Optimization in Heterogeneous Networks (PyTorch repro)",
                 fontsize=14, y=1.02)

    plt.tight_layout()
    plt.savefig("fedprox_repro_figure.png", dpi=300, bbox_inches="tight")
    plt.show()


def main():
    # 논문과 비슷한 라운드 수 / 파라미터(너가 필요하면 여기만 조절해도 됨)
    dataset_settings = [
        ("Synthetic", build_synthetic, SyntheticMLP, 200, 1.0, 5, 0.01),
        ("MNIST", build_mnist, SimpleCNN, 100, 0.1, 1, 0.01),
        ("FEMNIST-like(EMNIST)", build_femnist_like, SimpleCNN, 200, 0.1, 1, 0.01),
    ]

    all_results = {}
    plot_configs = []

    for name, build_fn, model_fn, rounds, C, local_epochs, lr in dataset_settings:
        res = run_dataset_block(
            dataset_name=name,
            build_fn=build_fn,
            model_fn=model_fn,
            rounds=rounds,
            C=C,
            local_epochs=local_epochs,
            lr=lr,
        )
        all_results[name] = res
        plot_configs.append((name, rounds))

    plot_all(all_results, plot_configs)


if __name__ == "__main__":
    print(f"Using device: {device}")
    main()
