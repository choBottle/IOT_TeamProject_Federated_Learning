import math
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from shakespeare_leaf import build_shakespeare_leaf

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

print(f"[INFO] Using device: {device}")

# straggler 비율 (논문: 0%, 50%, 90%)
STRAGGLERS = [0.0, 0.5, 0.9]

# 알고리즘 설정
ALGOS = {
    "FedAvg": {"use_prox": False, "mu": 0.0},
    "FedProx(mu=0)": {"use_prox": True, "mu": 0.0},   # prox 코드만 켜져있고 실제론 Avg와 거의 동일
    "FedProx(mu>0)": {"use_prox": True, "mu": 0.01},  # 논문에서 μ≈0.01 수준 사용
}

# ============================================================
# Shakespeare RNN 모델 정의
# ============================================================
class ShakespeareRNN(nn.Module):
    """
    Character-level LSTM Language Model
    - input: (B, T) 정수 인덱스 시퀀스
    - output: (B, vocab_size) 다음 문자 분포
    """

    def __init__(self, vocab_size, embed_dim=32, hidden=64, num_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden, vocab_size)

    def forward(self, x):
        # x: (B, T)
        emb = self.embed(x)          # (B, T, E)
        out, _ = self.lstm(emb)      # (B, T, H)
        out = out[:, -1, :]          # 마지막 step만 사용 (B, H)
        logits = self.fc(out)        # (B, vocab_size)
        return logits


# ============================================================
# Federated utilities
# ============================================================
def get_model_params(model: nn.Module):
    return [p.detach().cpu().clone() for p in model.parameters()]


def set_model_params(model: nn.Module, params):
    for p, q in zip(model.parameters(), params):
        p.data = q.to(p.device).data.clone()


def federated_train_shakespeare(
    model_fn,
    client_loaders,
    rounds: int,
    straggler_rate: float,
    algo_name: str,
    mu: float,
    C: float = 0.3,         # 논문: C=0.1~0.3 정도 사용
    local_epochs: int = 1,
    lr: float = 0.003,      # 논문 FedProx에서 Shakespeare lr=0.003
):
    """
    Shakespeare용 FedAvg / FedProx 학습 루프
    - model_fn: 새 모델을 생성하는 함수
    - client_loaders: 각 client별 DataLoader 리스트
    """
    num_clients = len(client_loaders)
    m = max(1, int(C * num_clients))   # 매 라운드 참여 클라이언트 수

    global_model = model_fn().to(device)
    global_params = get_model_params(global_model)

    ce_loss = nn.CrossEntropyLoss(reduction="sum")  # 총합으로 모았다가 avg

    train_losses = []
    train_accuracies = []

    for r in range(rounds):
        # ---- 1) 클라이언트 샘플링 + straggler 적용 ----
        selected = np.random.choice(num_clients, m, replace=False)
        num_active = max(1, int((1.0 - straggler_rate) * len(selected)))
        active_clients = selected[:num_active]

        local_solutions = []
        total_samples = 0

        # ---- 2) 로컬 학습 ----
        for cid in active_clients:
            model = model_fn().to(device)
            set_model_params(model, global_params)
            opt = optim.SGD(model.parameters(), lr=lr)

            loader = client_loaders[cid]
            n = len(loader.dataset)
            total_samples += n

            # FedProx용 global 파라미터 (prox term)
            global_params_device = [p.to(device) for p in global_params]

            for _ in range(local_epochs):
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad()
                    out = model(x)             # (B, vocab)
                    loss = ce_loss(out, y)     # sum over batch

                    if ALGOS[algo_name]["use_prox"] and mu > 0.0:
                        prox = 0.0
                        for w, w0 in zip(model.parameters(), global_params_device):
                            prox = prox + ((w - w0) ** 2).sum()
                        loss = loss + (mu / 2.0) * prox

                    loss.backward()
                    opt.step()

            new_params = get_model_params(model)
            local_solutions.append((n, new_params))

        # ---- 3) 서버에서 가중 평균 (FedAvg/FedProx 공통) ----
        new_global = []
        for i in range(len(global_params)):
            agg = 0.0
            for n, params in local_solutions:
                agg = agg + n * params[i]
            agg = agg / float(total_samples)
            new_global.append(agg)

        global_params = new_global
        set_model_params(global_model, global_params)

        # ---- 4) Training loss & accuracy (active clients 기준) ----
        with torch.no_grad():
            total_loss = 0.0
            total_count = 0
            total_correct = 0
            for cid in active_clients:
                for x, y in client_loaders[cid]:
                    x, y = x.to(device), y.to(device)
                    out = global_model(x)
                    loss = ce_loss(out, y)
                    total_loss += loss.item()
                    total_count += y.size(0)

                    pred = out.argmax(dim=1)
                    total_correct += (pred == y).sum().item()

        avg_loss = total_loss / total_count
        acc = total_correct / total_count
        train_losses.append(avg_loss)
        train_accuracies.append(acc)

        print(
            f"[{algo_name}] round {r+1}/{rounds}, "
            f"stragg={int(straggler_rate*100)}%, "
            f"loss={avg_loss:.4f}, acc={acc:.4f}"
        )

    return train_losses, train_accuracies


# ============================================================
# 메인: Shakespeare + FedAvg/FedProx 실험 & 그림
# ============================================================
def main():
    # 1) LEAF Shakespeare 원본 데이터 로딩
    print("\n=== Loading LEAF Shakespeare dataset (HuggingFace) ===")
    client_loaders, client_sizes, vocab_size, stoi, itos = build_shakespeare_leaf(
        max_clients=40,    # 최대 100 client 사용
        min_samples=20,     # 너무 작은 client는 제거
        batch_size=16,
    )

    print(f"[Shakespeare] num_clients = {len(client_loaders)}")
    print(f"[Shakespeare] vocab_size = {vocab_size}")

    # 2) 모델 팩토리
    def model_fn():
        return ShakespeareRNN(vocab_size=vocab_size)

    # 3) 실험 파라미터 (논문과 비슷하게)
    rounds = 40
    C = 0.3
    local_epochs = 1
    lr = 0.003

    # 결과 저장: {straggler_rate: {algo_name: (loss_list, acc_list)}}
    all_results = {s: {} for s in STRAGGLERS}

    for s in STRAGGLERS:
        for algo_name, cfg in ALGOS.items():
            print(
                f"\n[RUN] stragglers={int(s*100)}%, algo={algo_name}, "
                f"rounds={rounds}, C={C}, lr={lr}, local_epochs={local_epochs}"
            )
            losses, accs = federated_train_shakespeare(
                model_fn=model_fn,
                client_loaders=client_loaders,
                rounds=rounds,
                straggler_rate=s,
                algo_name=algo_name,
                mu=cfg["mu"],
                C=C,
                local_epochs=local_epochs,
                lr=lr,
            )
            all_results[s][algo_name] = (losses, accs)

    # 4) 그림 그리기 (Training loss vs Rounds)
    fig, axes = plt.subplots(1, len(STRAGGLERS), figsize=(15, 4), sharey=True)

    algo_style = {
        "FedAvg": {"ls": ":", "lw": 2.0, "color": "orange"},
        "FedProx(mu=0)": {"ls": "--", "lw": 2.0, "color": "magenta"},
        "FedProx(mu>0)": {"ls": "-", "lw": 2.0, "color": "teal"},
    }

    for idx, s in enumerate(STRAGGLERS):
        ax = axes[idx] if len(STRAGGLERS) > 1 else axes
        for algo_name in ALGOS.keys():
            losses, accs = all_results[s][algo_name]
            xs = np.arange(1, len(losses) + 1)
            style = algo_style[algo_name]
            label = algo_name
            ax.plot(xs, losses, label=label, **style)

        ax.set_title(f"Shakespeare, {int(s*100)}% stragglers")
        ax.set_xlabel("Rounds")
        if idx == 0:
            ax.set_ylabel("Training Loss")
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, -0.05),
    )
    fig.suptitle("Shakespeare – FedAvg vs FedProx (PyTorch, LEAF data)", fontsize=14)
    plt.tight_layout()
    plt.savefig("shakespeare_fedprox.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
