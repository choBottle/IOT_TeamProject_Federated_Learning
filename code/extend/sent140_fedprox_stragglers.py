import copy
import math
import random
import re
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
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

# 연합 학습 설정 (논문 그림 비슷하게)
NUM_ROUNDS = 800          # 800 라운드
FRAC = 0.1                # 매 라운드 참여 비율 C
LOCAL_EPOCHS_FAST = 5     # non-straggler local epochs
LOCAL_EPOCHS_SLOW = 1     # straggler local epochs
BATCH_SIZE = 32
LR = 0.5                  # 살짝 큰 LR → 초기 loss ~1.5 부근
MU_FEDPROX = 0.01         # FedProx μ (>0)

MAX_SEQ_LEN = 50          # 트윗 길이 잘라내기
VOCAB_SIZE = 2000         # 네 로그에서 나온 vocab size 맞춤

# ============================================================
# 0) 유틸
# ============================================================

def tokenize(text):
    # 아주 간단한 토크나이저 (공백 + 알파벳/숫자만)
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    return tokens


def build_vocab(texts, vocab_size):
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    most_common = counter.most_common(vocab_size - 2)  # PAD, UNK 빼고
    stoi = {"<PAD>": 0, "<UNK>": 1}
    for i, (w, _) in enumerate(most_common, start=2):
        stoi[w] = i
    itos = {i: w for w, i in stoi.items()}
    return stoi, itos


def encode(text, stoi):
    tokens = tokenize(text)
    ids = []
    for tok in tokens:
        ids.append(stoi.get(tok, 1))  # UNK=1
    # 길이 맞추기
    if len(ids) < MAX_SEQ_LEN:
        ids = ids + [0] * (MAX_SEQ_LEN - len(ids))
    else:
        ids = ids[:MAX_SEQ_LEN]
    return ids


def smooth_curve(xs, alpha=0.9):
    """지수 이동 평균(EMA) → 논문처럼 부드러운 곡선."""
    if len(xs) == 0:
        return xs
    smoothed = []
    v = xs[0]
    for x in xs:
        v = alpha * v + (1 - alpha) * x
        smoothed.append(v)
    return smoothed


# ============================================================
# 1) 데이터셋 정의
# ============================================================

class Sent140ClientDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================
# 2) 모델 정의 (간단한 BoW + Linear)
# ============================================================

class BoWSentimentModel(nn.Module):
    """
    - Embedding → sequence 평균 → Linear(2)
    - 아주 얕은 모델: FedProx 논문 실험과 비슷한 구조 (복잡 X)
    """
    def __init__(self, vocab_size, emb_dim=50, num_classes=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.fc = nn.Linear(emb_dim, num_classes)

    def forward(self, x):
        # x: (B, L)
        emb = self.emb(x)               # (B, L, D)
        mean_emb = emb.mean(dim=1)      # (B, D)
        out = self.fc(mean_emb)         # (B, 2)
        return out


# ============================================================
# 3) Sent140 로드 & 클라이언트 분할
# ============================================================

def load_federated_sent140():
    print("=== Loading Sentiment140 from HuggingFace ===")
    ds = load_dataset(
        "stanfordnlp/sentiment140",
        split="train",
        trust_remote_code=True
    )

    texts = [ex["text"] for ex in ds]
    users = [ex["user"] for ex in ds]
    labels = [0 if ex["sentiment"] == 0 else 1 for ex in ds]

    print(f"Loaded {len(texts)} samples.")

    stoi, itos = build_vocab(texts, VOCAB_SIZE)
    print(f"Vocab size: {len(stoi)} (target={VOCAB_SIZE})")

    X_all = [encode(t, stoi) for t in texts]
    y_all = labels

    # user 기준으로 모으기
    user_to_indices = defaultdict(list)
    for idx, u in enumerate(users):
        user_to_indices[u].append(idx)

    # ★ 상위 N명만 사용 (트윗 많이 쓴 유저 위주로)
    TARGET_CLIENTS = 800   # 772 비슷하게 맞추는 값
    all_clients = [(u, idxs) for u, idxs in user_to_indices.items()]

    # 트윗 많이 쓴 순서대로 정렬
    all_clients.sort(key=lambda x: len(x[1]), reverse=True)

    # 상위 TARGET_CLIENTS 명만 사용
    clients = all_clients[:TARGET_CLIENTS]

    sample_counts = [len(idxs) for _, idxs in clients]
    print(f"Clients (user-based) = {len(clients)}")
    print(f"  mean samples per client = {np.mean(sample_counts):.1f}")
    print(f"  min / max samples per client = {np.min(sample_counts)} / {np.max(sample_counts)}")

    return X_all, y_all, clients


# ============================================================
# 4) 로컬 학습 루틴
# ============================================================

def local_train_fedavg(global_model, client_dataset, local_epochs, lr):
    """
    FedAvg / FedProx(mu=0) 공통 로컬 학습
    """
    model = copy.deepcopy(global_model)
    model.to(device)
    model.train()

    loader = DataLoader(client_dataset, batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    total_loss = 0.0
    total_count = 0

    for _ in range(local_epochs):
        for X, y in loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = y.size(0)
            total_loss += loss.item() * bs
            total_count += bs

    avg_loss = total_loss / max(1, total_count)
    return model.cpu().state_dict(), avg_loss, total_count


def local_train_fedprox(global_model, client_dataset, local_epochs, lr, mu):
    """
    FedProx(mu>0) 로컬 학습
    f(w) + (mu/2) * ||w - w_global||^2
    """
    model = copy.deepcopy(global_model)
    model.to(device)
    model.train()

    global_params = {k: v.clone().detach().to(device) for k, v in global_model.state_dict().items()}

    loader = DataLoader(client_dataset, batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    total_loss = 0.0
    total_count = 0

    for _ in range(local_epochs):
        for X, y in loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(X)
            ce_loss = criterion(logits, y)

            prox_term = 0.0
            for (name, param) in model.named_parameters():
                prox_term += ((param - global_params[name]) ** 2).sum()

            loss = ce_loss + (mu / 2.0) * prox_term
            loss.backward()
            optimizer.step()

            bs = y.size(0)
            total_loss += ce_loss.item() * bs   # 기록은 CE loss만
            total_count += bs

    avg_loss = total_loss / max(1, total_count)
    return model.cpu().state_dict(), avg_loss, total_count


def aggregate(global_model, local_states, local_counts):
    """
    샘플 수로 가중 평균
    """
    new_state = copy.deepcopy(global_model.state_dict())
    total = sum(local_counts)
    if total == 0:
        return new_state

    for k in new_state.keys():
        new_state[k] = sum(
            (local_states[i][k] * (local_counts[i] / total)
             for i in range(len(local_states)))
        )
    return new_state


# ============================================================
# 5) 전체 실험 (한 straggler 비율에 대해)
# ============================================================

def run_experiment_straggler_ratio(X_all, y_all, clients, strag_ratio):
    """
    strag_ratio: 0.0 / 0.5 / 0.9 등
    return: (fedavg_losses, fedprox0_losses, fedproxmu_losses)
    """
    num_clients = len(clients)
    m = max(1, int(FRAC * num_clients))

    # 세 알고리즘의 글로벌 모델 각각
    global_fedavg = BoWSentimentModel(VOCAB_SIZE).to(device)
    global_fedprox0 = BoWSentimentModel(VOCAB_SIZE).to(device)
    global_fedproxmu = BoWSentimentModel(VOCAB_SIZE).to(device)

    fedavg_losses = []
    fedprox0_losses = []
    fedproxmu_losses = []

    print(f"\n======= Straggler: {strag_ratio} =======")

    for rnd in range(1, NUM_ROUNDS + 1):
        # 1) 이번 라운드 참여할 클라이언트 선택
        selected = np.random.choice(num_clients, m, replace=False)

        # 어떤 클라이언트가 straggler가 될지
        num_strag = int(strag_ratio * m)
        strag_indices = set(selected[:num_strag])  # 앞쪽 몇 명
        # 나머지는 fast client

        # 공통: 클라이언트별 데이터셋 미리 만들기
        client_datasets = {}
        client_sizes = {}
        for cid in selected:
            _, idxs = clients[cid]
            Xc = [X_all[i] for i in idxs]
            yc = [y_all[i] for i in idxs]
            ds = Sent140ClientDataset(Xc, yc)
            client_datasets[cid] = ds
            client_sizes[cid] = len(yc)

        # ---------------- FedAvg ----------------
        local_states = []
        local_counts = []
        loss_sum = 0.0
        count_sum = 0

        for cid in selected:
            ds = client_datasets[cid]
            local_epochs = LOCAL_EPOCHS_SLOW if cid in strag_indices else LOCAL_EPOCHS_FAST
            state, loss_c, n_c = local_train_fedavg(global_fedavg, ds, local_epochs, LR)
            local_states.append(state)
            local_counts.append(n_c)
            loss_sum += loss_c * n_c
            count_sum += n_c

        if count_sum > 0:
            fedavg_losses.append(loss_sum / count_sum)
        else:
            fedavg_losses.append(0.0)

        new_state = aggregate(global_fedavg, local_states, local_counts)
        global_fedavg.load_state_dict(new_state)

        # ---------------- FedProx (mu=0) == FedAvg objective ----------------
        local_states = []
        local_counts = []
        loss_sum = 0.0
        count_sum = 0

        for cid in selected:
            ds = client_datasets[cid]
            local_epochs = LOCAL_EPOCHS_SLOW if cid in strag_indices else LOCAL_EPOCHS_FAST
            state, loss_c, n_c = local_train_fedavg(global_fedprox0, ds, local_epochs, LR)
            local_states.append(state)
            local_counts.append(n_c)
            loss_sum += loss_c * n_c
            count_sum += n_c

        if count_sum > 0:
            fedprox0_losses.append(loss_sum / count_sum)
        else:
            fedprox0_losses.append(0.0)

        new_state = aggregate(global_fedprox0, local_states, local_counts)
        global_fedprox0.load_state_dict(new_state)

        # ---------------- FedProx(mu>0) ----------------
        local_states = []
        local_counts = []
        loss_sum = 0.0
        count_sum = 0

        for cid in selected:
            ds = client_datasets[cid]
            local_epochs = LOCAL_EPOCHS_SLOW if cid in strag_indices else LOCAL_EPOCHS_FAST
            state, loss_c, n_c = local_train_fedprox(global_fedproxmu, ds, local_epochs, LR, MU_FEDPROX)
            local_states.append(state)
            local_counts.append(n_c)
            loss_sum += loss_c * n_c
            count_sum += n_c

        if count_sum > 0:
            fedproxmu_losses.append(loss_sum / count_sum)
        else:
            fedproxmu_losses.append(0.0)

        new_state = aggregate(global_fedproxmu, local_states, local_counts)
        global_fedproxmu.load_state_dict(new_state)

        # 로그 (논문처럼 너무 자주 안 찍고, 대략 40 round마다 한 번씩)
        if rnd % 40 == 0 or rnd == 1:
            print(f"Round {rnd}/{NUM_ROUNDS}  Strag {strag_ratio}")
            print(f"   FedAvg    | loss={fedavg_losses[-1]:.4f}")
            print(f"   FedProx0  | loss={fedprox0_losses[-1]:.4f}")
            print(f"   FedProxMu | loss={fedproxmu_losses[-1]:.4f}")
            print("----------------------------------------")

    return fedavg_losses, fedprox0_losses, fedproxmu_losses


# ============================================================
# 6) 메인: straggler 0 / 0.5 / 0.9 한 번에 돌리고 그림 그리기
# ============================================================

def main():
    X_all, y_all, clients = load_federated_sent140()

    strag_list = [0.0, 0.5, 0.9]

    results = {}
    for s in strag_list:
        fa, f0, fm = run_experiment_straggler_ratio(X_all, y_all, clients, s)
        results[s] = (fa, f0, fm)

    # ---------------- 그림 그리기 ----------------
    plt.figure(figsize=(4, 10))

    for idx, s in enumerate(strag_list, start=1):
        fa, f0, fm = results[s]

        # EMA smoothing → 논문 그림 느낌
        fa_s = smooth_curve(fa, alpha=0.9)
        f0_s = smooth_curve(f0, alpha=0.9)
        fm_s = smooth_curve(fm, alpha=0.9)

        plt.subplot(3, 1, idx)
        plt.title("Sent140" if idx == 1 else "")

        rounds = np.arange(1, NUM_ROUNDS + 1)

        # 논문 스타일: FedAvg(핑크 점선), FedProx0(주황 점선), FedProxMu(파랑 실선) 비슷하게
        plt.plot(rounds, fm_s, label="FedProx (mu>0)", color="#00bcd4", linewidth=2.0)
        plt.plot(rounds, fa_s, label="FedAvg", color="#ff66cc", linestyle="--", linewidth=1.5)
        plt.plot(rounds, f0_s, label="FedProx (mu=0)", color="#ff9800", linestyle=":", linewidth=1.5)

        if idx == 3:
            plt.xlabel("# Rounds")

        plt.xlim(0, NUM_ROUNDS)
        plt.ylim(0.0, max(max(fa_s), max(f0_s), max(fm_s)) * 1.2)
        if idx == 1:
            plt.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("sent140_fedprox_stragglers.png", dpi=200)
    plt.show()
    print("[SAVE] sent140_fedprox_stragglers.png")


if __name__ == "__main__":
    main()
