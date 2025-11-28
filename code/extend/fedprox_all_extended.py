#!/usr/bin/env python
# -*- coding: utf-8 -*-

# ============================================================
# FedProx Extended — MU, STRAG, C sweep + Individual PNG
# Full Version (Part 1/3)
# ============================================================

import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms
from datasets import load_dataset
import matplotlib.pyplot as plt
from shakespeare_leaf import build_shakespeare_leaf

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("[INFO] Device:", device)


# ------------------------------------------------------------
# Utility: get/set model params
# ------------------------------------------------------------
def get_model_params(model: nn.Module):
    return [p.data.clone() for p in model.parameters()]


def set_model_params(model: nn.Module, params):
    for p, w in zip(model.parameters(), params):
        p.data = w.clone()


# ------------------------------------------------------------
# FedProx Local Train (with Prox Term)
# ------------------------------------------------------------
def local_train_fedprox(model,
                        global_params,
                        loader,
                        epochs,
                        lr,
                        mu):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    global_tensors = [w.to(device) for w in global_params]
    last_loss = 0.0

    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)

            # Prox term
            if mu > 0:
                prox = 0.0
                for w, w0 in zip(model.parameters(), global_tensors):
                    prox += ((w - w0) ** 2).sum()
                loss = loss + (mu / 2.0) * prox

            loss.backward()
            optimizer.step()
            last_loss = loss.item()

    return last_loss


# ------------------------------------------------------------
# Federated Training Loop (w/ detailed logging)
# ------------------------------------------------------------
def federated_training(clients,
                       model_fn,
                       rounds,
                       frac,
                       local_epochs,
                       lr,
                       mu,
                       straggler_rate,
                       verbose_tag=""):
    """
    detailed log style:
       [μ=0.1]
         Round 40/200 | mu=0.1000, strag=50% | loss=0.1419
    """
    client_ids = list(clients.keys())
    num_clients = len(client_ids)
    m = max(1, int(frac * num_clients))

    global_model = model_fn().to(device)
    losses = []

    print(f"\n[{verbose_tag}]")

    for r in range(1, rounds + 1):
        selected = np.random.choice(client_ids, m, replace=False)

        global_params = get_model_params(global_model)
        new_params_accum = [torch.zeros_like(w) for w in global_params]

        loss_sum = 0.0
        used = 0

        for cid in selected:
            loader = clients[cid]

            # straggler?
            if np.random.rand() < straggler_rate:
                epochs = 1
            else:
                epochs = local_epochs

            local_model = model_fn().to(device)
            set_model_params(local_model, global_params)

            last_loss = local_train_fedprox(
                local_model, global_params,
                loader, epochs, lr, mu
            )

            loss_sum += last_loss
            used += 1

            local_params = get_model_params(local_model)
            for acc, lp in zip(new_params_accum, local_params):
                acc += lp

        # FedAvg aggregation
        for p, acc in zip(global_model.parameters(), new_params_accum):
            p.data = acc / used

        avg_loss = loss_sum / used
        losses.append(avg_loss)

        # ---- detailed progress log every 40 rounds ----
        if r % max(1, rounds // 5) == 0:
            print(f"  Round {r}/{rounds} | mu={mu:.4f}, "
                  f"strag={int(straggler_rate*100)}% | loss={avg_loss:.4f}")

    print(f"  Round {rounds}/{rounds} | mu={mu:.4f}, "
          f"strag={int(straggler_rate*100)}% | loss={losses[-1]:.4f}")

    return losses
# ============================================================
# Part 2/3 — Dataset Builders + Models + Save Plot + Experiments
# ============================================================


# ------------------------------------------------------------
# Plot util (with Final Loss printed on graph)
# ------------------------------------------------------------
def save_plot(loss_list, title, filename):
    final_loss = loss_list[-1]

    plt.figure(figsize=(6,4))
    x = np.arange(1, len(loss_list) + 1)
    plt.plot(x, loss_list, label=title)

    plt.title(title)
    plt.xlabel("# Rounds")
    plt.ylabel("Train Loss")
    plt.grid(True, alpha=0.3)

    # 🔹 범례는 오른쪽 위
    plt.legend(loc="upper right")

    # 🔹 Final 텍스트는 왼쪽 위에 따로 배치 (범례 안 가리게)
    plt.text(
        0.02, 0.95,                # ⬅ axes 기준 (x, y) → 왼쪽 위 근처
        f"Final = {final_loss:.4f}",
        transform=plt.gca().transAxes,
        fontsize=11,
        bbox=dict(facecolor='white', alpha=0.7)
    )

    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    print(f"[SAVE] {filename}")
    plt.close()


# ------------------------------------------------------------
# Synthetic dataset
# ------------------------------------------------------------
class SyntheticLinear(nn.Module):
    def __init__(self, dim=60):
        super().__init__()
        self.fc = nn.Linear(dim, 2)

    def forward(self, x):
        return self.fc(x)


def build_synthetic_clients(K=30, n=200, dim=60, alpha=0.5):
    print("[Synthetic] building...")
    clients = {}

    w_star = np.random.randn(dim)

    for cid in range(K):
        shift = np.random.randn(dim) * alpha
        bias = np.random.randn() * alpha

        xs, ys = [], []
        for _ in range(n):
            x = np.random.randn(dim) + shift
            logit = np.dot(x, w_star) + bias
            p = 1 / (1 + np.exp(-logit))
            y = 1 if np.random.rand() < p else 0
            xs.append(x.astype(np.float32))
            ys.append(y)

        X = torch.tensor(np.stack(xs), dtype=torch.float32)
        Y = torch.tensor(np.array(ys), dtype=torch.long)
        loader = DataLoader(TensorDataset(X, Y), batch_size=32, shuffle=True)
        clients[cid] = loader
    return clients, 2


# ------------------------------------------------------------
# MNIST / EMNIST / FEMNIST-like
# ------------------------------------------------------------
BATCH_SIZE_VISION = 32
ALPHA_DIR = 0.5
NUM_CLIENTS_VISION = 50

def dirichlet_partition(labels, num_clients, alpha):
    num_classes = int(labels.max()) + 1
    label_indices = []
    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        np.random.shuffle(idx)
        label_indices.append(idx)

    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx = label_indices[c]
        weights = np.random.dirichlet([alpha]*num_clients)
        counts = (weights * len(idx)).astype(int)
        diff = len(idx) - counts.sum()
        for i in range(diff):
            counts[i % num_clients] += 1

        start = 0
        for i in range(num_clients):
            cnt = counts[i]
            client_indices[i].extend(idx[start:start+cnt])
            start += cnt

    return client_indices


def build_mnist_clients():
    print("[MNIST] building...")
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    dataset = datasets.MNIST("./data", train=True, download=True, transform=tf)
    labels = np.array(dataset.targets)

    client_idxs = dirichlet_partition(labels, NUM_CLIENTS_VISION, ALPHA_DIR)
    clients = {}
    for cid, idxs in enumerate(client_idxs):
        loader = DataLoader(Subset(dataset, idxs),
                            batch_size=BATCH_SIZE_VISION, shuffle=True)
        clients[cid] = loader
    return clients, 10


def build_emnist_letters_clients():
    print("[EMNIST-letters] building...")
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    dataset = datasets.EMNIST("./data", split="letters",
                              train=True, download=True, transform=tf)
    labels = np.array(dataset.targets)
    client_idxs = dirichlet_partition(labels, NUM_CLIENTS_VISION, ALPHA_DIR)

    clients = {}
    for cid, idxs in enumerate(client_idxs):
        loader = DataLoader(Subset(dataset, idxs), batch_size=32, shuffle=True)
        clients[cid] = loader
    return clients, len(dataset.classes)


def build_femnist_like_clients():
    print("[FEMNIST-like] building...")
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    dataset = datasets.EMNIST("./data", split="balanced",
                              train=True, download=True, transform=tf)
    labels = np.array(dataset.targets)
    client_idxs = dirichlet_partition(labels, NUM_CLIENTS_VISION, ALPHA_DIR)

    clients = {}
    for cid, idxs in enumerate(client_idxs):
        loader = DataLoader(Subset(dataset, idxs), batch_size=32, shuffle=True)
        clients[cid] = loader
    return clients, len(dataset.classes)


# CNN model for MNIST/EMNIST
class SimpleCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 28, 28)
            h = torch.relu(self.conv1(dummy))
            h = torch.relu(self.conv2(h))
            h = torch.max_pool2d(h, 2)
            flat = h.numel()

        self.fc1 = nn.Linear(flat, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(torch.relu(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)
# ============================================================
# Part 3/3 — Sent140 / Shakespeare / prepare_dataset / MU/STRAG/C / MAIN
# ============================================================


# ------------------------------------------------------------
# Sent140 federated dataset (binary classification)
# ------------------------------------------------------------
MAX_SEQ_LEN = 32
VOCAB_SIZE = 20000
TOTAL_TRAIN = 40783
NUM_CLIENTS_SENT = 772

def tokenize(t):
    return t.lower().split()


def build_vocab_no_sort(texts, max_vocab=VOCAB_SIZE, min_freq=2):
    freq = {}
    for t in texts:
        for w in tokenize(t):
            freq[w] = freq.get(w, 0) + 1

    words = []
    counts = []
    for w, c in freq.items():
        if c >= min_freq:
            words.append(w)
            counts.append(c)

    k = max_vocab - 2
    chosen = []
    for _ in range(k):
        max_idx = -1
        max_val = -1
        for i in range(len(counts)):
            if counts[i] > max_val:
                max_val = counts[i]
                max_idx = i
        if max_idx == -1 or max_val <= 0:
            break
        chosen.append(words[max_idx])
        counts[max_idx] = -1

    vocab = {"<PAD>": 0, "<UNK>": 1}
    idx = 2
    for w in chosen:
        vocab[w] = idx
        idx += 1
    return vocab


def encode_text(t, vocab):
    toks = tokenize(t)
    ids = []
    for i in range(min(len(toks), MAX_SEQ_LEN)):
        token = toks[i]
        ids.append(vocab.get(token, 1))
    while len(ids) < MAX_SEQ_LEN:
        ids.append(0)
    return ids


class Sent140Net(nn.Module):
    def __init__(self, vocab_size, embed_dim=50, hidden=64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.fc2 = nn.Linear(hidden, 2)

    def forward(self, x):
        emb = self.embed(x)
        pooled = emb.mean(dim=1)
        h = torch.relu(self.fc1(pooled))
        return self.fc2(h)


def build_sent140_clients():
    print("[Sent140] loading...")
    ds = load_dataset("stanfordnlp/sentiment140", "sentiment140")
    train = ds["train"]

    idxs = np.random.permutation(len(train))[:TOTAL_TRAIN + 5000]

    texts = []
    labels = []

    for i in idxs:
        r = train[int(i)]
        texts.append(r["text"])
        labels.append(1 if r["sentiment"] > 0 else 0)

    labels = np.array(labels, dtype=np.int64)

    print("[Sent140] building vocab...")
    vocab = build_vocab_no_sort(texts)

    print("[Sent140] encoding...")
    encoded = np.stack([encode_text(t, vocab) for t in texts])

    x_train = encoded[:TOTAL_TRAIN]
    y_train = labels[:TOTAL_TRAIN]

    per_client = TOTAL_TRAIN // NUM_CLIENTS_SENT
    clients = {}
    for cid in range(NUM_CLIENTS_SENT):
        s = cid * per_client
        e = (cid + 1) * per_client if cid < NUM_CLIENTS_SENT - 1 else TOTAL_TRAIN
        X = torch.tensor(x_train[s:e], dtype=torch.long)
        Y = torch.tensor(y_train[s:e], dtype=torch.long)
        clients[cid] = DataLoader(TensorDataset(X, Y),
                                  batch_size=16,
                                  shuffle=True)

    print("[Sent140] clients =", len(clients))
    return clients, len(vocab)


# ------------------------------------------------------------
# Shakespeare LEAF Dataset
# ------------------------------------------------------------
class ShakespeareRNN(nn.Module):
    def __init__(self, vocab_size, embed=32, hidden=64, layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed)
        self.lstm = nn.LSTM(embed, hidden, num_layers=layers, batch_first=True)
        self.fc = nn.Linear(hidden, vocab_size)

    def forward(self, x):
        h = self.embed(x)
        out, _ = self.lstm(h)
        out = out[:, -1, :]
        return self.fc(out)


def build_shakespeare_clients():
    print("[Shakespeare] loading LEAF...")
    loaders, sizes, vocab_size, stoi, itos = build_shakespeare_leaf(
        max_clients=100, min_samples=20, batch_size=16)

    clients = {}
    for cid, loader in enumerate(loaders):
        clients[cid] = loader

    print(f"[Shakespeare] num_clients={len(clients)}, vocab={vocab_size}")
    return clients, vocab_size


# ------------------------------------------------------------
# prepare_dataset() returns config dictionary
# ------------------------------------------------------------
def prepare_dataset(name):
    if name == "synthetic":
        clients, num_classes = build_synthetic_clients()
        def m(): return SyntheticLinear()
        return dict(
            clients=clients, model_fn=m,
            rounds=200, lr=0.05, mu=0.01,
            frac=0.3, local_epochs=5)

    if name == "mnist":
        clients, nc = build_mnist_clients()
        def m(): return SimpleCNN(1, nc)
        return dict(
            clients=clients, model_fn=m,
            rounds=100, lr=0.05, mu=0.01,
            frac=0.2, local_epochs=5)

    if name == "emnist_letters":
        clients, nc = build_emnist_letters_clients()
        def m(): return SimpleCNN(1, nc)
        return dict(
            clients=clients, model_fn=m,
            rounds=100, lr=0.05, mu=0.01,
            frac=0.2, local_epochs=5)

    if name == "femnist_like":
        clients, nc = build_femnist_like_clients()
        def m(): return SimpleCNN(1, nc)
        return dict(
            clients=clients, model_fn=m,
            rounds=200, lr=0.05, mu=0.01,
            frac=0.2, local_epochs=5)

    if name == "sent140":
        clients, vocab = build_sent140_clients()
        def m(): return Sent140Net(vocab)
        return dict(
            clients=clients, model_fn=m,
            rounds=800, lr=0.1, mu=0.01,
            frac=10 / NUM_CLIENTS_SENT,
            local_epochs=10)

    if name == "shakespeare":
        clients, vocab = build_shakespeare_clients()
        def m(): return ShakespeareRNN(vocab)
        return dict(
            clients=clients, model_fn=m,
            rounds=40, lr=0.003, mu=0.01,
            frac=0.3, local_epochs=1)

    raise ValueError(name)


# ------------------------------------------------------------
# MU sweep (individual PNG)
# ------------------------------------------------------------
def run_exp_mu(name, cfg):
    mu_list = {
        "synthetic": [0.0, 0.001, 0.01, 0.05, 0.1],
        "mnist": [0.0, 0.001, 0.01, 0.05, 0.1],
        "emnist_letters": [0.0, 0.001, 0.01, 0.05, 0.1],
        "femnist_like": [0.0, 0.001, 0.01, 0.05, 0.1],
        "sent140": [0.0, 0.0005, 0.001, 0.005, 0.01],
        "shakespeare": [0.0, 0.001, 0.005, 0.01],
    }[name]

    print(f"\n==== MU SWEEP ({name}) ====")
    strag = 0.5

    for mu in mu_list:
        verbose = f"μ={mu}"
        losses = federated_training(
            cfg["clients"], cfg["model_fn"],
            cfg["rounds"], cfg["frac"],
            cfg["local_epochs"], cfg["lr"],
            mu, strag, verbose)

        fname = f"mu_{name}_mu{mu}.png"
        title = f"{name} | μ={mu} | straggler=50%"
        save_plot(losses, title, fname)


# ------------------------------------------------------------
# Straggler sweep (individual PNG)
# ------------------------------------------------------------
def run_exp_strag(name, cfg):
    strag_list = [0.0, 0.3, 0.5, 0.7, 0.9]
    mu = cfg["mu"]

    print(f"\n==== STRAG SWEEP ({name}) ====")

    for s in strag_list:
        verbose = f"straggler={int(s*100)}%"
        losses = federated_training(
            cfg["clients"], cfg["model_fn"],
            cfg["rounds"], cfg["frac"],
            cfg["local_epochs"], cfg["lr"],
            mu, s, verbose)

        fname = f"strag_{name}_{int(s*100)}pct.png"
        title = f"{name} | straggler={int(s*100)}%"
        save_plot(losses, title, fname)


# ------------------------------------------------------------
# C sweep (individual PNG)
# ------------------------------------------------------------
def run_exp_c(name, cfg):
    if name == "sent140":
        c_list = [0.1, cfg["frac"], 0.3, 0.5]
    else:
        c_list = [0.1, cfg["frac"], 0.3, 0.5]

    mu = cfg["mu"]
    strag = 0.5

    print(f"\n==== C SWEEP ({name}) ====")

    for c in c_list:
        verbose = f"C={c:.4f}"  # C를 소수점 4자리로 포맷팅
        losses = federated_training(
            cfg["clients"], cfg["model_fn"],
            cfg["rounds"], c,
            cfg["local_epochs"], cfg["lr"],
            mu, strag, verbose)

        fname = f"c_{name}_{c:.4f}.png"  # 파일 이름에서도 C 값 정확히 반영
        title = f"{name} | C={c:.4f}"
        save_plot(losses, title, fname)

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",
                        type=str,
                        required=True,
                        choices=["synthetic", "mnist",
                                 "emnist_letters", "femnist_like",
                                 "sent140", "shakespeare"])
    parser.add_argument("--exp",
                        type=str,
                        required=True,
                        choices=["baseline", "mu", "strag", "c", "all_no_base"])
    args = parser.parse_args()

    print(f"\n[RUN] dataset={args.dataset} | exp={args.exp}")

    cfg = prepare_dataset(args.dataset)

    if args.exp == "mu":
        run_exp_mu(args.dataset, cfg)
    elif args.exp == "strag":
        run_exp_strag(args.dataset, cfg)
    elif args.exp == "c":
        run_exp_c(args.dataset, cfg)
    elif args.exp == "all_no_base":
        print("\n==== Running MU + STRAG + C ====")
        run_exp_mu(args.dataset, cfg)
        run_exp_strag(args.dataset, cfg)
        run_exp_c(args.dataset, cfg)
    else:
        raise ValueError("baseline excluded (per requirement)")


if __name__ == "__main__":
    main()
