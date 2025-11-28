"""
fedprox_all.py

친구에게 이 파일 하나만 보내면 되는 통합 실험 스크립트.

지원 데이터셋:
  - synthetic   : FedProx 논문 Synthetic (토이 버전, α=0.5)
  - mnist       : MNIST (Dirichlet Non-IID, 100 clients)
  - femnist     : EMNIST balanced → FEMNIST 대체
  - shakespeare : Tiny Shakespeare char-level LM
  - sent140     : LEAF Sent140 all_data.json 기반 (각 유저 계정 = client)

각 실험에서
  - 라운드별 **train loss(클라이언트 로컬 평균)** 와
  - 라운드별 **test loss(서버에서 eval)** 를 둘 다 기록해서
  - 그래프 한 장에 train/test 곡선을 같이 그려줍니다.

사용 예시:
  python fedprox_all.py --dataset synthetic
  python fedprox_all.py --dataset mnist
  python fedprox_all.py --dataset femnist
  python fedprox_all.py --dataset shakespeare
  python fedprox_all.py --dataset sent140 --sent140_dir ./leaf/data/sent140/data
"""

import argparse
import copy
import math
import os
import random
import json
import re
from collections import Counter

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import requests
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

# ------------------------------------------------------------
# 공통 설정
# ------------------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# matplotlib 한글 설정 (원하면 제거해도 됨)
matplotlib.rc("font", family="Malgun Gothic")
plt.rcParams["axes.unicode_minus"] = False

# 논문에서 비교하는 알고리즘 목록
STRAGGLERS = [0.0, 0.5, 0.9]
ALGOS = [
    ("FedAvg", 0.0, False),
    ("FedProx (μ=0)", 0.0, True),
    ("FedProx (μ=0.01)", 0.01, True),
]

# ------------------------------------------------------------
# 1. Synthetic 데이터셋 (간단 버전)
# ------------------------------------------------------------

class SyntheticFederatedDataset:
    """
    FedProx 논문 synthetic 환경을 간단히 흉내낸 버전.
    - num_clients 명의 클라이언트
    - 각 클라마다 global weight에 약간의 편차가 있는 logistic regression data
    """

    def __init__(
        self,
        num_clients=100,
        num_features=60,
        num_classes=10,
        samples_per_client=1000,
        alpha=0.5,
    ):
        self.num_clients = num_clients
        self.num_features = num_features
        self.num_classes = num_classes
        self.samples_per_client = samples_per_client
        self.alpha = alpha
        self.client_data = self._build()

    def _build(self):
        client_data = []
        global_w = np.random.randn(self.num_features, self.num_classes)
        global_b = np.random.randn(self.num_classes)

        for _ in range(self.num_clients):
            delta_w = np.random.randn(self.num_features, self.num_classes) * 0.1
            delta_b = np.random.randn(self.num_classes) * 0.1
            w = global_w + delta_w
            b = global_b + delta_b

            x = np.random.randn(self.samples_per_client, self.num_features)

            # Dirichlet으로 class 분포 결정 (Non-IID 느낌)
            class_probs = np.random.dirichlet([self.alpha] * self.num_classes)
            y = np.random.choice(
                self.num_classes, size=self.samples_per_client, p=class_probs
            )

            logits = x @ w + b
            logits += np.random.randn(*logits.shape) * 0.5
            y = np.argmax(logits, axis=1)

            x_t = torch.tensor(x, dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.long)
            ds = TensorDataset(x_t, y_t)
            client_data.append(ds)

        return client_data

    def get_client_dataset(self, cid):
        return self.client_data[cid]

    def num_clients_total(self):
        return self.num_clients


# ------------------------------------------------------------
# 2. MNIST / EMNIST (FEMNIST 대체) — Dirichlet Non-IID 분할
# ------------------------------------------------------------

def dirichlet_partition(targets, num_clients, num_classes, alpha):
    targets = np.array(targets)
    idx_by_class = [np.where(targets == c)[0] for c in range(num_classes)]
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx_c = idx_by_class[c]
        np.random.shuffle(idx_c)
        if len(idx_c) == 0:
            continue

        proportions = np.random.dirichlet([alpha] * num_clients)
        counts = np.floor(proportions * len(idx_c)).astype(int)

        while counts.sum() < len(idx_c):
            i = np.argmax(proportions)
            counts[i] += 1
        while counts.sum() > len(idx_c):
            i = np.argmax(counts)
            if counts[i] > 0:
                counts[i] -= 1

        start = 0
        for cid in range(num_clients):
            cnt = counts[cid]
            if cnt > 0:
                client_indices[cid].extend(idx_c[start : start + cnt])
                start += cnt

    return client_indices


def build_mnist(num_clients=100, alpha=0.5, batch_size=32):
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    base_train = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    base_test = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    num_classes = 10
    targets = base_train.targets
    client_indices = dirichlet_partition(
        targets, num_clients=num_clients, num_classes=num_classes, alpha=alpha
    )

    client_loaders = []
    client_sizes = []
    for cid in range(num_clients):
        idxs = client_indices[cid]
        ds = Subset(base_train, idxs)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        client_loaders.append(loader)
        client_sizes.append(len(ds))

    test_loader = DataLoader(base_test, batch_size=256, shuffle=False)
    return client_loaders, client_sizes, test_loader, num_classes


def build_emnist(num_clients=100, alpha=0.5, batch_size=32):
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    base_train = datasets.EMNIST(
        root="./data", split="balanced", train=True, download=True, transform=transform
    )
    base_test = datasets.EMNIST(
        root="./data", split="balanced", train=False, download=True, transform=transform
    )

    num_classes = len(base_train.classes)
    targets = base_train.targets
    client_indices = dirichlet_partition(
        targets, num_clients=num_clients, num_classes=num_classes, alpha=alpha
    )

    client_loaders = []
    client_sizes = []
    for cid in range(num_clients):
        idxs = client_indices[cid]
        ds = Subset(base_train, idxs)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        client_loaders.append(loader)
        client_sizes.append(len(ds))

    test_loader = DataLoader(base_test, batch_size=256, shuffle=False)
    return client_loaders, client_sizes, test_loader, num_classes


# ------------------------------------------------------------
# 3. Shakespeare (Tiny Shakespeare, char-level LM)
# ------------------------------------------------------------

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)

def download_shakespeare(path="./data/tinyshakespeare.txt"):
    os.makedirs("./data", exist_ok=True)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    print("Downloading Shakespeare corpus...")
    r = requests.get(SHAKESPEARE_URL)
    r.raise_for_status()
    txt = r.text
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


class ShakespeareFederatedDataset:
    def __init__(self, num_clients=100, seq_len=80):
        self.num_clients = num_clients
        self.seq_len = seq_len

        full_text = download_shakespeare()
        chars = sorted(list(set(full_text)))
        self.vocab_size = len(chars)
        self.char2idx = {ch: i for i, ch in enumerate(chars)}
        self.idx2char = {i: ch for ch, i in self.char2idx.items()}

        indices = [self.char2idx[c] for c in full_text]
        indices = np.array(indices, dtype=np.int64)

        split_points = np.linspace(0, len(indices), num_clients + 1, dtype=int)
        self.client_data = []
        for cid in range(num_clients):
            start = split_points[cid]
            end = split_points[cid + 1]
            seq = indices[start:end]
            xs, ys = [], []
            for i in range(0, len(seq) - seq_len):
                xs.append(seq[i : i + seq_len])
                ys.append(seq[i + 1 : i + 1 + seq_len])
            if len(xs) == 0:
                ds = TensorDataset(
                    torch.zeros(1, seq_len, dtype=torch.long),
                    torch.zeros(1, seq_len, dtype=torch.long),
                )
            else:
                xs = torch.tensor(np.stack(xs), dtype=torch.long)
                ys = torch.tensor(np.stack(ys), dtype=torch.long)
                ds = TensorDataset(xs, ys)
            self.client_data.append(ds)

    def get_client_loader(self, cid, batch_size=16):
        return DataLoader(self.client_data[cid], batch_size=batch_size, shuffle=True)

    def num_clients_total(self):
        return self.num_clients


# ------------------------------------------------------------
# 4. Sent140 (LEAF all_data.json 기반)
# ------------------------------------------------------------

TOKEN_PATTERN = re.compile(r"\w+|\S")


def simple_tokenize(text: str):
    text = text.lower()
    return TOKEN_PATTERN.findall(text)


class LeafSent140FederatedDataset:
    """
    LEAF 방식의 Sent140 all_data.json 을 사용하는 Federated Dataset.
    - 각 Twitter user 계정 = 하나의 client
    """

    def __init__(
        self,
        data_dir="./leaf/data/sent140/data",
        max_clients=772,
        min_samples=3,
        max_vocab_size=20000,
        max_len=40,
    ):
        self.data_dir = data_dir
        self.max_len = max_len
        self.max_vocab_size = max_vocab_size

        train_path = self._find_all_data_json("train")
        test_path = self._find_all_data_json("test")

        print(f"[Sent140-LEAF] train json: {train_path}")
        print(f"[Sent140-LEAF] test  json: {test_path}")

        with open(train_path, "r", encoding="utf-8") as f:
            train_json = json.load(f)
        with open(test_path, "r", encoding="utf-8") as f:
            test_json = json.load(f)

        train_users = train_json["users"]
        train_user_data = train_json["user_data"]

        test_users = test_json["users"]
        test_user_data = test_json["user_data"]

        # 1) train 쪽에서 유효한 user 고르기
        self.client_datasets = []
        self.client_sizes = []

        all_texts_for_vocab = []
        selected_users = []

        for u in train_users:
            x_list = train_user_data[u]["x"]
            if len(x_list) < min_samples:
                continue

            selected_users.append(u)
            all_texts_for_vocab.extend(x_list)

            if max_clients is not None and len(selected_users) >= max_clients:
                break

        print(f"[Sent140-LEAF] 사용 client 수: {len(selected_users)}")

        # 2) vocab 생성
        counter = Counter()
        for t in all_texts_for_vocab:
            toks = self._to_tokens(t)
            counter.update(toks)

        # [PAD]=0, [UNK]=1
        self.pad_idx = 0
        self.unk_idx = 1

        most_common = [
            w for w, _ in counter.most_common(self.max_vocab_size - 2)
        ]
        self.word2idx = {w: i + 2 for i, w in enumerate(most_common)}
        self.vocab_size = len(self.word2idx) + 2

        # 3) user별로 client dataset 만들기
        for u in selected_users:
            x_list = train_user_data[u]["x"]
            y_list = train_user_data[u]["y"]

            seqs = []
            labels = []
            for txt, lab in zip(x_list, y_list):
                toks = self._to_tokens(txt)[: self.max_len]
                idxs = [self.word2idx.get(tok, self.unk_idx) for tok in toks]
                if not idxs:
                    idxs = [self.unk_idx]

                if lab in (-1, 0):
                    y = 0
                elif lab in (1, 4):
                    y = 1
                else:
                    y = 1 if lab > 0 else 0

                seqs.append(torch.tensor(idxs, dtype=torch.long))
                labels.append(torch.tensor(y, dtype=torch.long))

            ds_client = list(zip(seqs, labels))
            self.client_datasets.append(ds_client)
            self.client_sizes.append(len(ds_client))

        # 4) test set (global)
        test_seqs = []
        test_labels = []

        for u in test_users:
            x_list = test_user_data[u]["x"]
            y_list = test_user_data[u]["y"]

            for txt, lab in zip(x_list, y_list):
                toks = self._to_tokens(txt)[: self.max_len]
                idxs = [self.word2idx.get(tok, self.unk_idx) for tok in toks]
                if not idxs:
                    idxs = [self.unk_idx]

                if lab in (-1, 0):
                    y = 0
                elif lab in (1, 4):
                    y = 1
                else:
                    y = 1 if lab > 0 else 0

                test_seqs.append(torch.tensor(idxs, dtype=torch.long))
                test_labels.append(torch.tensor(y, dtype=torch.long))

        self.test_dataset = list(zip(test_seqs, test_labels))

    # ------------ 헬퍼들 ------------

    def _find_all_data_json(self, split: str) -> str:
        split_dir = os.path.join(self.data_dir, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"{split_dir} 디렉터리가 없습니다. LEAF sent140 preprocess.sh 실행 여부를 확인하세요."
            )

        candidates = [f for f in os.listdir(split_dir) if f.endswith(".json")]
        if not candidates:
            raise FileNotFoundError(f"{split_dir} 안에 .json 파일이 없습니다.")

        all_data_files = [f for f in candidates if "all_data" in f]
        if all_data_files:
            fname = all_data_files[0]
        else:
            fname = candidates[0]

        return os.path.join(split_dir, fname)

    def _to_tokens(self, raw):
        if isinstance(raw, str):
            return simple_tokenize(raw)
        elif isinstance(raw, list):
            return [str(tok).lower() for tok in raw]
        else:
            return [str(raw).lower()]

    def collate_fn(self, batch):
        seqs, labels = zip(*batch)
        padded = pad_sequence(seqs, batch_first=True, padding_value=self.pad_idx)
        labels = torch.stack(labels)
        return padded, labels

    def get_client_loader(self, cid, batch_size=32):
        ds = self.client_datasets[cid]
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=self.collate_fn,
        )

    def get_test_loader(self, batch_size=512):
        return DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self.collate_fn,
        )

    def num_clients_total(self):
        return len(self.client_datasets)


class Sent140TextModel(nn.Module):
    """
    간단한 텍스트 분류기: Embedding + 평균 pooling + Linear
    (원본 LEAF는 LSTM을 사용하지만 여기서는 경량화)
    """
    def __init__(self, vocab_size, emb_dim=64, num_classes=2, pad_idx=0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.fc = nn.Linear(emb_dim, num_classes)

    def forward(self, x):
        emb = self.embed(x)              # [B, T, D]
        mask = (x != 0).unsqueeze(-1)    # PAD=0
        emb = emb * mask
        lengths = mask.sum(dim=1)
        lengths = torch.clamp(lengths, min=1)
        avg = emb.sum(dim=1) / lengths   # [B, D]
        return self.fc(avg)


def build_leaf_sent140(
    data_dir="./leaf/data/sent140/data",
    max_clients=772,
    min_samples=3,
    max_vocab_size=20000,
    max_len=40,
    batch_size=32,
):
    dataset = LeafSent140FederatedDataset(
        data_dir=data_dir,
        max_clients=max_clients,
        min_samples=min_samples,
        max_vocab_size=max_vocab_size,
        max_len=max_len,
    )

    client_loaders = []
    client_sizes = []

    for cid in range(dataset.num_clients_total()):
        loader = dataset.get_client_loader(cid, batch_size=batch_size)
        client_loaders.append(loader)
        client_sizes.append(dataset.client_sizes[cid])

    test_loader = dataset.get_test_loader(batch_size=512)
    num_classes = 2
    pad_idx = dataset.pad_idx
    vocab_size = dataset.vocab_size

    return client_loaders, client_sizes, test_loader, num_classes, pad_idx, vocab_size


# ------------------------------------------------------------
# 모델 정의
# ------------------------------------------------------------

class SimpleMLP(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 200),
            nn.ReLU(),
            nn.Linear(200, 200),
            nn.ReLU(),
            nn.Linear(200, num_classes),
        )

    def forward(self, x):
        return self.net(x.view(x.size(0), -1))


class SimpleCNN(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class CharRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size=128, num_layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.GRU(
            hidden_size, hidden_size, num_layers=num_layers, batch_first=True
        )
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, h=None):
        x = self.embed(x)
        if h is None:
            out, h = self.rnn(x)
        else:
            out, h = self.rnn(x, h)
        out = self.fc(out)
        return out, h


# ------------------------------------------------------------
# FedAvg / FedProx 공통 유틸 함수
# ------------------------------------------------------------

def get_model_params(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def set_model_params(model, params):
    model.load_state_dict(params)


def average_params(param_list, weights=None):
    avg = {}
    if weights is None:
        weights = [1.0 / len(param_list)] * len(param_list)
    total_w = sum(weights)
    for k in param_list[0].keys():
        tmp = 0
        for p, w in zip(param_list, weights):
            tmp = tmp + p[k] * w
        avg[k] = tmp / total_w
    return avg


def client_update(
    model,
    global_params,
    loader,
    epochs=1,
    lr=0.01,
    mu=0.0,
    use_prox=False,
):
    """
    Classification용 클라이언트 로컬 업데이트.
    - 반환값: (updated_params, avg_train_loss)
      avg_train_loss 는 해당 클라이언트의 로컬 샘플 기준 평균 loss.
    """
    model = copy.deepcopy(model)
    set_model_params(model, global_params)
    model.to(device)
    model.train()
    opt = optim.SGD(model.parameters(), lr=lr)

    total_loss = 0.0
    total_samples = 0
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)

            if use_prox and mu > 0:
                prox = 0.0
                for (name, param), (_, g_param) in zip(
                    model.named_parameters(), global_params.items()
                ):
                    prox += ((param - g_param.to(device)) ** 2).sum()
                loss += (mu / 2) * prox

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)

    avg_train_loss = total_loss / max(total_samples, 1)
    return {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}, avg_train_loss


def client_update_shakespeare(
    model,
    global_params,
    loader,
    epochs=1,
    lr=0.003,
    mu=0.0,
    use_prox=False,
):
    """
    Shakespeare용 클라이언트 로컬 업데이트.
    - 반환값: (updated_params, avg_train_loss)
      avg_train_loss 는 토큰 기준 평균 loss.
    """
    model = copy.deepcopy(model)
    set_model_params(model, global_params)
    model.to(device)
    model.train()
    opt = optim.Adam(model.parameters(), lr=lr)

    total_loss = 0.0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out, _ = model(x)
            loss = criterion(out.transpose(1, 2), y)

            if use_prox and mu > 0:
                prox = 0.0
                for (name, param), (_, g_param) in zip(
                    model.named_parameters(), global_params.items()
                ):
                    prox += ((param - g_param.to(device)) ** 2).sum()
                loss += (mu / 2) * prox

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item() * x.numel()
            total_tokens += x.numel()

    avg_train_loss = total_loss / max(total_tokens, 1)
    return {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}, avg_train_loss


def evaluate(model, loader):
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item() * x.size(0)
            _, pred = out.max(1)
            correct += (pred == y).sum().item()
            total += x.size(0)

    return total_loss / total, correct / total


def evaluate_shakespeare(model, loader, vocab_size):
    model.to(device)
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out, _ = model(x)
            loss = criterion(out.transpose(1, 2), y)
            total_loss += loss.item() * x.numel()
            total_tokens += x.numel()

    ppl = math.exp(total_loss / total_tokens)
    return total_loss / total_tokens, ppl


# ------------------------------------------------------------
# FedAvg / FedProx 메인 루프
# ------------------------------------------------------------

def run_federated_classification_experiment(
    name,
    model_fn,
    client_loaders,
    client_sizes,
    test_loader,
    rounds=40,
    C=0.1,
    local_epochs=1,
    lr=0.01,
):
    """
    분류 문제용 FedAvg / FedProx 공통 루프.
    결과 형식:
      results[(algo_name, sr)] = {
          "train": [ ... 라운드별 train loss ... ],
          "test" : [ ... 라운드별 test loss  ... ],
      }
    """
    num_clients = len(client_loaders)
    results = {}

    for algo_name, mu, use_prox in ALGOS:
        print(f"\n[{name}] Algo={algo_name}, mu={mu}, use_prox={use_prox}")
        model = model_fn().to(device)
        global_params = get_model_params(model)

        round_train_losses = {sr: [] for sr in STRAGGLERS}
        round_test_losses  = {sr: [] for sr in STRAGGLERS}

        for sr in STRAGGLERS:
            print(f"  Stragglers={int(sr*100)}%")
            params = copy.deepcopy(global_params)

            for r in range(1, rounds + 1):
                m = max(1, int(C * num_clients))
                selected = np.random.choice(num_clients, m, replace=False)

                k_stragglers = int(sr * m)
                straggler_clients = set(
                    np.random.choice(selected, k_stragglers, replace=False)
                ) if k_stragglers > 0 else set()

                local_params = []
                local_weights = []
                local_train_losses = []

                participating = [cid for cid in selected if cid not in straggler_clients]
                if not participating:
                    continue
                round_total = sum(client_sizes[cid] for cid in participating)

                for cid in participating:
                    loader = client_loaders[cid]
                    updated, train_loss = client_update(
                        model_fn(),
                        params,
                        loader,
                        epochs=local_epochs,
                        lr=lr,
                        mu=mu,
                        use_prox=use_prox,
                    )
                    local_params.append(updated)
                    weight = client_sizes[cid] / round_total
                    local_weights.append(weight)
                    local_train_losses.append(train_loss)

                params = average_params(local_params, local_weights)
                set_model_params(model, params)

                # 클라이언트 train loss 가중 평균
                global_train_loss = sum(
                    w * l for w, l in zip(local_weights, local_train_losses)
                )

                test_loss, test_acc = evaluate(model, test_loader)

                round_train_losses[sr].append(global_train_loss)
                round_test_losses[sr].append(test_loss)

                if r % 10 == 0 or r == 1 or r == rounds:
                    print(
                        f"    Round {r:3d}/{rounds} | "
                        f"Train Loss={global_train_loss:.4f}, "
                        f"Test Loss={test_loss:.4f}, Acc={test_acc:.4f}"
                    )

            results[(algo_name, sr)] = {
                "train": round_train_losses[sr],
                "test": round_test_losses[sr],
            }

    return results


def run_shakespeare_federated(
    rounds=40,
    C=0.3,
    lr=0.003,
    local_epochs=1,
):
    """
    Shakespeare 실험용 FedAvg / FedProx 루프.
    결과 형식은 run_federated_classification_experiment 와 동일.
    """
    dataset = ShakespeareFederatedDataset(num_clients=100, seq_len=80)
    num_clients = dataset.num_clients_total()
    vocab_size = dataset.vocab_size
    model_fn = lambda: CharRNN(vocab_size=vocab_size)
    results = {}

    for algo_name, mu, use_prox in ALGOS:
        print(f"\n[Shakespeare] Algo={algo_name}, mu={mu}, use_prox={use_prox}")
        model = model_fn().to(device)
        global_params = get_model_params(model)

        round_train_losses = {sr: [] for sr in STRAGGLERS}
        round_test_losses  = {sr: [] for sr in STRAGGLERS}

        for sr in STRAGGLERS:
            print(f"  Stragglers={int(sr*100)}%")
            params = copy.deepcopy(global_params)

            for r in range(1, rounds + 1):
                m = max(1, int(C * num_clients))
                selected = np.random.choice(num_clients, m, replace=False)

                k_stragglers = int(sr * m)
                straggler_clients = set(
                    np.random.choice(selected, k_stragglers, replace=False)
                ) if k_stragglers > 0 else set()

                local_params = []
                local_train_losses = []

                participating = [cid for cid in selected if cid not in straggler_clients]
                if not participating:
                    continue

                for cid in participating:
                    loader = dataset.get_client_loader(cid, batch_size=16)
                    updated, train_loss = client_update_shakespeare(
                        model_fn(),
                        params,
                        loader,
                        epochs=local_epochs,
                        lr=lr,
                        mu=mu,
                        use_prox=use_prox,
                    )
                    local_params.append(updated)
                    local_train_losses.append(train_loss)

                params = average_params(
                    local_params,
                    [1.0 / len(local_params)] * len(local_params),
                )
                set_model_params(model, params)

                global_train_loss = sum(local_train_losses) / len(local_train_losses)

                # 간단히 client 0 전체를 validation 처럼 사용
                full_loader = dataset.get_client_loader(0, batch_size=32)
                test_loss, test_ppl = evaluate_shakespeare(
                    model, full_loader, vocab_size=vocab_size
                )

                round_train_losses[sr].append(global_train_loss)
                round_test_losses[sr].append(test_loss)

                if r % 10 == 0 or r == 1 or r == rounds:
                    print(
                        f"    Round {r:3d}/{rounds} | "
                        f"Train Loss={global_train_loss:.4f}, "
                        f"Test Loss={test_loss:.4f}, PPL={test_ppl:.2f}"
                    )

            results[(algo_name, sr)] = {
                "train": round_train_losses[sr],
                "test": round_test_losses[sr],
            }

    return results


# ------------------------------------------------------------
# 그래프 그리기 유틸 (단일 데이터셋용)
# ------------------------------------------------------------

def plot_straggler_curves(title_prefix, results, rounds_axis=None):
    """
    results: run_federated_* 함수가 리턴한 dict.
    - 각 straggler(0/50/90%)에 대해 subplot 하나
    - 한 subplot 안에서
        * 실선: test loss
        * 점선: train loss
      로 FedAvg / FedProx(μ=0) / FedProx(μ>0) 를 모두 그림.
    """
    fig, axes = plt.subplots(len(STRAGGLERS), 1, figsize=(7, 10), sharex=True)
    if len(STRAGGLERS) == 1:
        axes = [axes]

    for row_idx, sr in enumerate(STRAGGLERS):
        ax = axes[row_idx]
        for algo_name, mu, use_prox in ALGOS:
            key = (algo_name, sr)
            data = results[key]
            train_losses = data["train"]
            test_losses = data["test"]

            if rounds_axis is None:
                ra_train = range(1, len(train_losses) + 1)
                ra_test = range(1, len(test_losses) + 1)
            else:
                ra_train = rounds_axis[: len(train_losses)]
                ra_test = rounds_axis[: len(test_losses)]

            ax.plot(
                ra_test,
                test_losses,
                label=f"{algo_name} (test)",
            )
            ax.plot(
                ra_train,
                train_losses,
                linestyle="--",
                alpha=0.7,
                label=f"{algo_name} (train)",
            )

        ax.set_ylabel(f"{int(sr*100)}% stragglers\nLoss")
        ax.grid(True)
        if row_idx == 0:
            ax.set_title(
                f"{title_prefix} — Train/Test Loss vs Rounds\n"
                "(FedAvg vs FedProx, straggler 비율별)"
            )
            ax.legend(fontsize=8)
    axes[-1].set_xlabel("# Rounds")
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="mnist",
        choices=["synthetic", "mnist", "femnist", "shakespeare", "sent140"],
        help="어떤 데이터셋을 돌릴지 선택",
    )
    parser.add_argument(
        "--sent140_dir",
        type=str,
        default="./leaf/data/sent140/data",
        help="LEAF Sent140 all_data 폴더 경로",
    )
    args = parser.parse_args()
    ds = args.dataset.lower()

    if ds == "synthetic":
        print("\n=== Synthetic Experiment (200 rounds) ===")
        synth_data = SyntheticFederatedDataset(
            num_clients=100,
            num_features=60,
            num_classes=10,
            samples_per_client=1000,
            alpha=0.5,
        )
        synth_client_loaders = []
        synth_client_sizes = []
        for cid in range(synth_data.num_clients_total()):
            ds_ = synth_data.get_client_dataset(cid)
            loader = DataLoader(ds_, batch_size=32, shuffle=True)
            synth_client_loaders.append(loader)
            synth_client_sizes.append(len(ds_))

        # 테스트셋: 모든 클라이언트 데이터 합침
        xs, ys = [], []
        for loader in synth_client_loaders:
            for x, y in loader:
                xs.append(x)
                ys.append(y)
        xs = torch.cat(xs, dim=0)
        ys = torch.cat(ys, dim=0)
        synth_test_loader = DataLoader(
            TensorDataset(xs, ys), batch_size=256, shuffle=False
        )

        synthetic_results = run_federated_classification_experiment(
            "Synthetic",
            model_fn=lambda: SimpleMLP(in_dim=60, num_classes=10),
            client_loaders=synth_client_loaders,
            client_sizes=synth_client_sizes,
            test_loader=synth_test_loader,
            rounds=200,
            C=0.1,
            local_epochs=1,
            lr=0.01,
        )
        print("\n=== Synthetic 200 rounds 완료 ===")
        plot_straggler_curves("Synthetic", synthetic_results)

    elif ds == "mnist":
        print("\n=== MNIST Experiment (100 rounds, E=20) ===")
        mnist_client_loaders, mnist_client_sizes, mnist_test_loader, n_cls = \
            build_mnist(num_clients=100, alpha=0.5, batch_size=32)
        mnist_results = run_federated_classification_experiment(
            "MNIST",
            model_fn=lambda: SimpleCNN(in_channels=1, num_classes=n_cls),
            client_loaders=mnist_client_loaders,
            client_sizes=mnist_client_sizes,
            test_loader=mnist_test_loader,
            rounds=100,
            C=10 / 100,
            local_epochs=20,
            lr=0.01,
        )
        print("\n=== MNIST 100 rounds 완료 ===")
        plot_straggler_curves("MNIST", mnist_results)

    elif ds == "femnist":
        print("\n=== FEMNIST (EMNIST Balanced) Experiment (200 rounds, E=20) ===")
        emnist_client_loaders, emnist_client_sizes, emnist_test_loader, n_cls = \
            build_emnist(num_clients=100, alpha=0.5, batch_size=32)
        femnist_results = run_federated_classification_experiment(
            "FEMNIST",
            model_fn=lambda: SimpleCNN(in_channels=1, num_classes=n_cls),
            client_loaders=emnist_client_loaders,
            client_sizes=emnist_client_sizes,
            test_loader=emnist_test_loader,
            rounds=200,
            C=10 / 100,
            local_epochs=20,
            lr=0.01,
        )
        print("\n=== FEMNIST 200 rounds 완료 ===")
        plot_straggler_curves("FEMNIST", femnist_results)

    elif ds == "shakespeare":
        print("\n=== Shakespeare Experiment (40 rounds) ===")
        shakespeare_results = run_shakespeare_federated(
            rounds=40, C=0.3, lr=0.003, local_epochs=1
        )
        print("\n=== Shakespeare 40 rounds 완료 ===")
        plot_straggler_curves("Shakespeare", shakespeare_results)

    elif ds == "sent140":
        print("\n=== Sent140 (LEAF) Experiment (800 rounds, E=5) ===")
        client_loaders, client_sizes, test_loader, n_cls, pad_idx, vocab_size = \
            build_leaf_sent140(
                data_dir=args.sent140_dir,
                max_clients=772,
                min_samples=3,
                max_vocab_size=20000,
                max_len=40,
                batch_size=32,
            )

        num_clients = len(client_loaders)
        C = 10 / num_clients  # 매 라운드 약 10 client 참여

        sent140_results = run_federated_classification_experiment(
            "Sent140 (LEAF)",
            model_fn=lambda: Sent140TextModel(
                vocab_size=vocab_size,
                emb_dim=64,
                num_classes=n_cls,
                pad_idx=pad_idx,
            ),
            client_loaders=client_loaders,
            client_sizes=client_sizes,
            test_loader=test_loader,
            rounds=800,
            C=C,
            local_epochs=5,
            lr=0.01,
        )

        print("\n=== Sent140 (LEAF) 800 rounds 완료 ===")
        plot_straggler_curves("Sent140 (LEAF)", sent140_results)


if __name__ == "__main__":
    main()
