# shakespeare_leaf.py
# ----------------------------
# HuggingFace의 flwrlabs/shakespeare 데이터셋을 사용해서
# LEAF Shakespeare (캐릭터별 클라이언트) 형태로 PyTorch DataLoader를 만드는 코드

from collections import defaultdict

import torch
from torch.utils.data import TensorDataset, DataLoader
from datasets import load_dataset


def build_shakespeare_leaf(
        max_clients: int = 100,      # 사용할 클라이언트(캐릭터) 수
        min_samples: int = 20,       # 이보다 적으면 버림
        batch_size: int = 16,
):
    """
    Returns
    -------
    client_loaders : list[DataLoader]
        각 원소가 한 클라이언트(캐릭터)의 DataLoader
    client_sizes : list[int]
        각 클라이언트의 샘플 개수
    vocab_size : int
        문자 vocabulary 크기
    stoi : dict
        char -> index 매핑
    itos : dict
        index -> char 매핑
    """

    # 1) HuggingFace에서 LEAF Shakespeare 데이터 다운
    #    각 row: {"character_id", "snippet_id", "x", "y"}
    #    x: 길이 80짜리 문자열, y: 다음 문자 1개
    ds = load_dataset("flwrlabs/shakespeare", split="train")

    # 2) 전체 텍스트에서 문자 vocabulary 만들기
    all_text = "".join(ds["x"]) + "".join(ds["y"])
    chars = sorted(set(all_text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    vocab_size = len(chars)
    print(f"[Shakespeare] vocab_size = {vocab_size}, unique chars = {chars}")

    # 3) character_id(=클라이언트) 기준으로 묶기
    by_user = defaultdict(list)  # uid -> [(x_str, y_str), ...]
    for rec in ds:
        uid = rec["character_id"]
        by_user[uid].append((rec["x"], rec["y"]))

    print(f"[Shakespeare] total characters (clients) = {len(by_user)}")

    # 4) 클라이언트마다 PyTorch Tensor로 변환
    client_loaders = []
    client_sizes = []

    # 정렬해서 deterministic 하게 일부만 사용
    user_ids = sorted(by_user.keys())
    used = 0

    for uid in user_ids:
        samples = by_user[uid]
        if len(samples) < min_samples:
            continue  # 너무 작은 클라 버림

        # max_clients 개까지만 사용
        if used >= max_clients:
            break

        xs, ys = zip(*samples)  # 리스트 두 개로 분리

        # 문자열 → 인덱스 시퀀스로 인코딩
        X_list = []
        y_list = []
        for s, t in zip(xs, ys):
            # x: 길이 80짜리 문자열 → (80,) long tensor
            X_list.append(torch.tensor([stoi[ch] for ch in s], dtype=torch.long))
            # y: 단일 문자 → scalar long tensor
            y_list.append(torch.tensor(stoi[t], dtype=torch.long))

        X = torch.stack(X_list)  # (N, 80)
        y = torch.stack(y_list)  # (N,)

        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        client_loaders.append(loader)
        client_sizes.append(len(dataset))
        used += 1

    print(f"[Shakespeare] using {used} clients")

    return client_loaders, client_sizes, vocab_size, stoi, itos


if __name__ == "__main__":
    # 테스트용 실행
    loaders, sizes, vocab_size, stoi, itos = build_shakespeare_leaf(
        max_clients=5,
        min_samples=20,
        batch_size=8,
    )

    print("클라이언트 수:", len(loaders))
    print("각 클라이언트 샘플 수:", sizes)

    # 첫 번째 클라이언트 배치 한 번 꺼내보기
    first_loader = loaders[0]
    X_batch, y_batch = next(iter(first_loader))
    print("X_batch shape:", X_batch.shape)  # (B, 80)
    print("y_batch shape:", y_batch.shape)  # (B,)
