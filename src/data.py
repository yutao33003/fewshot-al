"""
讀取特徵檔、建立不同規模的未標註池、建立含重複影像的未標註池。

檔名慣例（prefix 例如 features/imagenet100_dinov2）：
  {prefix}_pool_x.npy / _pool_y.npy   未標註池的特徵與真實標籤
  {prefix}_test_x.npy / _test_y.npy   測試集
  {prefix}_u0.npy                      去除原本就存在的重複後，乾淨原始池 U0 的索引（dedup.py make-u0 產生）
  {prefix}_dup_x.npy / _dup_src.npy    注入的增強影像特徵，以及每張來自池中哪張原圖（inject_duplicates.py 產生）

「group」陣列：每張影像所屬的「真實重複群組」編號 = 它在原始池中的索引。
  原圖的 group 是自己的索引；增強複製品的 group 是它來源原圖的索引。
  用來計算預算浪費 W(S) 與去重的精確率／召回率。
"""
import os
import numpy as np


def load_split(prefix, split):
    X = np.load(f"{prefix}_{split}_x.npy").astype(np.float32)
    y = np.load(f"{prefix}_{split}_y.npy").astype(np.int64)
    return X, y


def subsample_pool(X, y, N, seed):
    """RQ2 用：從完整池中隨機抽 N 張。N <= 0 代表用全部。"""
    n = len(X)
    if N <= 0 or N >= n:
        idx = np.arange(n)
    else:
        rng = np.random.default_rng([seed, 2024])  # 與選樣用的亂數分開
        idx = np.sort(rng.choice(n, N, replace=False))
    return X[idx], y[idx], idx.copy()


def n_copies(rho, n0):
    """要加入幾張複製品，才能讓複製品佔最終池的比例恰為 rho：|A| = rho/(1-rho) * N0"""
    return int(round(rho / (1.0 - rho) * n0))


def load_u0(prefix, n_pool):
    path = f"{prefix}_u0.npy"
    if os.path.exists(path):
        return np.load(path)
    print(f"[警告] 找不到 {path}，以整個池當作 U0（建議先執行 dedup.py make-u0）")
    return np.arange(n_pool)


def build_dup_pool(prefix, X, y, rho):
    """RQ3 用：U_rho = U0 ∪ {a(x) | x ∈ A}"""
    u0 = load_u0(prefix, len(X))
    if rho <= 0:
        return X[u0], y[u0], u0.copy(), np.zeros(len(u0), bool)
    dx = np.load(f"{prefix}_dup_x.npy").astype(np.float32)
    src = np.load(f"{prefix}_dup_src.npy")
    n = n_copies(rho, len(u0))
    if n > len(src):
        raise ValueError(f"rho={rho} 需要 {n} 張複製品，但只有 {len(src)} 張；"
                         f"請用更大的 --rhos 重新執行 inject_duplicates.py")
    Xr = np.concatenate([X[u0], dx[:n]])
    yr = np.concatenate([y[u0], y[src[:n]]])
    group = np.concatenate([u0, src[:n]])
    is_copy = np.concatenate([np.zeros(len(u0), bool), np.ones(n, bool)])
    return Xr, yr, group, is_copy
