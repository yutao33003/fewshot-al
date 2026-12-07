"""
查詢策略（query strategy）π(Z, B)。

所有策略的介面都相同：
    select(X, B, seed, oracle=None, **參數) -> 被選中樣本的索引（長度 B、不重複）
  X      : 未標註池特徵 (N, d)，已 L2 正規化
  B      : 標註預算
  oracle : 給索引、回傳真實標籤的函式，模擬標註者。只有多輪策略（Entropy）會用到；
           單輪策略完全看不到標籤，對應「選樣時類別未知」。
"""
import numpy as np
import faiss

try:
    import torch
    _CUDA = torch.cuda.is_available()
except ImportError:
    _CUDA = False


# ---------------------------------------------------------------- 共用工具
def kmeans(X, k, seed, niter=20):
    """FAISS K-means。回傳 (群中心, 每點所屬群)。spherical=True：中心也正規化，配合餘弦相似度。"""
    km = faiss.Kmeans(X.shape[1], k, niter=niter, seed=int(seed), spherical=True,
                      min_points_per_centroid=1, max_points_per_centroid=256,
                      gpu=faiss.get_num_gpus() > 0, verbose=False)
    km.train(np.ascontiguousarray(X, dtype=np.float32))
    _, assign = km.index.search(np.ascontiguousarray(X, dtype=np.float32), 1)
    return km.centroids, assign.ravel()


def _fill_random(sel, N, B, rng):
    """少數情況（例如某些群是空的）選不滿 B 張時，用隨機補滿，確保每個策略都正好用完預算。"""
    sel = np.unique(np.asarray(sel, dtype=np.int64))
    if len(sel) < B:
        rest = np.setdiff1d(np.arange(N), sel)
        sel = np.concatenate([sel, rng.choice(rest, B - len(sel), replace=False)])
    return sel[:B]


# ---------------------------------------------------------------- 1. Random（基準線）
def random_select(X, B, seed, **kw):
    rng = np.random.default_rng(seed)
    return rng.choice(len(X), B, replace=False)


# ---------------------------------------------------------------- 2. K-means 中心點（代表性）
def kmeans_select(X, B, seed, **kw):
    """分 B 群，每群挑『離群中心最近』的那張真實影像。"""
    rng = np.random.default_rng(seed)
    C, assign = kmeans(X, B, seed)
    sim = (X * C[assign]).sum(1)              # 每張圖與自己群中心的相似度
    order = np.lexsort((-sim, assign))         # 先依群排序，群內依相似度由大到小
    first = np.r_[True, assign[order][1:] != assign[order][:-1]]
    return _fill_random(order[first], len(X), B, rng)


# ---------------------------------------------------------------- 3. K-center greedy（多樣性／覆蓋）
def kcenter_select(X, B, seed, **kw):
    """每一步挑『離已選集合最遠』的點。距離用 1 - cos（單位向量下與歐氏距離單調等價）。"""
    rng = np.random.default_rng(seed)
    first = int(rng.integers(len(X)))
    if _CUDA:  # 有 NVIDIA GPU 時用 PyTorch 加速
        Xt = torch.from_numpy(X).cuda().half()
        min_d = 1 - (Xt @ Xt[first]).float()
        sel = [first]
        for _ in range(B - 1):
            c = int(torch.argmax(min_d))
            sel.append(c)
            min_d = torch.minimum(min_d, 1 - (Xt @ Xt[c]).float())
        return np.array(sel)
    min_d = 1 - X @ X[first]
    sel = [first]
    for _ in range(B - 1):
        c = int(np.argmax(min_d))
        sel.append(c)
        np.minimum(min_d, 1 - X @ X[c], out=min_d)   # 更新每點到已選集合的最近距離
    return np.array(sel)


# ---------------------------------------------------------------- 4. TypiClust（典型性）
def _typicality(Xc, k):
    """典型性 = 1 / (到 k 個最近鄰居的平均距離)。鄰居越近越密集 → 越典型。"""
    if len(Xc) <= 1:
        return np.zeros(len(Xc), np.float32)
    k = max(1, min(k, len(Xc) // 2))
    index = faiss.IndexFlatL2(Xc.shape[1])
    index.add(Xc)
    D, _ = index.search(Xc, k + 1)            # 第 0 個鄰居是自己，略過
    return 1.0 / (D[:, 1:].mean(1) + 1e-5)


def typiclust_select(X, B, seed, knn=20, max_clusters=500, min_cluster_size=5, **kw):
    """
    依 Hacohen et al. (2022) 的做法：
      1. 分 K = min(B, max_clusters) 群
      2. 每群內計算典型性
      3. 重複 B 次：挑『目前被選最少、且最大』的群（太小的群略過），取其中最典型且未被選的點
    預算大於群數時，大群會被挑不只一次。實作細節請對照官方程式碼確認：github.com/avihu111/TypiClust
    """
    rng = np.random.default_rng(seed)
    K = min(B, max_clusters, len(X))
    _, assign = kmeans(X, K, seed)

    members, typ_order = {}, {}
    for c in range(K):
        idx = np.where(assign == c)[0]
        members[c] = idx
        if len(idx):
            t = _typicality(np.ascontiguousarray(X[idx]), knn)
            typ_order[c] = list(idx[np.argsort(-t)])  # 群內依典型性由高到低

    size = np.array([len(members[c]) for c in range(K)])
    picked = np.zeros(K, np.int64)
    eligible = size >= min_cluster_size
    if not eligible.any():
        eligible = size > 0
    sel = []
    for _ in range(B):
        ok = eligible & (picked < size)
        if not ok.any():
            ok = picked < size
            if not ok.any():
                break
        cand = np.where(ok)[0]
        # 被選次數最少者優先，同次數時挑最大的群
        c = cand[np.lexsort((-size[cand], picked[cand]))[0]]
        sel.append(typ_order[c].pop(0))
        picked[c] += 1
    return _fill_random(sel, len(X), B, rng)


# ---------------------------------------------------------------- 5. Entropy（不確定性，多輪）
def entropy_select(X, B, seed, oracle=None, rounds=3, T=0.1, **kw):
    """
    第 1 輪隨機選；之後每輪用『目前已標註樣本』建 prototype 分類器，挑熵最高的樣本。
    rounds=1 等同隨機；rounds 越大越接近傳統逐輪主動學習。
    可用不同 rounds 比較『預算一次給完』與『分多輪』的差異。
    """
    from classifier import prototype_entropy
    assert oracle is not None, "Entropy 是多輪策略，需要 oracle 提供已選樣本的標籤"
    rng = np.random.default_rng(seed)
    sizes = np.full(rounds, B // rounds)
    sizes[: B % rounds] += 1
    sel = rng.choice(len(X), sizes[0], replace=False)
    for b in sizes[1:]:
        ys = oracle(sel)                                       # 向標註者查詢這一批的標籤
        H = prototype_entropy(X[sel], ys, X, T=T)
        H[sel] = -np.inf                                       # 已選過的不再選
        new = np.argpartition(-H, b)[:b]
        sel = np.concatenate([sel, new])
    return sel


STRATEGIES = {
    "random": random_select,
    "kmeans": kmeans_select,
    "kcenter": kcenter_select,
    "typiclust": typiclust_select,
    "entropy": entropy_select,
}
