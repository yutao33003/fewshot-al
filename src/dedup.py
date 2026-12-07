"""
去重函數 D_τ 的兩種實作（proposal 2.3）。

共同準則：cos(z_i, z_j) >= τ 視為重複 → 建「重複關係圖」→ 連通分量 = 預測的重複群組
          → 每組只留『最接近該組平均特徵』的一張。
  方法 A（exact）  ：全池範圍搜尋，不漏，但慢。
  方法 B（cluster）：先 K-means 分群，只在群內比較（SemDeDup 做法），快，但跨群的重複會漏掉。

命令列用法：
  # 1) 先清掉資料集原本就有的重複，得到乾淨的原始池 U0（注入重複前必做）
  python src/dedup.py make-u0 --prefix features/imagenet100_dinov2 --tau 0.95
  # 2) 掃描門檻 τ：在注入 ρ=0.3 的池上，看兩種方法的精確率／召回率／時間
  python src/dedup.py sweep --prefix features/imagenet100_dinov2 --rho 0.3 --taus 0.90 0.95 0.98
"""
import argparse
import time
import numpy as np
import faiss
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _components(n, rows, cols):
    if len(rows) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    return labels


def _representatives(X, labels):
    """每個連通分量留下與分量平均特徵最相似的一張。回傳保留的索引（已排序）。"""
    _, inv = np.unique(labels, return_inverse=True)
    M = np.zeros((inv.max() + 1, X.shape[1]), np.float32)
    np.add.at(M, inv, X)
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    sim = (X * M[inv]).sum(1)
    order = np.lexsort((-sim, inv))
    first = np.r_[True, inv[order][1:] != inv[order][:-1]]
    return np.sort(order[first])


def dedup_exact(X, tau, batch=4096, **kw):
    """方法 A：FAISS 範圍搜尋，每張圖找出全池中相似度 >= τ 的所有影像。"""
    X = np.ascontiguousarray(X, dtype=np.float32)
    index = faiss.IndexFlatIP(X.shape[1])       # 內積 = 餘弦相似度（特徵已正規化）
    index.add(X)
    rows, cols = [], []
    for s in range(0, len(X), batch):
        lims, _, I = index.range_search(X[s:s + batch], tau)
        rows.append(np.repeat(np.arange(s, s + len(lims) - 1), np.diff(lims).astype(np.int64)))
        cols.append(I)
    return _components(len(X), np.concatenate(rows), np.concatenate(cols))


def dedup_cluster(X, tau, n_clusters=None, seed=0, chunk=2048, **kw):
    """方法 B：先分群，只在同一群內兩兩比較。"""
    from strategies import kmeans
    X = np.ascontiguousarray(X, dtype=np.float32)
    K = n_clusters or max(1, len(X) // 200)     # 預設平均每群約 200 張
    _, assign = kmeans(X, K, seed)
    rows, cols = [], []
    for c in range(K):
        idx = np.where(assign == c)[0]
        if len(idx) < 2:
            continue
        Xc = X[idx]
        for s in range(0, len(idx), chunk):     # 大群分塊，避免一次算出巨大的相似度矩陣
            S = Xc[s:s + chunk] @ Xc.T
            i, j = np.nonzero(S >= tau)
            rows.append(idx[s + i]); cols.append(idx[j])
    if not rows:
        return np.arange(len(X))
    return _components(len(X), np.concatenate(rows), np.concatenate(cols))


METHODS = {"A": dedup_exact, "B": dedup_cluster}


def dedup(X, method, tau, seed=0, n_clusters=None):
    """回傳 (保留索引, 預測群組標籤, 耗時秒數)。"""
    t0 = time.perf_counter()
    labels = METHODS[method](X, tau, seed=seed, n_clusters=n_clusters)
    keep = _representatives(X, labels)
    return keep, labels, time.perf_counter() - t0


def _n_pairs(*label_arrays):
    _, c = np.unique(np.stack(label_arrays, 1), axis=0, return_counts=True)
    return int((c * (c - 1) // 2).sum())


def pair_scores(pred_labels, true_group):
    """
    以『影像對』評估去重：
      精確率 = 被判為同組的影像對中，真的是重複的比例
      召回率 = 真正重複的影像對中，被找出來的比例
    """
    tp = _n_pairs(pred_labels, true_group)
    pp, tt = _n_pairs(pred_labels), _n_pairs(true_group)
    precision = tp / pp if pp else 1.0
    recall = tp / tt if tt else 1.0
    return precision, recall


# ---------------------------------------------------------------- 命令列
def main():
    from data import load_split, build_dup_pool
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make-u0"); a.add_argument("--prefix", required=True); a.add_argument("--tau", type=float, default=0.95)
    b = sub.add_parser("sweep"); b.add_argument("--prefix", required=True); b.add_argument("--rho", type=float, default=0.3)
    b.add_argument("--taus", type=float, nargs="+", default=[0.90, 0.95, 0.98])
    b.add_argument("--n-clusters", type=int, default=None)
    args = ap.parse_args()

    X, y = load_split(args.prefix, "pool")
    if args.cmd == "make-u0":
        keep, _, sec = dedup(X, "A", args.tau)
        np.save(f"{args.prefix}_u0.npy", keep)
        print(f"原始池 {len(X)} 張 → U0 {len(keep)} 張（移除 {len(X) - len(keep)} 張原有重複），{sec:.1f} 秒")
    else:
        Xr, _, group, is_copy = build_dup_pool(args.prefix, X, y, args.rho)
        print(f"池子 {len(Xr)} 張，其中複製品 {is_copy.sum()} 張（ρ={is_copy.mean():.3f}）")
        print("method  tau    precision  recall  kept   time(s)")
        for tau in args.taus:
            for m in ("A", "B"):
                keep, labels, sec = dedup(Xr, m, tau, n_clusters=args.n_clusters)
                p, r = pair_scores(labels, group)
                print(f"{m:6}  {tau:.2f}   {p:.3f}      {r:.3f}   {len(keep):6d} {sec:8.1f}")


if __name__ == "__main__":
    main()
