"""
主實驗：對每組 (池子規模 N 或重複比例 ρ, 去重方式, 查詢策略, 預算 m, seed) 跑一次並記錄指標。
每跑完一組就寫一行 CSV，中途當掉也不會遺失已完成的結果；重跑時會跳過已完成的組合。

範例（RQ1：策略 × 預算，全量池）
  python src/run_experiment.py --prefix features/imagenet100_dinov2 --out results/rq1.csv \
      --strategies random kmeans kcenter typiclust entropy --ms 1 2 3 5 10 20

範例（RQ2：策略 × 池子規模）
  python src/run_experiment.py --prefix features/imagenet100_dinov2 --out results/rq2.csv \
      --ns 10000 50000 0 --ms 1 5

範例（RQ3：重複比例 × 去重方式）
  python src/run_experiment.py --prefix features/imagenet100_dinov2 --out results/rq3.csv \
      --rhos 0 0.1 0.3 --dedups none A B --tau 0.95 --ms 1 5
"""
import argparse
import csv
import os
import sys
import time
import tracemalloc
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from data import load_split, subsample_pool, build_dup_pool
from classifier import CLASSIFIERS
from strategies import STRATEGIES
from dedup import dedup, pair_scores

FIELDS = ["prefix", "N_setting", "rho", "dedup", "tau", "strategy", "classifier", "m", "B", "seed",
          "pool_size", "acc", "coverage", "waste", "select_sec", "select_peak_mb",
          "dedup_sec", "dedup_precision", "dedup_recall"]


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {tuple(r[k] for k in ("N_setting", "rho", "dedup", "strategy", "classifier", "m", "seed"))
                for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="例如 features/flowers_dinov2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    ap.add_argument("--classifiers", nargs="+", default=["proto"], choices=list(CLASSIFIERS))
    ap.add_argument("--ms", type=int, nargs="+", default=[1, 2, 3, 5, 10, 20], help="每類平均標註數 m")
    ap.add_argument("--ns", type=int, nargs="+", default=[0], help="池子規模 N；0 = 全量（RQ2）")
    ap.add_argument("--rhos", type=float, nargs="+", default=None, help="重複比例 ρ（RQ3，設定後忽略 --ns）")
    ap.add_argument("--dedups", nargs="+", default=["none"], choices=["none", "A", "B"])
    ap.add_argument("--tau", type=float, default=0.95)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--entropy-rounds", type=int, default=3)
    ap.add_argument("--entropy-T", type=float, default=0.1)
    args = ap.parse_args()

    X_full, y_full = load_split(args.prefix, "pool")
    Xt, yt = load_split(args.prefix, "test")
    C = len(np.unique(y_full))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    skip = done_keys(args.out)
    new_file = not os.path.exists(args.out)
    f = open(args.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, FIELDS)
    if new_file:
        w.writeheader()

    # 池子設定：RQ3 用 ρ，否則用 N
    pool_settings = [("rho", r) for r in args.rhos] if args.rhos is not None else [("N", n) for n in args.ns]
    dedup_cache = {}

    for kind, val in pool_settings:
        for seed in range(args.seeds):
            # ---- 1. 建立未標註池
            if kind == "rho":
                X0, y0, g0, _ = build_dup_pool(args.prefix, X_full, y_full, val)
                N_setting, rho = "u0", val
            else:
                X0, y0, g0 = subsample_pool(X_full, y_full, val, seed)
                N_setting, rho = str(val), 0.0
            for dd in args.dedups:
                # ---- 2. 去重（選樣前的前處理）
                if dd == "none":
                    X, y, g = X0, y0, g0
                    dsec, dp, dr = 0.0, "", ""
                else:
                    # 方法 A 結果是確定的，同一個池子只需算一次
                    ck = (kind, val, dd, None if (kind == "rho" and dd == "A") else seed)
                    if ck not in dedup_cache:
                        dedup_cache[ck] = dedup(X0, dd, args.tau, seed=seed)
                    keep, labels, dsec = dedup_cache[ck]
                    dp, dr = pair_scores(labels, g0)
                    X, y, g = X0[keep], y0[keep], g0[keep]
                for strat in args.strategies:
                    for m in args.ms:
                        B = m * C
                        if B >= len(X):
                            print(f"[略過] B={B} 不小於池子大小 {len(X)}")
                            continue
                        keys = {(N_setting, str(rho), dd, strat, c, str(m), str(seed)) for c in args.classifiers}
                        if keys <= skip:
                            continue
                        # ---- 3. 選樣（只看特徵，不看標籤）＋ 計時與記憶體
                        params = dict(rounds=args.entropy_rounds, T=args.entropy_T)
                        tracemalloc.start()
                        t0 = time.perf_counter()
                        sel = STRATEGIES[strat](X, B, seed, oracle=lambda idx: y[idx], **params)
                        sec = time.perf_counter() - t0
                        peak = tracemalloc.get_traced_memory()[1] / 2**20
                        tracemalloc.stop()
                        sel = np.asarray(sel)
                        assert len(np.unique(sel)) == B, f"{strat} 選出的樣本數不等於預算或有重複"
                        # ---- 4. 模擬標註：查真實標籤（oracle）
                        ys = y[sel]
                        cov = len(np.unique(ys)) / C
                        waste = B - len(np.unique(g[sel]))       # W(S) = B - 相異重複群組數
                        # ---- 5. 建分類器、在測試集評估
                        for cname in args.classifiers:
                            pred = CLASSIFIERS[cname](X[sel], ys, Xt)
                            acc = float((pred == yt).mean())
                            w.writerow(dict(prefix=args.prefix, N_setting=N_setting, rho=rho, dedup=dd,
                                            tau=args.tau if dd != "none" else "", strategy=strat,
                                            classifier=cname, m=m, B=B, seed=seed, pool_size=len(X),
                                            acc=round(acc, 5), coverage=round(cov, 5), waste=waste,
                                            select_sec=round(sec, 4), select_peak_mb=round(peak, 1),
                                            dedup_sec=round(dsec, 3),
                                            dedup_precision=dp if dp == "" else round(dp, 4),
                                            dedup_recall=dr if dr == "" else round(dr, 4)))
                            f.flush()
                            print(f"{N_setting:>6} rho={rho:<4} {dd:4} {strat:9} {cname:6} m={m:<3} seed={seed} "
                                  f"acc={acc:.3f} cov={cov:.3f} W={waste} {sec:.2f}s")
    f.close()
    print(f"完成，結果在 {args.out}")


if __name__ == "__main__":
    main()
