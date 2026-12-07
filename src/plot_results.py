"""
用途：把實驗結果 CSV 畫成報告用的圖（PNG），並輸出整理好的結果表（CSV）。

用法（在 fewshot-al/ 底下）：
  python src/plot_results.py --rq1 results/rq1_dinov2.csv --rq2 results/rq2.csv --out figures
輸出：
  figures/fig1_rq1_accuracy.png     RQ1：準確率－預算曲線
  figures/fig2_rq1_coverage.png     RQ1：類別覆蓋率－預算曲線
  figures/fig3_rq2_accuracy.png     RQ2：準確率－池子規模
  figures/fig4_rq2_time.png         RQ2：選樣時間－池子規模
  figures/table_rq1.csv             RQ1 平均 ± 標準差表
"""
import argparse
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # 不開視窗，直接存檔
import matplotlib.pyplot as plt

# 固定順序與固定顏色：同一個策略在每張圖都用同一個顏色和記號
ORDER = ["kmeans", "typiclust", "kcenter", "random", "entropy"]
LABEL = {"kmeans": "K-means", "typiclust": "TypiClust", "kcenter": "K-center",
         "random": "Random", "entropy": "Entropy"}
COLOR = {"kmeans": "#257de0", "typiclust": "#f47230", "kcenter": "#00b894",
         "random": "#f2a600", "entropy": "#ee7fac"}
MARKER = {"kmeans": "o", "typiclust": "s", "kcenter": "^", "random": "D", "entropy": "v"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, xlabel, ylabel, title):
    """
    用途：統一每張圖的外觀（淡格線、只留左下框線、文字顏色）。
    參數：
        ax     : matplotlib 的座標軸物件
        xlabel : str —— x 軸標題
        ylabel : str —— y 軸標題
        title  : str —— 圖標題
    """
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, color=INK, loc="left", fontsize=12)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def line_plot(ax, df, x, y, xvals, label_side="left", even=True):
    """
    用途：每個策略畫一條「平均值」折線，誤差棒為 5 個 seed 的標準差，並在一端直接標出策略名稱。
    參數：
        ax         : 座標軸物件
        df         : pd.DataFrame —— 已篩選好的實驗結果（每列一次實驗）
        x          : str —— 當作 x 軸的欄位（例如 "m" 或 "pool_size"）
        y          : str —— 當作 y 軸的欄位（例如 "acc"）
        xvals      : list —— x 軸的取值，依序等距排列
        label_side : "left" 或 "right" —— 名稱標在線的哪一端
        even       : bool —— True：x 值等距擺放（預算 1,2,3,5,10,20 比較好讀）；
                     False：依實際數值擺放（池子規模要看真實的增長比例）
    """
    pos = {v: (i if even else v) for i, v in enumerate(xvals)}
    ends = []                                      # 記下每條線端點，最後統一擺放名稱
    for s in ORDER:
        if s not in set(df.strategy):          # 這張圖沒有這個策略（例如時間圖略過 Random）
            continue
        g = df[df.strategy == s].groupby(x)[y]
        mean, std = g.mean().reindex(xvals), g.std(ddof=0).reindex(xvals)
        xs = [pos[v] for v in xvals]
        ax.errorbar(xs, mean, yerr=std, color=COLOR[s], marker=MARKER[s], markersize=6,
                    linewidth=2, capsize=3, label=LABEL[s])
        i = 0 if label_side == "left" else len(xvals) - 1
        ends.append([mean.iloc[i], xs[i], LABEL[s]])
    place_labels(ax, ends, label_side)
    xs_all = [pos[v] for v in xvals]
    span = xs_all[-1] - xs_all[0]
    ax.set_xticks(xs_all)
    ax.set_xticklabels([str(v) for v in xvals])
    ax.set_xlim(xs_all[0] - (0.18 if label_side == "left" else 0.06) * span,
                xs_all[-1] + (0.06 if label_side == "left" else 0.2) * span)


def place_labels(ax, ends, side, gap=0.045):
    """
    用途：把每條線的名稱標在線的端點旁；若兩個名稱太近，就往上下推開，避免文字重疊。
    參數：
        ax   : 座標軸物件
        ends : list of [y, x, 名稱] —— 每條線端點的位置與名稱
        side : "left" 或 "right" —— 名稱在端點的哪一側
        gap  : float —— 兩個名稱之間的最小距離，以 y 軸總高度的比例表示
    """
    lo, hi = ax.get_ylim()
    min_d = gap * (hi - lo)
    ends = sorted(ends)                            # 由下到上排序
    ys = [e[0] for e in ends]
    for k in range(1, len(ys)):                    # 由下往上，太近就往上推
        ys[k] = max(ys[k], ys[k - 1] + min_d)
    for k in range(len(ys) - 2, -1, -1):           # 頂端超出時，再由上往下推回
        ys[k] = min(ys[k], ys[k + 1] - min_d)
    for (y0, x0, name), y1 in zip(ends, ys):
        ax.annotate(name, (x0, y0), xytext=(-10 if side == "left" else 10, 0),
                    textcoords="offset points", color=INK, fontsize=9, va="center",
                    ha="right" if side == "left" else "left")
        if abs(y1 - y0) > 1e-12:                   # 被推開的名稱：改放到新位置
            ax.texts[-1].remove()
            ax.annotate(name, (x0, y1), xytext=(-10 if side == "left" else 10, 0),
                        textcoords="offset points", color=INK, fontsize=9, va="center",
                        ha="right" if side == "left" else "left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq1", required=True, help="RQ1 的結果 CSV")
    ap.add_argument("--rq2", default=None, help="RQ2 的結果 CSV（可省略）")
    ap.add_argument("--rq3", default=None, help="RQ3 的結果 CSV（可省略）")
    ap.add_argument("--classifier", default="proto", help="RQ1 圖要用哪個分類器的結果")
    ap.add_argument("--out", default="figures", help="圖片輸出資料夾")
    ap.add_argument("--feature", default="DINOv2", help="圖標題中顯示的特徵名稱，例如 DINOv2 或 CLIP")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---------------- RQ1
    d = pd.read_csv(args.rq1)
    d = d[d.classifier == args.classifier]
    ms = sorted(d.m.unique())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    line_plot(ax, d, "m", "acc", ms)
    style(ax, "Labels per class, m  (budget B = m x C)", "Top-1 accuracy",
          f"RQ1: accuracy vs. labeling budget (ImageNet-100, {args.feature})")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{args.out}/fig1_rq1_accuracy.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    line_plot(ax, d, "m", "coverage", ms)
    style(ax, "Labels per class, m", "Class coverage Cov(S)",
          f"RQ1: class coverage vs. labeling budget ({args.feature})")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{args.out}/fig2_rq1_coverage.png", dpi=200); plt.close(fig)

    # 平均 ± 標準差表，直接貼進報告
    g = d.groupby(["strategy", "m"]).agg(acc=("acc", "mean"), sd=("acc", lambda v: v.std(ddof=0)),
                                         cov=("coverage", "mean"))
    t = (g.acc.map("{:.3f}".format) + " ± " + g.sd.map("{:.3f}".format)).unstack("m")
    t.reindex(ORDER).to_csv(f"{args.out}/table_rq1.csv", encoding="utf-8-sig")

    # ---------------- RQ2
    if args.rq2:
        r = pd.read_csv(args.rq2)
        Ns = sorted(r.pool_size.unique())
        names = [f"{n // 1000}K" for n in Ns]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
        for ax, m in zip(axes, sorted(r.m.unique())):
            ax.set_ylim(0.38, 0.92)                # 先固定 y 範圍，名稱才能正確推開
            line_plot(ax, r[r.m == m], "pool_size", "acc", Ns, label_side="right", even=False)
            ax.set_xticklabels(names)
            style(ax, "Unlabeled pool size N", "Top-1 accuracy" if m == r.m.min() else "",
                  f"RQ2: accuracy vs. pool size (m = {m})")
        fig.tight_layout(); fig.savefig(f"{args.out}/fig3_rq2_accuracy.png", dpi=200); plt.close(fig)

        # 時間圖：Random 幾乎為 0，略過不畫
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
        rr = r[r.strategy != "random"]
        top = rr.groupby(["m", "strategy", "pool_size"]).select_sec.mean().max() * 1.1
        for ax, m in zip(axes, sorted(r.m.unique())):
            ax.set_ylim(0, top)
            line_plot(ax, rr[rr.m == m], "pool_size", "select_sec", Ns, label_side="right", even=False)
            ax.set_xticklabels(names)
            style(ax, "Unlabeled pool size N", "Selection time (s)" if m == r.m.min() else "",
                  f"RQ2: selection time vs. pool size (m = {m})")
        fig.tight_layout(); fig.savefig(f"{args.out}/fig4_rq2_time.png", dpi=200); plt.close(fig)

    # ---------------- RQ3
    if args.rq3:
        q = pd.read_csv(args.rq3)
        q["dedup"] = q["dedup"].fillna("none").astype(str)
        DD = {"none": ("No dedup", "#666666", "o"), "A": ("Dedup A (exact)", "#257de0", "s"),
              "B": ("Dedup B (clustered)", "#f47230", "^")}
        rhos = sorted(q.rho.unique())
        # 圖 5：Entropy 的預算浪費 W(S) 隨重複比例的變化（其他策略皆為 0 或接近 0）
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
        for ax, m in zip(axes, sorted(q.m.unique())):
            e = q[(q.strategy == "entropy") & (q.m == m)]
            for dd, (name, col, mk) in DD.items():
                g = e[e.dedup == dd].groupby("rho").waste
                ax.errorbar(range(len(rhos)), g.mean().reindex(rhos), yerr=g.std(ddof=0).reindex(rhos),
                            color=col, marker=mk, markersize=6, linewidth=2, capsize=3, label=name)
            ax.set_xticks(range(len(rhos))); ax.set_xticklabels([str(r) for r in rhos])
            style(ax, "Duplicate ratio rho", "Wasted labels W(S)" if m == q.m.min() else "",
                  f"RQ3: Entropy budget waste (m = {m}, B = {int(e.B.iloc[0])})")
            ax.legend(frameon=False, fontsize=9, loc="upper left")
        fig.tight_layout(); fig.savefig(f"{args.out}/fig5_rq3_waste.png", dpi=200); plt.close(fig)

        # RQ3 表：每個策略在各重複比例、去重方式下的準確率與預算浪費
        for m in sorted(q.m.unique()):
            g = q[q.m == m].groupby(["strategy", "rho", "dedup"]).agg(
                acc=("acc", "mean"), sd=("acc", lambda v: v.std(ddof=0)), W=("waste", "mean"))
            t = (g.acc.map("{:.3f}".format) + " ± " + g.sd.map("{:.3f}".format)
                 + " (W=" + g.W.map("{:.1f}".format) + ")").unstack(["rho", "dedup"])
            t.reindex(ORDER).to_csv(f"{args.out}/table_rq3_m{m}.csv", encoding="utf-8-sig")

    print("圖表已輸出到", args.out)


if __name__ == "__main__":
    main()
