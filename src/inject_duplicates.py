"""
階段 6（RQ3）：建構近似重複影像並抽特徵。

流程：從乾淨原始池 U0 隨機抽出 A（重複影像的來源），對每張做一次輕微增強 a(·)
     （隨機裁切保留 80%–95% 面積、輕微亮度／對比／飽和度擾動、JPEG 壓縮），再抽特徵。
只需對最大的 ρ 抽一次：較小 ρ 直接取前面一段（巢狀設計，ρ=0.1 的複製品是 ρ=0.3 的子集）。

前置步驟：先執行 extract_features.py 與 `dedup.py make-u0`
用法：
  python src/inject_duplicates.py --dataset imagenet100 --root D:/imagenet --classes imagenet100.txt \
      --model dinov2 --rhos 0.1 0.3
輸出：features/{dataset}_{model}_dup_x.npy、_dup_src.npy（每張複製品對應的原圖在池中的索引）
"""
import argparse
import io
import os
import random
import numpy as np
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from extract_features import load_model, build_datasets, extract


def near_duplicate(img, rng):
    """a(·)：產生一張『看起來幾乎一樣』的影像。"""
    img = img.convert("RGB")
    w, h = img.size
    s = rng.uniform(0.80, 0.95) ** 0.5                       # 面積保留 80%–95%，長寬比不變
    cw, ch = max(1, int(w * s)), max(1, int(h * s))
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((x0, y0, x0 + cw, y0 + ch))
    for enh in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        img = enh(img).enhance(rng.uniform(0.9, 1.1))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(40, 80))     # 模擬重新壓縮
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class DuplicateDataset(Dataset):
    """對 base 資料集的指定索引做增強。每張圖用自己的索引當亂數種子，結果可重現。"""
    def __init__(self, base, indices, tf, seed):
        self.base, self.indices, self.tf, self.seed = base, indices, tf, seed

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, y = self.base[int(self.indices[i])]
        rng = random.Random(self.seed * 1_000_003 + int(self.indices[i]))
        return self.tf(near_duplicate(img, rng)), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["flowers", "imagenet100", "imagenet1k"])
    ap.add_argument("--model", default="dinov2", choices=["dinov2", "clip"])
    ap.add_argument("--root", default="data")
    ap.add_argument("--classes", default="imagenet100.txt")
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.1, 0.3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    prefix = os.path.join(args.out_dir, f"{args.dataset}_{args.model}")
    u0 = np.load(f"{prefix}_u0.npy")
    rho_max = max(args.rhos)
    n = int(round(rho_max / (1 - rho_max) * len(u0)))       # |A| = ρ/(1-ρ)·N0
    assert n <= len(u0), "ρ 太大（>0.5），U0 不夠挑"
    src = np.random.default_rng(args.seed).permutation(u0)[:n]
    print(f"U0 {len(u0)} 張；ρ_max={rho_max} → 產生 {n} 張複製品")

    encode, tf = load_model(args.model)
    base, _ = build_datasets(args.dataset, args.root, args.classes, tf=None)  # 讀原始 PIL 影像
    X, _ = extract(encode, DuplicateDataset(base, src, tf, args.seed), args.batch_size, args.num_workers)
    np.save(f"{prefix}_dup_x.npy", X)
    np.save(f"{prefix}_dup_src.npy", src)
    print(f"完成：{prefix}_dup_x.npy {X.shape}")


if __name__ == "__main__":
    main()
