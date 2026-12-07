"""
把 Kaggle 版 ImageNet 的驗證集整理成 val/<wnid>/*.JPEG（ImageFolder 需要這種結構）。

Kaggle 競賽 "ImageNet Object Localization Challenge" 下載解壓後有：
  ILSVRC/Data/CLS-LOC/train/<wnid>/...    ← 已經分好資料夾
  ILSVRC/Data/CLS-LOC/val/*.JPEG          ← 沒分資料夾
  LOC_val_solution.csv                    ← 每張驗證圖的答案

用法：
  python src/organize_val.py --val-dir D:/imagenet/ILSVRC/Data/CLS-LOC/val --csv D:/imagenet/LOC_val_solution.csv
"""
import argparse
import csv
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()
    moved = 0
    with open(args.csv, newline="") as f:
        for row in csv.DictReader(f):
            wnid = row["PredictionString"].split()[0]          # 第一個 token 就是類別 wnid
            src = os.path.join(args.val_dir, row["ImageId"] + ".JPEG")
            if os.path.exists(src):
                os.makedirs(os.path.join(args.val_dir, wnid), exist_ok=True)
                shutil.move(src, os.path.join(args.val_dir, wnid, row["ImageId"] + ".JPEG"))
                moved += 1
    print(f"已整理 {moved} 張驗證影像")


if __name__ == "__main__":
    main()
