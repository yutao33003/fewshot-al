"""
階段 2：抽取特徵（每個資料集 × 模型只需執行一次）。
凍結的預訓練模型只做推論：圖片 → 特徵向量 → L2 正規化 → 存成 .npy。

用法：
  python src/extract_features.py --dataset flowers --model dinov2
  python src/extract_features.py --dataset imagenet100 --root D:/imagenet --classes imagenet100.txt --model dinov2
  python src/extract_features.py --dataset imagenet1k  --root D:/imagenet --model dinov2
  （--model clip 換成 CLIP ViT-B/32）

ImageNet 資料夾需整理成：
  root/train/<wnid>/*.JPEG
  root/val/<wnid>/*.JPEG      ← 官方驗證集原本沒有分資料夾，需先整理
imagenet100.txt：每行一個 wnid，共 100 行（CMC 論文定義的類別清單）

輸出：features/{dataset}_{model}_pool_x.npy、_pool_y.npy、_test_x.npy、_test_y.npy
"""
import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms
from tqdm import tqdm


def load_model(name):
    """回傳 (encode 函式, 前處理 transform)。模型凍結、fp16。"""
    if name == "dinov2":
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        tf = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        model = model.cuda().eval().half()
        encode = model                      # DINOv2 的 forward 直接回傳 CLS 特徵 (B, 384)
    elif name == "clip":
        import open_clip
        model, _, tf = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        model = model.cuda().eval().half()
        encode = model.encode_image         # (B, 512)
    else:
        raise ValueError(name)
    return encode, tf


class SubsetImageFolder(datasets.ImageFolder):
    """只讀取指定 wnid 的 ImageFolder，標籤重新編為 0..len(wnids)-1。"""
    def __init__(self, root, wnids, transform=None):
        self._wnids = sorted(wnids)
        super().__init__(root, transform=transform)

    def find_classes(self, directory):
        return self._wnids, {c: i for i, c in enumerate(self._wnids)}


def build_datasets(dataset, root, classes_file, tf):
    """回傳 (未標註池, 測試集)。注意：inject_duplicates.py 依賴這裡的順序，請勿任意更改。"""
    if dataset == "flowers":
        pool = ConcatDataset([datasets.Flowers102(root, split=s, transform=tf, download=True)
                              for s in ("train", "val")])
        test = datasets.Flowers102(root, split="test", transform=tf, download=True)
    elif dataset == "imagenet100":
        wnids = [l.strip() for l in open(classes_file) if l.strip()]
        assert len(wnids) == 100, f"{classes_file} 應有 100 個 wnid，目前 {len(wnids)} 個"
        pool = SubsetImageFolder(os.path.join(root, "train"), wnids, tf)
        test = SubsetImageFolder(os.path.join(root, "val"), wnids, tf)
    elif dataset == "imagenet1k":
        pool = datasets.ImageFolder(os.path.join(root, "train"), transform=tf)
        test = datasets.ImageFolder(os.path.join(root, "val"), transform=tf)
    else:
        raise ValueError(dataset)
    return pool, test


@torch.no_grad()                            # 只推論、不訓練：不需要梯度，省顯存、更快
def extract(encode, ds, batch_size=128, num_workers=4):
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    feats, labels = [], []
    for x, y in tqdm(loader):
        f = encode(x.cuda(non_blocking=True).half())
        f = torch.nn.functional.normalize(f.float(), dim=1)   # L2 正規化
        feats.append(f.cpu().numpy().astype(np.float16))       # 以 fp16 存檔，省一半空間
        labels.append(np.asarray(y))
    return np.concatenate(feats), np.concatenate(labels)


def main():
    ap = argparse.ArgumentParser()
    # 有加上 --的參數(可選引數)才會出現在 help 裡面，沒有 -- 的參數(位置引數)就不會出現
    ap.add_argument("--dataset", required=True, choices=["flowers", "imagenet100", "imagenet1k"])
    ap.add_argument("--model", default="dinov2", choices=["dinov2", "clip"])
    ap.add_argument("--root", default="data")
    ap.add_argument("--classes", default="imagenet100.txt")
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    encode, tf = load_model(args.model)
    pool, test = build_datasets(args.dataset, args.root, args.classes, tf)
    prefix = os.path.join(args.out_dir, f"{args.dataset}_{args.model}")
    for split, ds in (("pool", pool), ("test", test)):
        print(f"抽取 {split}：{len(ds)} 張")
        X, y = extract(encode, ds, args.batch_size, args.num_workers)
        np.save(f"{prefix}_{split}_x.npy", X)
        np.save(f"{prefix}_{split}_y.npy", y)
        print(f"  → {prefix}_{split}_x.npy {X.shape}，向量長度≈{np.linalg.norm(X[0].astype(np.float32)):.3f}")


# Windows 上 num_workers > 0 時必須有這行，否則每個資料讀取子行程都會重新載入模型
if __name__ == "__main__":
    main()
