"""
分類器 = 一把固定的尺，用來衡量「選出的支援集好不好」，本身不是研究對象。
所有特徵都已 L2 正規化，所以「內積 = 餘弦相似度」。
"""
import numpy as np


def _prototypes(Xs, ys):
    """每個『被選到的』類別取特徵平均 → 正規化，得到類別原型 c_k。"""
    classes, inv = np.unique(ys, return_inverse=True)
    P = np.zeros((len(classes), Xs.shape[1]), np.float32)
    np.add.at(P, inv, Xs)                                  # 同類特徵加總
    P /= np.bincount(inv)[:, None]                         # 除以張數 = 平均
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-12  # 正規化
    return classes, P


def prototype_predict(Xs, ys, Xq, chunk=65536):
    """預測為餘弦相似度最高的原型類別。沒被選到的類別沒有原型 → 永遠猜不到（類別覆蓋問題）。"""
    classes, P = _prototypes(Xs, ys)
    pred = np.empty(len(Xq), dtype=classes.dtype)
    for s in range(0, len(Xq), chunk):                     # 分塊計算，避免池子很大時記憶體爆掉
        pred[s:s + chunk] = classes[(Xq[s:s + chunk] @ P.T).argmax(1)]
    return pred


def prototype_entropy(Xs, ys, Xq, T=0.1, chunk=65536):
    """Entropy 策略用：相似度 / 溫度 T → softmax 得到 p(k|x) → 熵 H(x)。熵越高 = 越不確定。"""
    _, P = _prototypes(Xs, ys)
    H = np.empty(len(Xq), np.float32)
    for s in range(0, len(Xq), chunk):
        logits = (Xq[s:s + chunk] @ P.T) / T
        logits -= logits.max(1, keepdims=True)             # 數值穩定：避免 exp 溢位
        p = np.exp(logits)
        p /= p.sum(1, keepdims=True)
        H[s:s + chunk] = -(p * np.log(p + 1e-12)).sum(1)
    return H


def logreg_predict(Xs, ys, Xq, C=10.0):
    """
    穩健性檢查用的第二把尺。
    C 是正則化強度的倒數；特徵是單位向量、樣本又極少，C 太小會嚴重欠擬合，所以預設 10。
    """
    import warnings
    from sklearn.linear_model import LogisticRegression
    classes = np.unique(ys)
    if len(classes) == 1:
        return np.full(len(Xq), classes[0])
    clf = LogisticRegression(max_iter=1000, C=C)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # 每類只有 1 張時 sklearn 會跳出無害的警告
        clf.fit(Xs, ys)
    return clf.predict(Xq)


CLASSIFIERS = {"proto": prototype_predict, "logreg": logreg_predict}
