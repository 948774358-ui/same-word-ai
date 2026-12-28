"""同词相遇 AI —— 推理引擎

提供两个课程算法的实时预测：
  * KNN   ：词向量加权融合 + 余弦相似度 K 近邻
  * NB    ：共现计数 + 拉普拉斯平滑的朴素贝叶斯后验
  * 混合  ：两种得分归一化后加权融合

以及 PCA 二维投影、同义判定、词库外输入兜底。
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


class SameWordEngine:
    def __init__(self, model_dir: Path | None = None):
        model_dir = Path(model_dir) if model_dir else MODEL_DIR
        data = np.load(model_dir / "model.npz")
        self.vectors = data["vectors"].astype(np.float64)
        self.cooc = data["cooc"].astype(np.float64)
        self.pca_coords = data["pca_coords"]
        self.pca_mean = data["pca_mean"].astype(np.float64)
        self.pca_comp = data["pca_comp"].astype(np.float64)

        meta = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.words: list[str] = meta["words"]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.params: dict = meta["params"]
        self.start_pool: list[str] = meta["start_pool"]
        self.pca_points: list[dict] = meta["pca_points"]
        self.clusters: list[dict] = meta["clusters"]

        self._norms = np.linalg.norm(self.vectors, axis=1) + 1e-12
        self._rowsum = self.cooc.sum(axis=1)
        self._freq = self._rowsum + 1.0
        self._log_prior = np.log(self._freq / self._freq.sum())
        self.vocab_size = len(self.words)

    # ------------------------------------------------------------------ 基础
    def has(self, word: str) -> bool:
        return word in self.index

    def _vec(self, word: str) -> np.ndarray:
        """词向量；词库外的词用字符重叠最高的已知词近似。"""
        idx = self.index.get(word)
        if idx is not None:
            return self.vectors[idx]
        approx = self.nearest_known(word, k=1)
        if approx:
            return self.vectors[self.index[approx[0]]]
        return np.zeros(self.vectors.shape[1])

    def nearest_known(self, word: str, k: int = 4) -> list[str]:
        scored = []
        chars = set(word)
        for cand in self.words:
            overlap = len(chars & set(cand)) / max(1, min(len(word), len(cand)))
            if overlap > 0:
                scored.append((overlap, cand))
        scored.sort(key=lambda x: (-x[0], len(x[1])))
        return [c for _, c in scored[:k]]

    def similarity(self, a: str, b: str) -> float:
        va, vb = self._vec(a), self._vec(b)
        return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))

    # -------------------------------------------------------------- 特征组合
    def combine_vec(self, a: str, b: str, alpha: float = 0.5) -> np.ndarray:
        """组合概念向量：v = alpha * v_A + (1 - alpha) * v_B，再做 L2 归一化。"""
        v = alpha * self._vec(a) + (1 - alpha) * self._vec(b)
        norm = np.linalg.norm(v)
        return v / norm if norm > 1e-9 else v

    def knn_scores(self, a: str, b: str, alpha: float = 0.5) -> np.ndarray:
        v = self.combine_vec(a, b, alpha)
        return self.vectors @ v / self._norms

    def nb_logpost(self, a: str, b: str, smoothing: float = 1.0) -> np.ndarray:
        """log P(C|A,B) ∝ log P(C) + log P(A|C) + log P(B|C)，拉普拉斯平滑。"""
        ia = self.index.get(a)
        ib = self.index.get(b)
        if ia is None or ib is None:
            approx = self.nearest_known(a if ia is None else b, k=1)
            if not approx:
                return self._log_prior.copy()
            if ia is None:
                ia = self.index[approx[0]]
            else:
                ib = self.index[approx[0]]

        s = float(smoothing)
        denom = self._rowsum + s * self.vocab_size
        p_a_given_c = (self.cooc[:, ia] + s) / denom
        p_b_given_c = (self.cooc[:, ib] + s) / denom
        return self._log_prior + np.log(p_a_given_c) + np.log(p_b_given_c)

    def scores(self, a: str, b: str, model: str = "knn",
               alpha: float = 0.5, smoothing: float = 1.0) -> tuple[np.ndarray, str]:
        if model == "nb":
            logp = self.nb_logpost(a, b, smoothing)
            prob = np.exp(logp - logp.max())
            return prob / prob.sum(), "后验概率"
        if model == "mix":
            knn = self.knn_scores(a, b, alpha)
            knn_n = (knn - knn.min()) / (knn.max() - knn.min() + 1e-12)
            logp = self.nb_logpost(a, b, smoothing)
            prob = np.exp(logp - logp.max())
            prob = prob / prob.sum()
            return 0.5 * knn_n + 0.5 * prob, "融合得分"
        return self.knn_scores(a, b, alpha), "余弦相似度"

    def project(self, vec: np.ndarray) -> list[float]:
        centered = vec - self.pca_mean
        xy = self.pca_comp @ centered
        return [round(float(xy[0]), 4), round(float(xy[1]), 4)]

    # ------------------------------------------------------------------ 预测
    def rank(self, a: str, b: str, model: str = "knn", alpha: float = 0.5,
             smoothing: float = 1.0, topn: int = 8, exclude=()) -> list[dict]:
        raw, label = self.scores(a, b, model, alpha, smoothing)
        blocked = {a, b, *exclude}
        order = np.argsort(-raw)
        out = []
        for idx in order:
            word = self.words[int(idx)]
            if word in blocked:
                continue
            out.append({
                "word": word,
                "score": round(float(raw[idx]), 4),
                "label": label,
            })
            if len(out) >= topn:
                break
        return out

    def predict(self, a: str, b: str, model: str = "knn", alpha: float = 0.5,
                smoothing: float = 1.0, temperature: float = 0.35,
                exclude=(), topn: int = 5, rng: random.Random | None = None) -> dict:
        rng = rng or random
        raw, label = self.scores(a, b, model, alpha, smoothing)
        blocked = {a, b, *exclude}

        pool = []
        for idx in np.argsort(-raw):
            word = self.words[int(idx)]
            if word in blocked:
                continue
            pool.append((word, float(raw[idx])))
            if len(pool) >= topn:
                break

        top = max(pool, key=lambda x: x[1])[1] if pool else 0.0
        weights = [math.exp((score - top) / max(temperature, 1e-6)) for _, score in pool]
        total = sum(weights) or 1.0
        pick_word = rng.choices([w for w, _ in pool], weights=weights, k=1)[0]

        candidates = [{"word": w, "score": round(s, 4), "label": label} for w, s in pool]
        combined = self.combine_vec(a, b, alpha)

        # PCA 星座图：候选词 + 组合向量
        points = [
            {"word": w, "x": float(self.pca_coords[self.index[w]][0]),
             "y": float(self.pca_coords[self.index[w]][1]), "kind": "candidate", "rank": i}
            for i, (w, _) in enumerate(pool) if w in self.index
        ]
        points.append({"word": "组合向量", **dict(zip("xy", self.project(combined))), "kind": "combo"})
        for name, word in (("你", a), ("机器人", b)):
            if word in self.index:
                points.append({"word": word,
                               "x": float(self.pca_coords[self.index[word]][0]),
                               "y": float(self.pca_coords[self.index[word]][1]),
                               "kind": name})

        return {
            "word": pick_word,
            "candidates": candidates,
            "score_label": label,
            "combination": self.project(combined),
            "pca_points": points,
            "vocab_size": self.vocab_size,
        }

    # ------------------------------------------------------------------ 同义
    def synonym_check(self, a: str, b: str) -> dict:
        sim = self.similarity(a, b)
        curated = any({a, b} == set(pair) for pair in self.params.get("synonyms", []))
        return {
            "similarity": round(sim, 4),
            "curated": curated,
            "suggest": curated or sim >= self.params.get("synonym_threshold", 0.78),
        }

    # -------------------------------------------------------------- 对局辅助
    def random_start_word(self, rng: random.Random | None = None, exclude=()) -> str:
        rng = rng or random
        pool = [w for w in self.start_pool if w not in set(exclude)]
        return rng.choice(pool or self.start_pool)
