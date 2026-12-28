"""同词相遇 AI —— 推理引擎（优化版 v3）

提供课程算法的实时预测：
  * KNN   ：词向量加权融合 + 余弦相似度 K 近邻
  * NB    ：共现计数 + 拉普拉斯平滑的朴素贝叶斯后验
  * 混合  ：两种得分归一化后按可配置权重加权融合
  * LR    ：逻辑回归重排（KNN 筛 Top-K 候选 → L2 二分类重排，numpy 推理）
  * RF    ：随机森林重排（同特征，输出特征重要性）
  * MLP   ：单隐层神经网络重排（强正则 + 早停，作为非线性过拟合对照）

v3 优化点：
  1. 组合特征升级：在 α·v_A+(1-α)·v_B 之外引入 Hadamard 积 v_A⊙v_B，捕捉非线性双词交互
  2. 重排范式：把"2521 类硬选"降为"Top-K 候选二分类重排"，规避类别爆炸与过拟合
  3. 8 维可解释特征（KNN/NB/共现/交互/频率），LR 系数存 npz 实现 numpy-only 推理
  4. RF/MLP 经 joblib 加载，sklearn 缺失时自动降级为 KNN，保证旧部署不崩
  5. 原有混合权重、稳健分位数缩放、PCA 投影、同义判定、对局辅助逻辑保持兼容
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# 重排器特征名（顺序固定，供分析页特征重要性图与训练对齐）
RERANK_FEATURES = [
    "cos(组合向量, C)",
    "cos(v_A, C)",
    "cos(v_B, C)",
    "cos(v_A⊙v_B, C)",
    "NB 后验 P(C|A,B)",
    "count(A, C)",
    "count(B, C)",
    "freq(C)",
]

# 开局词不想太“新闻/专业/军事金融”：这类词和玩家第一轮常见词跨度过大，
# 容易让开局几轮变成鸡同鸭讲；随机开局时跳过它们（不影响正常候选与词库）。
START_BLOCK = {
    "投资", "股票", "数字货币", "保险", "保障", "军队", "维和部队", "军舰", "武器",
    "网络攻击", "个人信息保护", "产品经理", "留守儿童", "乡村振兴", "污水处理",
    "光合作用", "延时摄影", "人像摄影", "指纹识别", "身份认证", "上升星座",
    "情绪价值", "三瓣嘴", "老爹鞋", "转换头", "剪辑师",
}


class SameWordEngine:
    def __init__(self, model_dir: Path | None = None):
        model_dir = Path(model_dir) if model_dir else MODEL_DIR
        data = np.load(model_dir / "model.npz")
        self.vectors = data["vectors"].astype(np.float64)
        # 共现矩阵保持 float32：8481 词表下可省一半内存（600MB→300MB / 实例）
        self.cooc = np.asarray(data["cooc"], dtype=np.float32)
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

        # 词林同义组（可选，由 scripts/import_cilin.py 生成）：词 -> 所在同义词组
        self._syn_groups: dict[str, set[str]] = {}
        syn_path = model_dir.parent / "data" / "processed" / "synonym_groups.json"
        if syn_path.exists():
            try:
                for group in json.loads(syn_path.read_text(encoding="utf-8")).get("groups", []):
                    g = frozenset(group)
                    for w in g:
                        self._syn_groups[w] = g
            except Exception:
                self._syn_groups = {}

        # 预训练向量缺失、靠兜底的词（见 swap_report.json）：不作为机器人候选，
        # 其向量只用于 OOV 近似与相似度展示
        self.fallback_words: set[str] = set()
        swap_path = model_dir.parent / "data" / "processed" / "swap_report.json"
        if swap_path.exists():
            try:
                self.fallback_words = set(
                    json.loads(swap_path.read_text(encoding="utf-8")).get("missing", []))
            except Exception:
                self.fallback_words = set()

        self._norms = np.linalg.norm(self.vectors, axis=1) + 1e-12
        self._rowsum = self.cooc.sum(axis=1, dtype=np.float64)
        self._freq = self._rowsum + 1.0
        self._log_prior = np.log(self._freq / self._freq.sum())
        self.vocab_size = len(self.words)

        # 常用词池（scripts/build_generality.py 按通用语料词频生成）：
        # 连续 2 轮没对上时，机器人只在常用词里挑候选，避免一直说急诊/门诊/打针这类具体词
        self._general_mask: np.ndarray | None = None
        gen_path = model_dir.parent / "data" / "processed" / "word_generality.json"
        if gen_path.exists():
            try:
                gen = json.loads(gen_path.read_text(encoding="utf-8"))
                mask = np.zeros(len(self.words), dtype=bool)
                for w in gen.get("general_words", []):
                    idx = self.index.get(w)
                    if idx is not None:
                        mask[idx] = True
                if mask.any():
                    self._general_mask = mask
            except Exception:
                self._general_mask = None

        # 重排器（LR 系数从 npz 读，numpy 推理；RF/MLP 从 joblib 读）
        self._load_rerankers(model_dir, data)

    # ---------------------------------------------------------- 重排器装载
    def _load_rerankers(self, model_dir: Path, data) -> None:
        """LR 系数存于 model.npz（numpy-only 推理）；RF/MLP 存 joblib（需 sklearn）。"""
        self._lr_coef = None
        self._lr_intercept = 0.0
        self._lr_mean = np.zeros(len(RERANK_FEATURES))
        self._lr_std = np.ones(len(RERANK_FEATURES))
        if "lr_coef" in data.files:
            self._lr_coef = data["lr_coef"].astype(np.float64)
            self._lr_intercept = float(data["lr_intercept"])
            self._lr_mean = data["lr_mean"].astype(np.float64)
            self._lr_std = data["lr_std"].astype(np.float64) + 1e-12

        self._rf = None
        self._mlp = None  # (scaler, mlp)
        try:
            import joblib  # noqa
            rf_path = model_dir / "rerank_rf.joblib"
            if rf_path.exists():
                self._rf = joblib.load(rf_path)
            mlp_path = model_dir / "rerank_mlp.joblib"
            if mlp_path.exists():
                self._mlp = joblib.load(mlp_path)
        except Exception:
            # sklearn / joblib 缺失时优雅降级，RF/MLP 不可用但 KNN/NB/LR 仍可用
            pass

    def set_rerankers(self, rr: dict) -> None:
        """CV 评估时把当前折训练好的重排器直接注入引擎，无需落盘。"""
        self._lr_coef = np.asarray(rr["lr_coef"], dtype=np.float64)
        self._lr_intercept = float(rr["lr_intercept"])
        self._lr_mean = np.asarray(rr["lr_mean"], dtype=np.float64)
        self._lr_std = np.asarray(rr["lr_std"], dtype=np.float64) + 1e-12
        self._rf = rr.get("rf")
        self._mlp = (rr.get("mlp_scaler"), rr.get("mlp")) if rr.get("mlp") is not None else None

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
        """词库外 OOV 的词形近邻。

        旧版只按字符重叠、并列时按词表顺序随便取一个（如「预习」被近似成「预报」，
        导致 预习+考试 → 气象/天气）。现在并列时优先词尾相同、其次词头相同：
        中文合成词的中心语义常在词尾（预习/复习/自习 共享「习」），
        比共享「预」的预报/预约/预测更可能是同一类词。
        """
        chars = set(word)
        tail = word[-1] if word else ""
        head = word[0] if word else ""
        scored = []
        for cand in self.words:
            overlap = len(chars & set(cand)) / max(1, min(len(word), len(cand)))
            if overlap <= 0:
                continue
            score = overlap
            if cand and cand[-1] == tail:
                score += 0.30
            if len(word) > 1 and len(cand) > 1 and cand[0] == head:
                score += 0.05
            scored.append((score, cand))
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
        """双路约束联想分（v4）：候选要同时贴近玩家和机器人上一轮的词。

        旧版把「组合向量、A、B」三路余弦取 max，只要贴着其中一方就能拿高分，
        机器人容易沿着单侧词链一路跑偏（比如 火锅+冬天 → 夏天/秋天）。
        新版改为两道约束的几何融合：
          主路  cos_combo = cos(α·v_A + (1-α)·v_B, C)        组合语义方向
          约束  geo = sqrt(max(cos(v_A,C),0) · max(cos(v_B,C),0))  双侧共同认可
          总分  sqrt(max(cos_combo,0) · geo)
        任意一侧不沾边（余弦 ≤ 0）总分为 0，不会再出现只看一方的候选。
        """
        v = self.combine_vec(a, b, alpha)
        combo = np.maximum(self.vectors @ v, 0.0)
        va = self._vec(a)
        vb = self._vec(b)
        va = va / (np.linalg.norm(va) + 1e-12)
        vb = vb / (np.linalg.norm(vb) + 1e-12)
        cos_a = np.maximum(self.vectors @ va, 0.0)
        cos_b = np.maximum(self.vectors @ vb, 0.0)
        geo = np.sqrt(cos_a * cos_b)
        return np.sqrt(combo * geo)

    # -------------------------------------------------------- 重排特征矩阵
    def _resolve_idx(self, word: str) -> int | None:
        """词库内直接取下标；OOV 用字符重叠最近的已知词近似（与 NB 兜底一致）。"""
        idx = self.index.get(word)
        if idx is not None:
            return idx
        approx = self.nearest_known(word, k=1)
        return self.index[approx[0]] if approx else None

    def rerank_feature_matrix(self, a: str, b: str,
                              alpha: float = 0.5, smoothing: float = 1.0) -> np.ndarray:
        """构造全词表 8 维重排特征矩阵，行数 = vocab_size。

        特征（与 RERANK_FEATURES 对齐）：
          0 cos(组合向量, C)     —— KNN 几何信号
          1 cos(v_A, C)          —— A 与 C 的直接相似度
          2 cos(v_B, C)          —— B 与 C 的直接相似度
          3 cos(v_A⊙v_B, C)      —— Hadamard 积，捕捉 A、B 非线性交互对齐 C
          4 NB 后验 P(C|A,B)     —— 概率信号
          5 count(A, C)          —— A、C 共现计数
          6 count(B, C)          —— B、C 共现计数
          7 freq(C)              —— C 的边际频率（先验）
        """
        va = self._vec(a)
        vb = self._vec(b)
        # _vec 已是单位向量（LSA 输出归一化），保险起见再归一
        va = va / (np.linalg.norm(va) + 1e-12)
        vb = vb / (np.linalg.norm(vb) + 1e-12)

        v_combo = alpha * va + (1 - alpha) * vb
        nc = np.linalg.norm(v_combo)
        v_combo = v_combo / nc if nc > 1e-9 else v_combo

        interact = va * vb  # 逐元素积，双词交互
        ni = np.linalg.norm(interact)
        interact = interact / ni if ni > 1e-9 else interact

        V = self.vectors  # 行已归一，V @ x 即为与各词的余弦
        cos_combo = V @ v_combo
        cos_a = V @ va
        cos_b = V @ vb
        cos_int = V @ interact

        logp = self.nb_logpost(a, b, smoothing)
        prob = np.exp(logp - logp.max())
        prob = prob / prob.sum()

        ia = self._resolve_idx(a)
        ib = self._resolve_idx(b)
        n = self.vocab_size
        count_ac = self.cooc[:, ia] if ia is not None else np.zeros(n)
        count_bc = self.cooc[:, ib] if ib is not None else np.zeros(n)

        feats = np.stack([
            cos_combo, cos_a, cos_b, cos_int, prob, count_ac, count_bc, self._freq,
        ], axis=1)
        return feats

    def _score_lr(self, X: np.ndarray) -> np.ndarray:
        """逻辑回归重排：sigmoid((X-mean)/std @ coef + intercept)，numpy 推理。"""
        if self._lr_coef is None:
            return None
        Xs = (X - self._lr_mean) / self._lr_std
        z = Xs @ self._lr_coef + self._lr_intercept
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def _score_rf(self, X: np.ndarray):
        if self._rf is None:
            return None
        return self._rf.predict_proba(X)[:, 1]

    def _score_mlp(self, X: np.ndarray):
        if self._mlp is None or self._mlp[0] is None:
            return None
        scaler, mlp = self._mlp
        return mlp.predict_proba(scaler.transform(X))[:, 1]

    def nb_logpost(self, a: str, b: str, smoothing: float = 1.0) -> np.ndarray:
        """log P(C|A,B) ∝ log P(C) + log P(A|C) + log P(B|C)，拉普拉斯平滑。"""
        ia = self.index.get(a)
        ib = self.index.get(b)

        # 两个词独立兜底，避免双 OOV 时只补一个、另一个保持 None 触发广播异常
        if ia is None:
            approx_a = self.nearest_known(a, k=1)
            if not approx_a:
                return self._log_prior.copy()
            ia = self.index[approx_a[0]]
        if ib is None:
            approx_b = self.nearest_known(b, k=1)
            if not approx_b:
                return self._log_prior.copy()
            ib = self.index[approx_b[0]]

        s = float(smoothing)
        denom = self._rowsum + s * self.vocab_size
        p_a_given_c = (self.cooc[:, ia] + s) / denom
        p_b_given_c = (self.cooc[:, ib] + s) / denom
        return self._log_prior + np.log(p_a_given_c) + np.log(p_b_given_c)

    @staticmethod
    def _robust_scale(x: np.ndarray) -> np.ndarray:
        """稳健 min-max 缩放，用 5%/95% 分位数抑制极端值。"""
        lo = np.percentile(x, 5)
        hi = np.percentile(x, 95)
        scaled = (x - lo) / max(hi - lo, 1e-12)
        return np.clip(scaled, 0.0, 1.0)

    def scores(self, a: str, b: str, model: str = "knn",
               alpha: float = 0.5, smoothing: float = 1.0,
               mix_weight: float = 0.5) -> tuple[np.ndarray, str]:
        if model == "nb":
            logp = self.nb_logpost(a, b, smoothing)
            prob = np.exp(logp - logp.max())
            return prob / prob.sum(), "后验概率"
        if model == "mix":
            # 排名融合（RRF）：两边各自排序后按名次取倒数相加，避免量纲不可比的问题
            knn = self.knn_scores(a, b, alpha)
            logp = self.nb_logpost(a, b, smoothing)
            # 共现稀疏时 NB 后验退化为按词频排序，只会推出大路词；
            # 只保留与 A 或 B 有真实共现记录的词参与 NB 排名
            ia = self._resolve_idx(a)
            ib = self._resolve_idx(b)
            if ia is not None or ib is not None:
                cooc_sum = np.zeros(self.vocab_size)
                if ia is not None:
                    cooc_sum += self.cooc[:, ia]
                if ib is not None:
                    cooc_sum += self.cooc[:, ib]
                logp = np.where(cooc_sum > 0, logp, -1e9)
            prob = np.exp(logp - logp.max())
            prob = prob / prob.sum()
            rank_k = np.argsort(np.argsort(-knn)).astype(np.float64)
            rank_p = np.argsort(np.argsort(-prob)).astype(np.float64)
            # 语义排名为主、共现排名为辅（1 : 0.35），避免贝叶斯侧的大路词主导结果
            return 1.0 / (rank_k + 61.0) + 0.35 / (rank_p + 61.0), "融合得分"
        if model in ("lr", "rf", "mlp"):
            X = self.rerank_feature_matrix(a, b, alpha, smoothing)
            if model == "lr":
                s = self._score_lr(X)
                if s is not None:
                    return s, "逻辑回归重排"
            elif model == "rf":
                s = self._score_rf(X)
                if s is not None:
                    return s, "随机森林重排"
            else:
                s = self._score_mlp(X)
                if s is not None:
                    return s, "神经网络重排"
            # 重排器未就绪（sklearn 缺失或未训练）→ 降级为 KNN
            return self.knn_scores(a, b, alpha), "余弦相似度（双侧约束）"
        return self.knn_scores(a, b, alpha), "余弦相似度（双侧约束）"

    def project(self, vec: np.ndarray) -> list[float]:
        centered = vec - self.pca_mean
        xy = self.pca_comp @ centered
        return [round(float(xy[0]), 4), round(float(xy[1]), 4)]

    # ------------------------------------------------------------------ 预测
    def _ordered_candidates(self, raw: np.ndarray, blocked: set[str],
                            general_only: bool = False) -> list[int]:
        """按分数从高到低返回未被屏蔽的词下标；general_only 时只在常用词池里取。"""
        if general_only and self._general_mask is not None:
            idxs = np.where(self._general_mask)[0]
            idxs = idxs[np.argsort(-raw[idxs])]
            order = [int(i) for i in idxs if self.words[int(i)] not in blocked]
            # 常用词池里可用的候选太少时退回全词表，避免无词可选
            if len(order) >= 12:
                return order
        return [int(i) for i in np.argsort(-raw) if self.words[int(i)] not in blocked]

    def rank(self, a: str, b: str, model: str = "knn", alpha: float = 0.5,
             smoothing: float = 1.0, topn: int = 8, exclude=(),
             mix_weight: float = 0.5, general_only: bool = False) -> list[dict]:
        raw, label = self.scores(a, b, model, alpha, smoothing, mix_weight)
        blocked = {a, b, *exclude, *self.fallback_words}
        order = self._ordered_candidates(raw, blocked, general_only)
        out = []
        for idx_i in order:
            word = self.words[idx_i]
            out.append({
                "word": word,
                "score": round(float(raw[idx_i]), 4),
                "label": label,
            })
            if len(out) >= topn:
                break
        return out

    def predict(self, a: str, b: str, model: str = "knn", alpha: float = 0.5,
                smoothing: float = 1.0, temperature: float = 0.35,
                exclude=(), topn: int = 5, rng: random.Random | None = None,
                mix_weight: float = 0.5,
                style_vec: np.ndarray | None = None,
                style_weight: float = 0.0,
                general_only: bool = False) -> dict:
        rng = rng or random
        raw, label = self.scores(a, b, model, alpha, smoothing, mix_weight)
        blocked = {a, b, *exclude, *self.fallback_words}

        pool = []
        for idx_i in self._ordered_candidates(raw, blocked, general_only):
            word = self.words[idx_i]
            pool.append([word, float(raw[idx_i])])
            if len(pool) >= max(topn, 12):
                break

        top = max(p[1] for p in pool) if pool else 0.0
        # 采样前把候选分数做 min-max 归一化到 [0, 1]，再除以难度温度做 softmax。
        # 原因：混合模型的 RRF 分数只有 0.015~0.022、朴素贝叶斯后验约 0.01，
        # 直接拿绝对分差除以温度几乎等于均匀随机，温和/标准/大胆三个难度没有区别。
        vals = [s for _, s in pool]
        lo = min(vals) if vals else 0.0
        span = (top - lo) if pool else 0.0
        norm = [((s - lo) / span) if span > 1e-12 else 1.0 for s in vals]
        weights = [math.exp((n - 1.0) / max(temperature, 1e-6)) for n in norm]

        # 风格偏好：与玩家历史用词越贴近的候选越容易被选中（后程"越玩越懂你"）。
        # 用线性加成而非指数，且权重封顶较低，避免盖过当前词对的语义信号导致跑题
        if style_vec is not None and style_weight > 0 and pool:
            V = self.vectors
            for i, (word, _) in enumerate(pool):
                idx_i = self.index.get(word)
                if idx_i is not None:
                    weights[i] *= 1.0 + style_weight * max(0.0, float(V[idx_i] @ style_vec))

        ranked = sorted(zip(pool, weights), key=lambda x: -x[1])[:topn]
        pool = [p for p, _ in ranked]
        weights = [w for _, w in ranked]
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
        """同义判定：只采信词库人工标注的同义词对。

        词向量空间会把同一话题的词挤在一起（如 冰雹/晴天/季风 相似度都≈1.0），
        阈值判定会误报，因此相似度只作展示参考，不作为自动判定依据。
        """
        sim = self.similarity(a, b)
        curated = any({a, b} == set(pair) for pair in self.params.get("synonyms", []))
        if not curated:
            ga = self._syn_groups.get(a)
            curated = bool(ga and b in ga)
        return {
            "similarity": round(sim, 4),
            "curated": curated,
            "suggest": curated,
        }

    # -------------------------------------------------------------- 对局辅助
    def random_start_word(self, rng: random.Random | None = None, exclude=(),
                          prefer_general: bool = True) -> str:
        rng = rng or random
        pool = [w for w in self.start_pool if w not in set(exclude) and w not in START_BLOCK]
        if prefer_general and self._general_mask is not None:
            common = [w for w in pool if self._general_mask[self.index[w]]]
            if common:
                pool = common
        return rng.choice(pool or [w for w in self.start_pool if w not in START_BLOCK] or self.start_pool)
