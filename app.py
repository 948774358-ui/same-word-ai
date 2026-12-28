"""同词相遇 AI —— Flask 应用入口。

页面：
  /           对局页（即首页，打开即玩）
  /analysis   模型分析页

接口：
  POST /api/start          开局，生成对局与机器人初始词
  POST /api/submit         提交本轮词语，返回机器人预测与候选词
  POST /api/synonym        确认或放弃同义判定
  GET  /api/metrics        模型评估指标
  GET  /api/pca            PCA 词向量散点
  GET  /api/lexicon        词库（输入建议）
"""

from __future__ import annotations

import json
import os
import random
import re
import secrets
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, redirect, render_template, request

from ml_engine import SameWordEngine

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
METRICS_PATH = BASE_DIR / "data" / "processed" / "metrics.json"
LOG_DIR = BASE_DIR / "data" / "logs"

MAX_ROUNDS = 15
MAX_SESSIONS = 300
MAX_HINTS = 2
# 心有灵犀：擦肩（玩家词进入机器人候选）累计达到该次数即判相遇
NEAR_MEET_LIMIT = 2
STYLE_FROM_ROUND = 5
DURATIONS = (30, 60)
DIFFICULTY = {
    "calm": {"label": "温和", "temperature": 0.06},
    "standard": {"label": "标准", "temperature": 0.35},
    "wild": {"label": "大胆", "temperature": 0.85},
}
MODELS = {
    "knn": "KNN 词向量模型",
    "nb": "朴素贝叶斯共现模型",
    "mix": "混合模型",
}

app = Flask(__name__)
app.json.ensure_ascii = False
app.config["JSON_SORT_KEYS"] = False

engine = SameWordEngine(MODEL_DIR)
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
# 常用词池规模（scripts/build_generality.py 生成），展示在模型解析页
_general_path = BASE_DIR / "data" / "processed" / "word_generality.json"
if _general_path.exists():
    try:
        _gen = json.loads(_general_path.read_text(encoding="utf-8"))
        metrics["generality_count"] = _gen.get("general_count")
        metrics["generality_threshold"] = _gen.get("threshold")
        metrics["general_vocab_size"] = _gen.get("vocab_size")
    except Exception:
        pass
lexicon_meta = json.loads((MODEL_DIR / "vocab.json").read_text(encoding="utf-8"))

games: dict[str, dict] = {}
lock = threading.Lock()
log_lock = threading.Lock()
WORD_RE = re.compile(r"^[\u4e00-\u9fa5A-Za-z0-9]{1,8}$")


def write_log(event: str, **fields) -> None:
    """把对局事件追加写入 data/logs/game_events_YYYYMM.jsonl，供 scripts/train_from_logs.py 学习。

    只追加、不阻塞游戏：写日志失败不影响正常对局。
    """
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        now = datetime.now()
        rec = {"ts": now.isoformat(timespec="seconds"), "event": event, **fields}
        path = LOG_DIR / f"game_events_{now.strftime('%Y%m')}.jsonl"
        line = json.dumps(rec, ensure_ascii=False)
        with log_lock:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception:
        pass


def cleanup_sessions() -> None:
    if len(games) <= MAX_SESSIONS:
        return
    oldest = sorted(games.items(), key=lambda kv: kv[1]["created_at"])[: len(games) - MAX_SESSIONS]
    for sid, _ in oldest:
        games.pop(sid, None)


def public_path(game: dict) -> list[dict]:
    return [
        {"round": e["round"], "player": e["player"], "ai": e["ai"],
         "meet": e["meet"], "timeout": e["timeout"], "kind": e.get("kind", "")}
        for e in game["path"]
    ]


def ranking_explain(game: dict, result: dict) -> str:
    top = result["candidates"][0]
    model = game["model"]
    style_note = ""
    if game.get("style_weight"):
        style_note = (f" 另外从第 {STYLE_FROM_ROUND} 轮起，它还会参考你前几轮的用词风格"
                      f"（偏好权重 {game['style_weight']:.2f}），越玩越懂你。")
    if model == "nb":
        return (f"朴素贝叶斯在 {result['vocab_size']} 个候选词上计算后验概率 "
                f"P(C | 上一轮两个词)，「{top['word']}」的后验概率最高（{top['score']:.4f}）。{style_note}")
    if model == "mix":
        return (f"混合模型以 KNN 余弦相似度（双侧约束）排名为主、朴素贝叶斯共现排名为辅"
                f"（1 : 0.35）做倒数排名融合（RRF），共现只给与上一对词真实共现过的词投票，"
                f"「{top['word']}」融合得分最高（{top['score']:.4f}）。{style_note}")
    if model == "lr":
        return (f"逻辑回归重排：先用 KNN 筛出合理候选，再用 L2 正则的逻辑回归在 8 维特征上"
                f"重新打分，「{top['word']}」重排得分最高（{top['score']:.4f}）。{style_note}")
    if model == "rf":
        return (f"随机森林重排：120 棵限深决策树在 8 维特征上对候选投票，"
                f"「{top['word']}」被判为正例的概率最高（{top['score']:.4f}）。{style_note}")
    if model == "mlp":
        return (f"神经网络重排：单隐层 8 神经元 MLP（强 L2 + 早停）在 8 维特征上重排，"
                f"「{top['word']}」输出概率最高（{top['score']:.4f}）。{style_note}")
    return (f"把上一轮两个词的向量按 α={game['alpha']} 融合成组合向量：候选词先要和组合向量像（主路），"
            f"还要同时贴近你、贴近它各自上一轮的词（双侧约束），两路几何平均后"
            f"「{top['word']}」得分最高（{top['score']:.3f}）。任意一侧不沾边会被压到 0 分，"
            f"所以它不会只跟着一边跑。{style_note}")


@app.route("/")
def game_page():
    """对局页即首页：打开就能玩，不设独立落地页。"""
    return render_template("game.html", params=lexicon_meta["params"])


@app.route("/game")
def game_redirect():
    return redirect("/")


@app.route("/analysis")
def analysis_page():
    return render_template("analysis.html", metrics=metrics)


@app.post("/api/start")
def api_start():
    data = request.get_json(silent=True) or {}
    model = data.get("model") if data.get("model") in MODELS else "knn"
    duration = int(data.get("duration") or 60)
    if duration not in DURATIONS:
        duration = 60
    difficulty = data.get("difficulty") if data.get("difficulty") in DIFFICULTY else "calm"

    ai_word = engine.random_start_word(random)
    session_id = secrets.token_urlsafe(9)
    # KNN / LR / RF / MLP 用 KNN 最优 alpha；mix 用 alpha_mix；NB 不用 alpha
    if model in ("mix",):
        alpha = lexicon_meta["params"]["alpha_mix"]
    else:
        alpha = lexicon_meta["params"]["alpha"]
    smoothing = lexicon_meta["params"]["smoothing"]
    mix_weight = lexicon_meta["params"].get("mix_weight", 0.5)

    with lock:
        cleanup_sessions()
        games[session_id] = {
            "id": session_id,
            "created_at": datetime.now().timestamp(),
            "model": model,
            "duration": duration,
            "difficulty": difficulty,
            "temperature": DIFFICULTY[difficulty]["temperature"],
            "alpha": alpha,
            "smoothing": smoothing,
            "mix_weight": mix_weight,
            "round": 1,
            "phase": "awaiting",
            "ai_word": ai_word,
            "hints_left": MAX_HINTS,
            "near_misses": 0,
            "prev_player": None,
            "prev_ai": None,
            "anchor_player": None,   # 最近一次玩家没超时的词（超时轮不拿"（超时）"去预测）
            "prev_timeout": False,
            "stale_rounds": 0,       # 连续没对上（无相遇/擦肩）的轮数，>=2 时机器人切回常用词
            "used": set(),
            "path": [],
            "status": "playing",
            "started_at": datetime.now().timestamp(),
        }

    write_log("start", session_id=session_id, model=model, duration=duration,
              difficulty=difficulty, ai_word=ai_word, vocab_size=engine.vocab_size)

    return jsonify({
        "session_id": session_id,
        "round": 1,
        "model": model,
        "model_label": MODELS[model],
        "duration": duration,
        "difficulty": difficulty,
        "difficulty_label": DIFFICULTY[difficulty]["label"],
        "alpha": round(alpha, 2),
        "smoothing": smoothing,
        "vocab_size": engine.vocab_size,
        "hints_left": MAX_HINTS,
        "near_misses": 0,
    })


@app.post("/api/submit")
def api_submit():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id", "")
    game = games.get(session_id)
    if not game:
        return jsonify({"error": "对局不存在或已过期，请重新开始"}), 404
    if game["status"] != "playing" or game["phase"] != "awaiting":
        return jsonify({"error": "本局已结束，请重新开始"}), 409

    timed_out = bool(data.get("timeout"))
    raw_word = str(data.get("word") or "").strip()
    if timed_out:
        word = "（超时）"
    else:
        if not raw_word:
            return jsonify({"error": "先写一个词再揭晓"}), 400
        if not WORD_RE.match(raw_word):
            return jsonify({"error": "只支持 1–8 个汉字、字母或数字"}), 400
        word = raw_word

    round_no = game["round"]
    oov = False
    mapped = None
    candidates: list[dict] = []
    score_label = ""
    pca_points: list[dict] = []
    combination = [0.0, 0.0]
    general_mode = False
    stale_before = game.get("stale_rounds", 0)

    if round_no == 1:
        ai_word = game["ai_word"]
        explain = "开局轮：机器人从常用词库中随机抽取了一个词，你则自由写下第一个词。"
        score_label = "随机"
    else:
        # 收敛机制：轮次越靠后温度越低，机器人选词越确定，后程更容易相遇
        eff_temp = max(0.05, game["temperature"] * (0.8 ** max(0, round_no - 4)))
        # 风格偏好：从第 5 轮起参考玩家历史用词，越玩越懂你的词汇习惯
        style_vec = None
        style_weight = 0.0
        if round_no >= STYLE_FROM_ROUND:
            history = [e["player"] for e in game["path"] if not e["timeout"]][-6:]
            recency = [0.6, 0.6, 0.8, 0.8, 1.0, 1.0][-len(history):]
            vecs = []
            for w, weight in zip(history, recency):
                v = engine._vec(w)
                n = float(np.linalg.norm(v))
                if n > 1e-6:
                    vecs.append((v / n) * weight)
            if vecs:
                centre = np.mean(vecs, axis=0)
                norm = float(np.linalg.norm(centre))
                if norm > 1e-6:
                    style_vec = centre / norm
                    style_weight = min(0.6, 0.12 * (round_no - STYLE_FROM_ROUND + 1))
        game["style_weight"] = style_weight
        # 上一轮玩家超时：不用「（超时）」作为词对输入，回退到最近一次有效玩家词
        pred_a = game["prev_player"]
        if game.get("prev_timeout"):
            pred_a = game.get("anchor_player") or game["prev_player"]
        pred_b = game["prev_ai"]
        # 连续 2 轮没对上（无相遇/擦肩）：切回常用词模式，避免一直说急诊/门诊/打针这类具体词
        general_mode = stale_before >= 2
        if general_mode:
            eff_temp = max(0.05, eff_temp * 0.55)
        result = engine.predict(
            pred_a, pred_b,
            model=game["model"],
            alpha=game["alpha"],
            smoothing=game["smoothing"],
            temperature=eff_temp,
            exclude=game["used"],
            topn=8,
            rng=random,
            mix_weight=game.get("mix_weight", 0.5),
            style_vec=style_vec,
            style_weight=style_weight,
            general_only=general_mode,
        )
        ai_word = result["word"]
        candidates = result["candidates"]
        score_label = result["score_label"]
        pca_points = result["pca_points"]
        combination = result["combination"]
        explain = ranking_explain(game, result)
        if general_mode:
            explain += (f" 已连续 {stale_before} 轮没对上，这一轮机器人切回常用词模式"
                        f"（只从常用词池里挑候选），不再说急诊、门诊、打针这类具体词。")

    if not engine.has(word) and not timed_out:
        oov = True
        near = engine.nearest_known(word, k=1)
        mapped = near[0] if near else None

    exact = word == ai_word

    # 擦肩机制：玩家的词出现在机器人本轮候选中，记下名次
    # 已经一字不差地相遇时不再算擦肩，否则前端会显示「擦肩而过」而不是「相遇」
    near_miss = None
    if not timed_out and candidates and not exact:
        for i, cand in enumerate(candidates):
            if cand["word"] == word:
                near_miss = i + 1
                game["near_misses"] += 1
                break

    # 心有灵犀：擦肩累计满 NEAR_MEET_LIMIT 次，直接判相遇
    soul = bool(near_miss and game["near_misses"] >= NEAR_MEET_LIMIT)

    synonym = {"suggest": False, "similarity": 0.0, "curated": False}
    if not (exact or soul) and not timed_out and round_no > 0:
        synonym = engine.synonym_check(word, ai_word)

    meet = bool(exact) or soul
    entry = {
        "round": round_no,
        "player": word,
        "ai": ai_word,
        "meet": meet,
        "kind": "exact" if exact else ("soul" if soul else ""),
        "timeout": timed_out,
    }
    game["path"].append(entry)
    game["used"].update({word, ai_word})
    game["prev_player"] = word
    game["prev_ai"] = ai_word
    # 超时轮不更新预测锚点；若一局开头就超时，用常用起始词占位
    if not timed_out:
        game["anchor_player"] = word
    elif not game.get("anchor_player"):
        game["anchor_player"] = engine.random_start_word(random)
    game["prev_timeout"] = timed_out
    # 连续没对上计数：从第 2 轮起统计（第 1 轮机器人只是随机开局词）；擦肩/相遇/同义确认会清零
    if round_no >= 2 and not timed_out:
        if meet or near_miss is not None:
            game["stale_rounds"] = 0
        else:
            game["stale_rounds"] = game.get("stale_rounds", 0) + 1
    elif round_no >= 2 and timed_out:
        game["stale_rounds"] = game.get("stale_rounds", 0) + 1

    if meet:
        game["status"] = "meet"
        game["phase"] = "done"
    elif round_no >= MAX_ROUNDS:
        game["status"] = "closed"
        game["phase"] = "done"
    else:
        game["phase"] = "awaiting"
        game["round"] = round_no + 1

    write_log(
        "submit", session_id=session_id, model=game["model"], difficulty=game["difficulty"],
        round=round_no, player=word, ai=ai_word, timeout=timed_out, oov=oov, mapped_to=mapped,
        exact=exact, soul_meet=soul, meet=meet, kind=entry["kind"],
        near_miss=near_miss, near_misses=game["near_misses"],
        synonym_suggest=bool(synonym.get("suggest")), synonym_curated=bool(synonym.get("curated")),
        similarity=synonym.get("similarity"),
        candidates=[c["word"] for c in candidates],
        general_mode=general_mode, stale_rounds=game.get("stale_rounds", 0),
        status=game["status"],
    )

    return jsonify({
        "round": round_no,
        "player": word,
        "ai": ai_word,
        "meet": meet,
        "exact": exact,
        "soul_meet": soul,
        "status": game["status"],
        "synonym": synonym,
        "candidates": candidates,
        "score_label": score_label,
        "explain": explain,
        "pca_points": pca_points,
        "combination": combination,
        "oov": oov,
        "mapped_to": mapped,
        "timeout": timed_out,
        "near_miss": near_miss,
        "near_misses": game["near_misses"],
        "general_mode": general_mode,
        "stale_rounds": game.get("stale_rounds", 0),
        "hints_left": game["hints_left"],
        "next_round": game["round"],
        "path": public_path(game),
        "elapsed": int(datetime.now().timestamp() - game["started_at"]),
    })


@app.post("/api/synonym")
def api_synonym():
    data = request.get_json(silent=True) or {}
    game = games.get(data.get("session_id", ""))
    if not game:
        return jsonify({"error": "对局不存在"}), 404
    if not game["path"]:
        return jsonify({"error": "还没有可确认的一轮"}), 400

    accept = bool(data.get("accept"))
    last = game["path"][-1]
    write_log("synonym_decision", session_id=game["id"], model=game["model"],
              round=len(game["path"]), accept=accept, player=last["player"], ai=last["ai"])

    if accept:
        game["path"][-1]["meet"] = True
        game["path"][-1]["kind"] = "synonym"
        game["path"][-1]["synonym"] = True
        game["status"] = "meet"
        game["phase"] = "done"
        game["stale_rounds"] = 0
        return jsonify({"status": "meet", "word": game["path"][-1]["ai"],
                        "elapsed": int(datetime.now().timestamp() - game["started_at"])})

    return jsonify({"status": game["status"], "next_round": game["round"]})


@app.post("/api/hint")
def api_hint():
    """灵感提示：提前看机器人本轮的候选方向，每局限用 MAX_HINTS 次。"""
    data = request.get_json(silent=True) or {}
    game = games.get(data.get("session_id", ""))
    if not game:
        return jsonify({"error": "对局不存在或已过期，请重新开始"}), 404
    if game["status"] != "playing" or game["phase"] != "awaiting":
        return jsonify({"error": "本局已结束，请重新开始"}), 409
    if game["round"] == 1:
        return jsonify({"error": "开局轮还没有可预测的词对"}), 400
    if game["hints_left"] <= 0:
        return jsonify({"error": "灵感提示已经用完了"}), 400

    game["hints_left"] -= 1
    pred_a = game["prev_player"]
    if game.get("prev_timeout"):
        pred_a = game.get("anchor_player") or game["prev_player"]
    pred_b = game["prev_ai"]
    general_mode = game.get("stale_rounds", 0) >= 2
    ranked = engine.rank(
        pred_a, pred_b,
        model=game["model"],
        alpha=game["alpha"],
        smoothing=game["smoothing"],
        topn=8,
        exclude=game["used"],
        mix_weight=game.get("mix_weight", 0.5),
        general_only=general_mode,
    )
    top = ranked[0]
    write_log("hint", session_id=game["id"], model=game["model"], round=game["round"],
              prev_player=pred_a, prev_ai=pred_b, general_mode=general_mode,
              candidates=[c["word"] for c in ranked], hints_left=game["hints_left"])
    hint_explain = (f"灵感提示：这是机器人本轮对（{pred_a}，{pred_b}）"
                    f"打分最高的 8 个词，它会从中挑一个。")
    if general_mode:
        hint_explain += " 已连续 2 轮以上没对上，本轮只从常用词里给候选。"
    return jsonify({
        "candidates": ranked,
        "score_label": top["label"],
        "hints_left": game["hints_left"],
        "general_mode": general_mode,
        "explain": hint_explain,
    })


@app.get("/api/metrics")
def api_metrics():
    return jsonify(metrics)


@app.get("/api/pca")
def api_pca():
    return jsonify({
        "points": lexicon_meta["pca_points"],
        "variance": lexicon_meta["pca_variance"],
        "clusters": lexicon_meta["clusters"],
    })


@app.get("/api/lexicon")
def api_lexicon():
    return jsonify({"words": engine.words, "start_pool": engine.start_pool})


@app.get("/api/health")
def api_health():
    return jsonify({"ok": True, "vocab_size": engine.vocab_size,
                    "sessions": len(games)})


if __name__ == "__main__":
    # 本地默认 127.0.0.1:5000；云平台会注入 PORT，需要监听 0.0.0.0
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    app.run(host=host, port=port, debug=False)
