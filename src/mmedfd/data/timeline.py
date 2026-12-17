# -*- coding: utf-8 -*-
"""时间轴合成器：会话 → 全双工环境时间轴（含注入事件候选）。

设计要点：
- t=0 用户首问起（wav 实测时长），agent 段顺序排列，轮间 gap ~ lognormal；
- gap 基线采样一次/会话，三档 scale（×0.5/×1/×2）做**成对缩放**——
  同一会话在三档下共享同一组底层随机事件，仅 gap 时长不同，
  gap 敏感性实验因此是配对比较，尺度间差异只来自 gap 本身；
- 段时长 = 字符数 / chars_per_second（duration_source="est_chars"）；
  TTS 重合成后切换 duration_source="tts_measured" 回填实测，无需改结构；
- 词级占位时间戳按字符均布（aligner 接口，WhisperX 对齐就绪后直接替换）；
- 注入事件候选：backchannel（每会话随机 1–2 处，落在 agent 段内）+
  red-flag（每会话 0–1 处），均标 overlap_source="injected"
  （本数据无真实重叠，EXPERIMENT_PLAN §1.5 路径 B 锁定）。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

# EXPERIMENT_PLAN §1.3 规则 3 的 backchannel 集合
BACKCHANNELS = ["嗯", "好", "对", "是", "哦", "行", "可以", "明白"]

VALID_DURATION_SOURCES = {"est_chars", "tts_measured"}


# ---------------------------------------------------------------- 工具
def session_seed(chat_id: str, seed: int) -> int:
    """由 (seed, chat_id) 派生稳定 uint32 种子（不受 PYTHONHASHSEED 影响）。"""
    h = hashlib.md5(f"{seed}:{chat_id}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def sample_gaps(rng: np.random.RandomState, n: int,
                median_ms: float = 500.0, sigma: float = 0.5) -> np.ndarray:
    """从 lognormal 采样 n 个 gap（秒）。中位数 = median_ms，sigma 参数化。

    lognormal 的 median = exp(mu)，故 mu = ln(median)。sigma=0.5 时
    p10–p90 ≈ 0.53×–1.90× 中位数，覆盖 Stivers ~200ms 到长停顿区间。
    """
    if n <= 0:
        return np.zeros(0)
    mu = np.log(median_ms / 1000.0)
    return rng.lognormal(mean=mu, sigma=sigma, size=n)


# ---------------------------------------------------------------- aligner
AlignerFn = Callable[[str, float, float], list[dict[str, Any]]]


def uniform_char_aligner(text: str, start: float, end: float) -> list[dict[str, Any]]:
    """占位对齐器：把段时长按字符均布，产出词级（字级）时间戳。

    WhisperX 强制对齐就绪后，用同一 (text, start, end) -> words 签名替换即可。
    """
    n = len(text)
    if n == 0 or end <= start:
        return []
    step = (end - start) / n
    return [
        {"w": ch, "start": round(start + i * step, 4),
         "end": round(start + (i + 1) * step, 4), "conf": None}
        for i, ch in enumerate(text)
    ]


# ---------------------------------------------------------------- 注入候选
def _pick_insertion(rng: np.random.RandomState, seg_starts: np.ndarray,
                    seg_ends: np.ndarray, taken: list[tuple[float, float]],
                    min_sep: float = 1.0, max_tries: int = 10) -> tuple[int, float] | None:
    """在随机一个 agent 段的 [30%, 70%] 区间内取插入点，与已有点保持 min_sep。"""
    order = rng.permutation(len(seg_starts))
    for _ in range(max_tries):
        si = int(order[rng.randint(len(order))])
        lo = seg_starts[si] + 0.3 * (seg_ends[si] - seg_starts[si])
        hi = seg_starts[si] + 0.7 * (seg_ends[si] - seg_starts[si])
        if hi <= lo:
            continue
        t = float(rng.uniform(lo, hi))
        if all(abs(t - tt) >= min_sep for tt, _ in taken):
            return si, t
    return None


def propose_injections(
    rng: np.random.RandomState,
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    redflag_lexicon: list[str],
    chars_per_second: float = 4.5,
    n_backchannel: tuple[int, int] = (1, 2),
    redflag_prob: float = 0.5,
) -> list[dict[str, Any]]:
    """生成注入事件候选（backchannel 1–2 处/会话，red-flag 0–1 处/会话）。

    backchannel：时长 ~U(0.3, 0.8)s（§1.3 规则 3 的 ≤0.8s 上限内），
    文本从 BACKCHANNELS 抽取；red-flag：词从种子词表抽取，时长按语速估计，
    锚点取词尾（§1.3 规则 4 的 t_rf）。全部 overlap_source="injected"。
    """
    events: list[dict[str, Any]] = []
    if len(seg_starts) == 0:
        return events
    taken: list[tuple[float, float]] = []

    n_bc = int(rng.randint(n_backchannel[0], n_backchannel[1] + 1))
    for k in range(n_bc):
        pick = _pick_insertion(rng, seg_starts, seg_ends, taken)
        if pick is None:
            break
        si, t = pick
        dur = float(rng.uniform(0.3, 0.8))
        text = BACKCHANNELS[int(rng.randint(len(BACKCHANNELS)))]
        events.append({
            "role": "user", "kind": "backchannel",
            "start": round(t, 4), "end": round(t + dur, 4),
            "text": text, "n_words": 1,
            "overlap_source": "injected", "target_seg_idx": si,
        })
        taken.append((t, t + dur))

    if rng.rand() < redflag_prob:
        pick = _pick_insertion(rng, seg_starts, seg_ends, taken)
        if pick is not None:
            si, t = pick
            word = redflag_lexicon[int(rng.randint(len(redflag_lexicon)))]
            dur = len(word) / chars_per_second
            events.append({
                "role": "user", "kind": "red_flag",
                "start": round(t, 4), "end": round(t + dur, 4),
                "word_end": round(t + dur, 4),
                "text": word, "n_words": 1,
                "overlap_source": "injected", "target_seg_idx": si,
            })
    return events


# ---------------------------------------------------------------- 主合成
def synthesize_timeline(
    session: dict[str, Any],
    gap_scale: float = 1.0,
    seed: int = 42,
    gap_median_ms: float = 500.0,
    gap_sigma: float = 0.5,
    chars_per_second: float = 4.5,
    duration_source: str = "est_chars",
    aligner: AlignerFn | None = uniform_char_aligner,
    order_source: str = "csv_row",
    redflag_lexicon: list[str] | None = None,
    tts_durations: dict[str, list[float]] | None = None,
    inject: bool = True,
    redflag_prob: float = 0.5,
) -> dict[str, Any]:
    """把一条 sessions.jsonl 会话合成为时间轴。

    duration_source:
        "est_chars"    — 段时长 = 字符数 / chars_per_second（当前默认）；
        "tts_measured" — 段时长取 tts_durations[chat_id]（TTS 回填后启用）。
    aligner: (text, start, end) -> [{w, start, end, conf}]；None 则不产词级占位。
    """
    if duration_source not in VALID_DURATION_SOURCES:
        raise ValueError(f"unknown duration_source={duration_source!r}, "
                         f"valid: {sorted(VALID_DURATION_SOURCES)}")

    cid = session["chat_id"]
    rng = np.random.RandomState(session_seed(cid, seed))
    segs = session["segments"]
    n_seg = len(segs)

    # ---- 段时长 ----
    if duration_source == "tts_measured":
        if tts_durations is None or cid not in tts_durations:
            raise KeyError(f"tts_measured 需要 tts_durations[{cid!r}]")
        seg_durs = list(tts_durations[cid])
    else:
        seg_durs = [len(s["text"]) / chars_per_second for s in segs]

    # ---- gap 基线采样（一次/会话）→ 按档缩放（成对设计）----
    base_gaps = sample_gaps(rng, n_seg, median_ms=gap_median_ms, sigma=gap_sigma)
    gaps = base_gaps * gap_scale

    # ---- 事件流：query @ t=0 → (gap → agent seg) × N ----
    events: list[dict[str, Any]] = []
    q_dur = float(session["query"]["duration"])
    q_words = aligner(session["query"]["text"], 0.0, q_dur) if aligner else []
    events.append({
        "role": "user", "kind": "query", "start": 0.0, "end": round(q_dur, 4),
        "text": session["query"]["text"], "words": q_words,
    })

    t = q_dur
    gap_records = []
    seg_starts, seg_ends = [], []
    prev_kind, prev_idx = "query", None
    for i, seg in enumerate(segs):
        g = float(gaps[i])
        gap_records.append({
            "after": prev_kind if prev_idx is None else f"seg_{prev_idx}",
            "before_seg_idx": i,
            "gap_base": round(float(base_gaps[i]), 4),
            "gap": round(g, 4),
        })
        start = t + g
        end = start + seg_durs[i]
        words = aligner(seg["text"], start, end) if aligner else []
        events.append({
            "role": "agent", "kind": "segment", "seg_idx": i,
            "start": round(start, 4), "end": round(end, 4),
            "text": seg["text"], "duration": round(seg_durs[i], 4),
            "words": words,
        })
        seg_starts.append(start)
        seg_ends.append(end)
        t = end
        prev_kind, prev_idx = "segment", i

    # ---- 注入事件候选（同一 rng 流续采 → 三档尺度下注入位置一致）----
    injections: list[dict[str, Any]] = []
    if inject:
        injections = propose_injections(
            rng, np.array(seg_starts), np.array(seg_ends),
            redflag_lexicon or [], chars_per_second=chars_per_second,
            redflag_prob=redflag_prob,
        )

    n_bc = sum(1 for e in injections if e["kind"] == "backchannel")
    n_rf = sum(1 for e in injections if e["kind"] == "red_flag")
    return {
        "chat_id": cid,
        "gap_scale": gap_scale,
        "seed": seed,
        "order_source": order_source,
        "duration_source": duration_source,
        "gap_params": {"median_ms": gap_median_ms, "sigma": gap_sigma,
                       "scale": gap_scale},
        "events": events,
        "injections": injections,
        "gaps": gap_records,
        "n_segments": n_seg,
        "n_backchannel": n_bc,
        "n_redflag": n_rf,
        "n_decision_points": 2 * n_seg + n_bc + n_rf,
        "total_duration": round(seg_ends[-1] if seg_ends else q_dur, 4),
    }


# ---------------------------------------------------------------- IO
def load_sessions_jsonl(path: str | Path,
                        include_orphans: bool = False) -> list[dict[str, Any]]:
    """读 sessions.jsonl；默认过滤 response-only 孤儿会话。"""
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if not include_orphans and d.get("flags", {}).get("response_only_orphan"):
                continue
            out.append(d)
    return out


def load_redflag_lexicon(path: str | Path) -> list[str]:
    """读 red-flag 词表（忽略 # 注释行与空行）。"""
    words = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w and not w.startswith("#"):
                words.append(w)
    return words


def pick_sample(sessions: Iterable[dict[str, Any]], split_ids: list[str],
                n: int, seed: int = 42) -> list[dict[str, Any]]:
    """从指定 split 中确定性抽 n 个会话（按 chat_id 排序后洗牌）。"""
    id_set = set(split_ids)
    pool = sorted((s for s in sessions if s["chat_id"] in id_set),
                  key=lambda s: s["chat_id"])
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(pool))[:n]
    return [pool[i] for i in sorted(idx)]


def write_timeline_jsonl(records: Iterable[dict[str, Any]], out_path: str | Path) -> int:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n
