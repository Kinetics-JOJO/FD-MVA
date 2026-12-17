# -*- coding: utf-8 -*-
"""18_guard_eval.py — HC-WER Guard（M3 词法快通道）前后对照评测。

v2（拼音/音似通道版）：guard.py 升级为 score = α·pinyin_sim + β·edit_sim
+ γ·freq_w − δ·asr_conf，并新增「同音快速通道」（候选与窗口逐字同音且
dist≤2 → 以 fast_thresh 低阈值放行；约束③ mark_only_conf 仍优先）。
本脚本做 (α,β,γ)×fast_thresh×conf_thresh 小网格扫描，按预登记规则选
工作点：n_replace≥10 且误替换率（harmful，概念级）<30% 中 ΔHC-WER 最小；
判定标准（预登记）：工作点 ΔHC-WER bootstrap CI95 不含 0 且为负，且
误替换率 <30% → 词法（+拼音）单通道可进论文；否则坐实双通道结论。

对齐 EXPERIMENT_PLAN §5.3：① 原始 ASR 输出算 HC-WER/CER；② Guard 开启
（低置信概念 → trie 候选纠错或标记）重算；③ Guard-off vs Guard-on 两行 +
session 级 bootstrap CI（同一批重抽样上做配对差值 Δ）；④ 抽 20 个纠错案例
落盘做论文图素材。

数据：
  ref = ASR_train/ASR/query.csv 的 text（1265 条 TTS 发布音频文本）
  hyp = data/processed/align/query/<file_id>.json 的 text + words
        （faster-whisper large-v3 词级时间戳与 prob）

输出（v2，不覆盖 v1 快照 guard_eval_v1.json / guard_cases_top20_v1.json）：
  data/processed/guard_eval.json          v2 前后对照 + 网格/阈值扫描 + CI
                                          + 通道贡献分解 + 预登记判定 verdict
  data/processed/guard_audit_v2.jsonl     audit log（REPLACE/MARK 全字段）
  data/processed/guard_cases_top20_v2.json top 纠错案例（含归因与通道标签）
  reports/guard_cases_top20_v2.md         人工判读用清单（论文图素材）
  reports/figs/fig_guard_threshold.png    阈值-收益曲线（英文, 300dpi）

用法：
  .venv\\Scripts\\python.exe scripts\\18_guard_eval.py            # 全量
  .venv\\Scripts\\python.exe scripts\\18_guard_eval.py --smoke    # 50 条冒烟
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mmedfd.env.config import (figs_dir, load_config, processed_dir,
                               update_pipeline_summary)
from mmedfd.guard import (ConceptLexicon, GuardAction, GuardConfig,
                          LexicalGuard, Proposal)
from mmedfd.metrics.hcwer import (build_automaton, extract_concepts,
                                  hcwer_pair, load_concepts, norm_text)

BOOT_N = 1000
BOOT_SEED = 42
# 阈值扫描网格（0.6 为论文 §5 默认值；v2 得分 = α·py + β·sim + γ·freq_w − δ·conf）
SWEEP = [0.6, 0.3, 0.0, -0.1, -0.2, -0.3, -0.45, -0.6]
# v2 权重小网格（α,β,γ；δ 固定 1.0）× 快速通道阈值小网格
WEIGHT_GRID = [(0.5, 0.3, 0.2), (0.6, 0.2, 0.2), (0.4, 0.4, 0.2)]
FAST_GRID = [0.3, 0.1, -0.1]
# 预登记判定口径（v2）：误替换率（概念级 harmful）<30% 且 ΔHC-WER CI95 不含 0
MAX_FALSE_RATE = 0.30
MIN_REPLACE = 10


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def load_pairs(cfg, align_dir: Path, index_path: Path) -> pd.DataFrame:
    """chat_id, file_id, ref_text, hyp_text, words（词级 w/start/end/prob）。"""
    from mmedfd.env.config import asr_dir
    query_csv = asr_dir(cfg) / "query.csv"
    df = pd.read_csv(query_csv)
    idx = json.loads(index_path.read_text(encoding="utf-8"))["chat_to_file"]
    rows, n_missing = [], 0
    for _, r in df.iterrows():
        fid = idx.get(r["chat_id"]) or Path(r["audio"]).stem
        jp = align_dir / f"{fid}.json"
        if not jp.exists():
            n_missing += 1
            continue
        j = json.loads(jp.read_text(encoding="utf-8"))
        rows.append({"chat_id": r["chat_id"], "file_id": fid,
                     "ref_text": r["text"], "hyp_text": j["text"],
                     "words": j["words"]})
    print(f"[data] query.csv rows={len(df)}, aligned={len(rows)}, "
          f"missing={n_missing}", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 单样本指标（before/after 共用）
# ---------------------------------------------------------------------------
def score_text(ref_text: str, hyp_text_norm: str, automaton) -> dict:
    """hyp 已是归一化文本（norm_text 幂等，hcwer_pair 内部再归一化无副作用）。"""
    from rapidfuzz.distance import Levenshtein
    nref = norm_text(ref_text)
    res = hcwer_pair(ref_text, hyp_text_norm, automaton)
    err_strict = res.S + res.near + res.D + res.I
    return {
        "n_ref_chars": len(nref),
        "cer_dist": Levenshtein.distance(nref, hyp_text_norm),
        "n_ref_concepts": res.n_ref_concepts,
        "err": err_strict,          # 严格口径概念错误数 S+near+D+I
        "H": res.H,
        "S": res.S, "D": res.D, "I": res.I, "near": res.near,
    }


def micro_from(recs: list[dict]) -> dict:
    tot_chars = sum(r["n_ref_chars"] for r in recs)
    valid = [r for r in recs if r["n_ref_concepts"] > 0]
    N = sum(r["n_ref_concepts"] for r in valid)
    return {
        "cer": sum(r["cer_dist"] for r in recs) / tot_chars if tot_chars else None,
        "hcwer": sum(r["err"] for r in valid) / N if N else None,
        "recall": sum(r["H"] for r in valid) / N if N else None,
        "n_valid": len(valid),
        "total_ref_concepts": N,
        "err_counts": {
            "S_strict": sum(r["S"] + r["near"] for r in valid),
            "D": sum(r["D"] for r in valid),
            "I": sum(r["I"] for r in valid),
            "H": sum(r["H"] for r in valid),
        },
    }


# ---------------------------------------------------------------------------
# 配对 cluster bootstrap：同一批 draw 上算 before/after/Δ
# ---------------------------------------------------------------------------
def bootstrap_paired(recs_b: list[dict], recs_a: list[dict],
                     chat_ids: list[str], n_boot: int = BOOT_N,
                     seed: int = BOOT_SEED) -> dict:
    clusters: dict[str, list[int]] = {}
    for i, c in enumerate(chat_ids):
        clusters.setdefault(c, []).append(i)
    keys = np.array(sorted(clusters))
    rng = np.random.RandomState(seed)
    keys_of = ("cer", "hcwer", "recall")
    samp = {f"{m}_{w}": [] for m in keys_of for w in ("before", "after", "delta")}
    for _ in range(n_boot):
        draw = rng.choice(keys, size=len(keys), replace=True)
        idx = [i for k in draw for i in clusters[k]]
        sb = [recs_b[i] for i in idx]
        sa = [recs_a[i] for i in idx]
        mb, ma = micro_from(sb), micro_from(sa)
        for m in keys_of:
            if mb[m] is not None and ma[m] is not None:
                samp[f"{m}_before"].append(mb[m])
                samp[f"{m}_after"].append(ma[m])
                samp[f"{m}_delta"].append(ma[m] - mb[m])
    ci = {}
    for k, v in samp.items():
        a = np.asarray(v)
        ci[k] = {"ci95_lo": round(float(np.percentile(a, 2.5)), 6),
                 "ci95_hi": round(float(np.percentile(a, 97.5)), 6),
                 "mean": round(float(a.mean()), 6),
                 "n_boot": len(v)}
    return ci


# ---------------------------------------------------------------------------
# 替换归因：每个替换独立作用于原文，看 char 级与概念级误差变化
# ---------------------------------------------------------------------------
def attribute_replacement(ref_text: str, T: str, p: Proposal, base: dict,
                          automaton) -> dict:
    solo = T[:p.c0] + p.best.concept + T[p.c1:]
    after = score_text(ref_text, solo, automaton)
    d_char = after["cer_dist"] - base["cer_dist"]
    d_conc = after["err"] - base["err"]
    if d_conc < 0:
        label = "helpful"            # 概念错误减少
    elif d_conc > 0:
        label = "harmful"            # 概念错误增加 → 误替换（主口径）
    else:
        label = "neutral_char_gain" if d_char < 0 else (
            "neutral_char_loss" if d_char > 0 else "neutral")
    return {"delta_char": d_char, "delta_concept_err": d_conc,
            "auto_label": label}


# v2：score_text / 归因按内容缓存（网格扫描中同一改写文本反复出现）
_SCORE_CACHE: dict[tuple[int, str], dict] = {}
_ATTR_CACHE: dict[tuple[int, int, int, str], dict] = {}


def score_text_cached(si: int, ref_text: str, hyp_norm: str, automaton) -> dict:
    key = (si, hyp_norm)
    hit = _SCORE_CACHE.get(key)
    if hit is None:
        hit = score_text(ref_text, hyp_norm, automaton)
        _SCORE_CACHE[key] = hit
    return hit


def attr_cached(si: int, s: dict, p: Proposal, automaton) -> dict:
    """归因与 (si, 窗口, 替换概念) 绑定；权重/阈值变化不影响单替换归因。"""
    key = (si, p.c0, p.c1, p.best.concept)
    hit = _ATTR_CACHE.get(key)
    if hit is None:
        hit = attribute_replacement(s["ref_text"], s["T"], p, s["before"],
                                    automaton)
        _ATTR_CACHE[key] = hit
    return hit


# ---------------------------------------------------------------------------
# v2 网格扫描：(α,β,γ) × fast_thresh × conf_thresh
# ---------------------------------------------------------------------------
def run_threshold_sweep(samples, guard, automaton, micro_before,
                        weights, fast_th, delta: float = 1.0):
    """单组 (weights, fast_thresh) 下跑 8 档 conf_thresh，返回详细行。"""
    rows = []
    sweep_data: dict[float, tuple[list[dict], list[tuple[int, Proposal]]]] = {}
    w4 = (weights[0], weights[1], weights[2], delta)
    for th in SWEEP:
        recs_after = []
        fired: list[tuple[int, Proposal]] = []
        for si, s in enumerate(samples):
            out, accepted = guard.apply(s["T"], s["proposals"], conf_thresh=th,
                                        fast_thresh=fast_th, weights=w4)
            if accepted:
                recs_after.append(score_text_cached(si, s["ref_text"], out,
                                                    automaton))
                fired.extend((si, p) for p in accepted)
            else:
                recs_after.append(s["before"])
        ma = micro_from(recs_after)
        labels = [attr_cached(si, samples[si], p, automaton) for si, p in fired]
        n = len(labels)
        n_harm = sum(1 for a in labels if a["delta_concept_err"] > 0)
        row = {"conf_thresh": th, "n_replace": n,
               "n_fast": sum(1 for _, p in fired if p.channel == "fast"),
               "n_normal": sum(1 for _, p in fired if p.channel == "normal"),
               "micro_after": ma,
               "delta": {m: (ma[m] - micro_before[m]) if ma[m] is not None else None
                         for m in ("cer", "hcwer", "recall")},
               "false_replace": {
                   "harmful_concept": n_harm,
                   "helpful_concept": sum(1 for a in labels
                                          if a["delta_concept_err"] < 0),
                   "neutral": sum(1 for a in labels if a["delta_concept_err"] == 0),
                   "char_regress": sum(1 for a in labels if a["delta_char"] > 0),
                   "harmful_rate": (n_harm / n if n else None),
               }}
        rows.append(row)
        sweep_data[th] = (recs_after, fired)
    return rows, sweep_data


# ---------------------------------------------------------------------------
# v2 通道贡献分解：快速通道 vs 正常通道各自替换数与归因
# ---------------------------------------------------------------------------
def channel_breakdown(fired: list[tuple[int, Proposal]], samples,
                      automaton) -> dict:
    out: dict[str, dict] = {}
    for ch in ("fast", "normal"):
        sub = [(si, p) for si, p in fired if p.channel == ch]
        labels = [attr_cached(si, samples[si], p, automaton) for si, p in sub]
        out[ch] = {
            "n_replace": len(sub),
            "helpful_concept": sum(1 for a in labels if a["delta_concept_err"] < 0),
            "harmful_concept": sum(1 for a in labels if a["delta_concept_err"] > 0),
            "neutral": sum(1 for a in labels if a["delta_concept_err"] == 0),
            "sum_delta_concept_err": sum(a["delta_concept_err"] for a in labels),
            "sum_delta_char": sum(a["delta_char"] for a in labels),
        }
    out["note"] = ("fast=同音快速通道（py_sim=1.0 且 dist≤2，低阈值放行）；"
                   "normal=低置信正常通道。helpful=概念错误↓，harmful=概念错误↑"
                   "（误替换）。sum_delta_concept_err 为各替换独立归因之和（近似，"
                   "忽略替换间交互）。")
    return out


# ---------------------------------------------------------------------------
# v2 阈值-收益曲线图（英文，300dpi）
# ---------------------------------------------------------------------------
def make_threshold_fig(sweep_rows, th_star, fast_star, weights, verdict,
                       v1_json: Path | None, fig_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v2_th = [r["conf_thresh"] for r in sweep_rows]
    v2_dh = [r["delta"]["hcwer"] for r in sweep_rows]
    v2_hr = [(r["false_replace"]["harmful_rate"] or 0) for r in sweep_rows]
    v2_n = [r["n_replace"] for r in sweep_rows]

    fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
    ax1.axhline(0, color="black", lw=0.8, ls=":")
    l1, = ax1.plot(v2_th, v2_dh, "o-", color="#1f77b4", lw=2,
                   label="ΔHC-WER  v2 (+pinyin)")
    ax1.set_xlabel("decision threshold (normal channel, conf_thresh)")
    ax1.set_ylabel("ΔHC-WER (Guard on − off)")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    if v1_json is not None and v1_json.exists():
        try:
            v1 = json.loads(v1_json.read_text(encoding="utf-8"))
            v1_th = [r["conf_thresh"] for r in v1["threshold_sweep"]]
            v1_dh = [r["delta"]["hcwer"] for r in v1["threshold_sweep"]]
            l0, = ax1.plot(v1_th, v1_dh, "s--", color="#999999", lw=1.5,
                           label="ΔHC-WER  v1 (lexical only)")
        except Exception:
            l0 = None
    else:
        l0 = None

    ax2 = ax1.twinx()
    l2, = ax2.plot(v2_th, v2_hr, "^-.", color="#d62728", lw=1.5,
                   label="false-replacement rate (v2)")
    ax2.axhline(MAX_FALSE_RATE, color="#d62728", lw=0.8, ls=":",
                alpha=0.6)
    ax2.text(min(v2_th), MAX_FALSE_RATE + 0.02,
             f"pre-registered cap {MAX_FALSE_RATE:.0%}", color="#d62728",
             fontsize=8)
    ax2.set_ylabel("false-replacement rate (harmful, concept-level)")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0, max(0.7, max(v2_hr) * 1.1))

    ax1.axvline(th_star, color="#2ca02c", lw=1.2, ls="--")
    star_row = next(r for r in sweep_rows if r["conf_thresh"] == th_star)
    ax1.plot([th_star], [star_row["delta"]["hcwer"]], "*", color="#2ca02c",
             ms=16, zorder=5)
    ax1.annotate(
        f"work point: th={th_star:+.2f}, fast_th={fast_star:+.2f}\n"
        f"n={star_row['n_replace']} "
        f"(fast {star_row['n_fast']}/normal {star_row['n_normal']}), "
        f"harmful={(star_row['false_replace']['harmful_rate'] or 0):.1%}",
        xy=(th_star, star_row["delta"]["hcwer"]),
        xytext=(0.35, 0.28), textcoords="axes fraction", fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#2ca02c"),
        color="#2ca02c")

    w = weights
    ax1.set_title(
        "HC-WER Guard threshold sweep: lexical-only (v1) vs +pinyin channel (v2)\n"
        f"v2 weights α={w[0]}, β={w[1]}, γ={w[2]}, δ=1.0; "
        f"fast_thresh={fast_star:+.2f}; verdict: {verdict['conclusion']}",
        fontsize=10)
    lines = [l1, l2] + ([l0] if l0 is not None else [])
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower left",
               fontsize=8)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 收益空间分析：S/D 错误中有多少存在 dist≤2 的 hyp 窗口（词法通道理论上限）
# ---------------------------------------------------------------------------
def headroom_analysis(df: pd.DataFrame, lex: ConceptLexicon, automaton,
                      dist_max: int = 2) -> dict:
    import difflib
    from collections import Counter, defaultdict
    stats: Counter = Counter()
    examples: dict[str, list] = defaultdict(list)
    fixable_records: list[dict] = []
    for _, r in df.iterrows():
        ref, hyp, words = r["ref_text"], r["hyp_text"], r["words"]
        rc = extract_concepts(ref, automaton)
        if not rc:
            continue
        hc = extract_concepts(hyp, automaton)
        from mmedfd.metrics.hcwer import _align_counts
        al = _align_counts(rc, hc, loose_ratio=None)
        rn, hn = norm_text(ref), norm_text(hyp)
        opcodes = difflib.SequenceMatcher(a=rn, b=hn, autojunk=False).get_opcodes()
        # ref 概念在 rn 中的 char 区间（顺序扫描）
        ref_spans, cur = [], 0
        for c in rc:
            k = rn.find(c, cur)
            if k < 0:
                k = cur
            ref_spans.append((k, k + len(c)))
            cur = k + len(c)
        ri = 0
        for a, b in al["pairs"]:
            span = None
            if a is not None:
                span = ref_spans[ri]
                ri += 1
            if a is None:
                stats["I"] += 1
                continue
            if b is not None and a == b:
                continue
            err = "S" if b is not None else "D"
            stats[err] += 1
            c0, c1 = span
            hlo = hhi = None
            for tag, i1, i2, j1, j2 in opcodes:
                if i2 <= c0 or i1 >= c1:
                    continue
                if hlo is None:
                    hlo = j1
                hhi = j2
            if hlo is None:
                hlo = hhi = 0
            # 对齐区域 ±2 内枚举窗口，查缺失概念是否可被候选召回
            found = None
            for s in range(max(0, hlo - 2), min(len(hn), hlo + 1)):
                for e in range(s + 2, min(len(hn), max(hhi, s + 2) + lex.max_len) + 1):
                    t = hn[s:e]
                    if len(t) > len(a) + dist_max:
                        break
                    for cand in lex.candidates(t, dist_max):
                        if cand.concept == a:
                            found = (t, cand.dist)
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                shared = len(set(found[0]) & set(a))
                kind = "form" if shared > 0 else "homophone"
                stats[f"{err}_fixable_{kind}"] += 1
                stats[f"{err}_fixable"] += 1
                fixable_records.append({"chat_id": r["chat_id"], "err": err,
                                        "concept": a, "window": found[0],
                                        "dist": found[1], "shared": shared,
                                        "hyp_asr_concept": b})
                if len(examples[f"{err}_{kind}"]) < 10:
                    examples[f"{err}_{kind}"].append(
                        {"ref_concept": a, "hyp_window": found[0],
                         "dist": found[1], "shared_chars": shared,
                         "chat_id": r["chat_id"]})
            else:
                stats[f"{err}_unreachable"] += 1
                if b is not None and len(examples["S_unreachable"]) < 10:
                    examples["S_unreachable"].append(
                        {"ref_concept": a, "hyp_concept": b,
                         "chat_id": r["chat_id"]})
    out = {"counts": dict(stats), "examples": dict(examples),
           "fixable_records": fixable_records}
    d, s = stats["D"], stats["S"]
    out["summary"] = {
        "D_total": d, "D_fixable": stats["D_fixable"],
        "D_fixable_form": stats["D_fixable_form"],
        "D_fixable_homophone": stats["D_fixable_homophone"],
        "S_total": s, "S_fixable": stats["S_fixable"],
        "S_fixable_form": stats["S_fixable_form"],
        "S_fixable_homophone": stats["S_fixable_homophone"],
        "note": "fixable = hyp 对齐区域 ±2 字内存在 dist<=2 窗口可召回缺失概念；"
                "form=有共同字（近形，词法通道可达），homophone=零共同字"
                "（同音替换，需拼音/语义通道）",
    }
    return out


# ---------------------------------------------------------------------------
# 瓶颈定位：oracle 可修复错误在 Guard 流水线的哪一级丢失
# ---------------------------------------------------------------------------
def coverage_analysis(fixable_records: list[dict], samples: list[dict],
                      lex: ConceptLexicon) -> dict:
    by_chat = {s["chat_id"]: s for s in samples}
    n_rank1 = n_not_top = n_window_is_concept = n_not_triggered = 0
    scores_rank1: list[float] = []
    for rec in fixable_records:
        s = by_chat.get(rec["chat_id"])
        if s is None:
            continue
        props = [p for p in s["proposals"] if p.orig == rec["window"]]
        if not props:
            # 窗口未触发：多半因为它本身已是另一个合法概念（S 型错误），
            # Guard 按约束不动它（语义问题，非词法问题）
            if lex.is_concept(rec["window"]):
                n_window_is_concept += 1
            else:
                n_not_triggered += 1
            continue
        p = max(props, key=lambda x: x.score)
        if p.best.concept == rec["concept"]:
            n_rank1 += 1
            scores_rank1.append(p.score)
        else:
            n_not_top += 1
    n = len(fixable_records)
    import numpy as _np
    return {
        "n_fixable": n,
        "rank1_correct": n_rank1,
        "rank1_correct_frac": round(n_rank1 / n, 4) if n else None,
        "candidate_wrong_top": n_not_top,
        "window_is_other_concept": n_window_is_concept,
        "window_not_triggered": n_not_triggered,
        "rank1_score_quantiles": (
            {"p10": round(float(_np.percentile(scores_rank1, 10)), 4),
             "p50": round(float(_np.percentile(scores_rank1, 50)), 4),
             "p90": round(float(_np.percentile(scores_rank1, 90)), 4)}
            if scores_rank1 else None),
        "note": "对 oracle 可修复错误：rank1_correct=窗口触发且正确概念排在"
                "首位（决策阈值是唯一瓶颈）；candidate_wrong_top=正确概念在"
                "候选集但排序落选（排序瓶颈）；window_is_other_concept=hyp "
                "片段本身是另一合法概念，词法通道按约束不动（需语义通道）；"
                "window_not_triggered=窗口未触发（多因长度<3的非低置信易混"
                "区跳过规则）。",
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="MMedFD: HC-WER Guard before/after eval (v2 pinyin)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--concepts", default=None)
    ap.add_argument("--align-dir", default=None)
    ap.add_argument("--index", default=None)
    ap.add_argument("--conf-thresh", type=float, default=None,
                    help="工作阈值（默认按预登记规则自动选择；0.6 为论文默认值）")
    ap.add_argument("--fast-thresh", type=float, default=None,
                    help="快速通道阈值（默认随网格自动选择）")
    ap.add_argument("--weights", default=None,
                    help="α,β,γ,δ 逗号分隔；给出则跳过权重网格")
    ap.add_argument("--n-boot", type=int, default=BOOT_N)
    ap.add_argument("--seed", type=int, default=BOOT_SEED)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--skip-headroom", action="store_true")
    ap.add_argument("--skip-grid", action="store_true",
                    help="跳过权重网格，直接用默认/指定配置扫阈值")
    args = ap.parse_args()

    cfg = load_config(args.config)
    proc = processed_dir(cfg)
    lab = proc.parents[1]
    concepts_path = Path(args.concepts) if args.concepts else proc / "concepts.txt"
    align_dir = Path(args.align_dir) if args.align_dir else proc / "align" / "query"
    index_path = Path(args.index) if args.index else proc / "align" / "query_index.json"
    out_json = Path(args.out_json) if args.out_json else proc / "guard_eval.json"
    audit_path = proc / "guard_audit_v2.jsonl"
    cases_json = proc / "guard_cases_top20_v2.json"
    cases_md = lab / "reports" / "guard_cases_top20_v2.md"
    fig_path = lab / "reports" / "figs" / "fig_guard_threshold.png"
    v1_json = proc / "guard_eval_v1.json"

    concepts = load_concepts(concepts_path)
    automaton = build_automaton(concepts)
    lex = ConceptLexicon.from_file(concepts_path)
    guard = LexicalGuard(lex, GuardConfig())
    print(f"[guard] {len(lex.concepts)} concepts, max_len={lex.max_len}, "
          f"max_window={guard._max_win}, fast_path={guard.cfg.enable_fast_path}",
          flush=True)

    df = load_pairs(cfg, align_dir, index_path)
    if args.smoke:
        df = df.head(50)
        print("[smoke] only first 50 pairs", flush=True)

    # -- 提案生成（一次，多阈值/多权重复用）+ before 指标 --------------------
    samples = []
    import time
    t0 = time.time()
    for k, (_, r) in enumerate(df.iterrows(), 1):
        T, proposals, meta = guard.propose(r["hyp_text"], r["words"])
        base = score_text(r["ref_text"], T, automaton)
        samples.append({"chat_id": r["chat_id"], "file_id": r["file_id"],
                        "ref_text": r["ref_text"], "hyp_text": r["hyp_text"],
                        "T": T, "proposals": proposals, "meta": meta,
                        "before": base})
        if k % 250 == 0:
            print(f"  proposed {k}/{len(df)} ({time.time()-t0:.0f}s)", flush=True)
    n_inexact = sum(1 for s in samples if not s["meta"]["text_word_exact"])
    n_fast_props = sum(1 for s in samples for p in s["proposals"] if p.fast_path)
    print(f"[propose] done in {time.time()-t0:.0f}s; "
          f"text_word_mismatch={n_inexact}; fast_path_proposals={n_fast_props}",
          flush=True)

    recs_before = [s["before"] for s in samples]
    micro_before = micro_from(recs_before)

    # -- v2 网格扫描（权重 × fast_thresh × conf_thresh） ----------------------
    if args.weights:
        w_user = tuple(float(x) for x in args.weights.split(","))
        assert len(w_user) == 4, "weights 需为 α,β,γ,δ 四项"
        weight_grid = [(w_user[0], w_user[1], w_user[2])]
        d_user = w_user[3]
    else:
        weight_grid = WEIGHT_GRID
        d_user = 1.0
    fast_grid = [args.fast_thresh] if args.fast_thresh is not None else FAST_GRID

    grid = []
    if not args.skip_grid:
        print(f"[grid] weights×fast×conf = {len(weight_grid)}×{len(fast_grid)}"
              f"×{len(SWEEP)}", flush=True)
        t0 = time.time()
        for w in weight_grid:
            for fth in fast_grid:
                rows_w, _ = run_threshold_sweep(samples, guard, automaton,
                                                micro_before, w, fth,
                                                delta=d_user)
                for r in rows_w:
                    grid.append({
                        "weights": {"alpha": w[0], "beta": w[1], "gamma": w[2],
                                    "delta": d_user},
                        "fast_thresh": fth,
                        "conf_thresh": r["conf_thresh"],
                        "n_replace": r["n_replace"],
                        "n_fast": r["n_fast"], "n_normal": r["n_normal"],
                        "delta_hcwer": r["delta"]["hcwer"],
                        "delta_recall": r["delta"]["recall"],
                        "delta_cer": r["delta"]["cer"],
                        "harmful_rate": r["false_replace"]["harmful_rate"],
                        "helpful_concept": r["false_replace"]["helpful_concept"],
                        "harmful_concept": r["false_replace"]["harmful_concept"],
                    })
                b = min(grid[-len(SWEEP):], key=lambda r: r["delta_hcwer"] or 9)
                print(f"  w={w} fast={fth:+.2f} best dHC-WER="
                      f"{b['delta_hcwer']:+.5f} @th={b['conf_thresh']:+.2f} "
                      f"(n={b['n_replace']}, fast={b['n_fast']}, harmful="
                      f"{(b['harmful_rate'] or 0) * 100:.1f}%)", flush=True)
        print(f"[grid] done in {time.time()-t0:.0f}s", flush=True)

    # -- 工作点选择（预登记规则：n_replace≥10 & harmful<30% 中 ΔHC-WER 最小） ----
    if args.conf_thresh is not None:
        w_star = weight_grid[0]
        fth_star = fast_grid[0]
        th_star = args.conf_thresh
        choice_note = (f"user-specified th={th_star}, fast={fth_star}, "
                       f"weights={w_star}")
    elif grid:
        viable = [r for r in grid
                  if r["n_replace"] >= MIN_REPLACE
                  and (r["harmful_rate"] is not None
                       and r["harmful_rate"] < MAX_FALSE_RATE)]
        if viable:
            best = min(viable, key=lambda r: r["delta_hcwer"])
            wq = best["weights"]
            w_star = (wq["alpha"], wq["beta"], wq["gamma"])
            fth_star = best["fast_thresh"]
            th_star = best["conf_thresh"]
            choice_note = (f"auto(pre-registered): min ΔHC-WER among grid with "
                           f"n_replace>={MIN_REPLACE} & harmful<{MAX_FALSE_RATE}")
        else:
            w_star = (GuardConfig().w_alpha, GuardConfig().w_beta,
                      GuardConfig().w_gamma)
            fth_star = GuardConfig().fast_thresh
            th_star = GuardConfig().conf_thresh
            choice_note = ("auto: no grid point met "
                           f"(n_replace>={MIN_REPLACE}, harmful<{MAX_FALSE_RATE}); "
                           f"fall back to paper default th={th_star}")
    else:
        w_star = (GuardConfig().w_alpha, GuardConfig().w_beta,
                  GuardConfig().w_gamma)
        fth_star = GuardConfig().fast_thresh
        th_star = GuardConfig().conf_thresh
        choice_note = f"grid skipped; paper default th={th_star}"
    print(f"[workpoint] weights={w_star} fast={fth_star} th={th_star} "
          f"({choice_note})", flush=True)

    # -- 工作配置下的详细 8 档阈值扫描（v1 同口径） -----------------------------
    sweep_rows, sweep_data = run_threshold_sweep(samples, guard, automaton,
                                                 micro_before, w_star, fth_star,
                                                 delta=d_user)
    for row in sweep_rows:
        print(f"[sweep] th={row['conf_thresh']:+.2f} replace={row['n_replace']:4d} "
              f"(fast={row['n_fast']},normal={row['n_normal']}) "
              f"dHC-WER={row['delta']['hcwer']:+.5f} "
              f"dRecall={row['delta']['recall']:+.5f} "
              f"harmful={(row['false_replace']['harmful_rate'] or 0) * 100:.1f}%",
              flush=True)

    # 重放工作阈值，使提案 action/state 与 th_star 一致
    for s in samples:
        guard.apply(s["T"], s["proposals"], conf_thresh=th_star,
                    fast_thresh=fth_star,
                    weights=(w_star[0], w_star[1], w_star[2], d_user))
    recs_after, fired_star = sweep_data[th_star]
    micro_after = micro_from(recs_after)

    # -- 配对 bootstrap ------------------------------------------------------
    chat_ids = [s["chat_id"] for s in samples]
    ci = bootstrap_paired(recs_before, recs_after, chat_ids,
                          n_boot=args.n_boot, seed=args.seed)
    print("[bootstrap] done", flush=True)

    # -- audit log + 替换统计 + 通道分解 ---------------------------------------
    n_marks = 0
    with open(audit_path, "w", encoding="utf-8") as f:
        for si, s in enumerate(samples):
            for p in s["proposals"]:
                if p.action == GuardAction.MARK:
                    n_marks += 1
                    f.write(json.dumps(p.to_audit(
                        chat_id=s["chat_id"], file_id=s["file_id"]),
                        ensure_ascii=False) + "\n")
        for si, p in fired_star:
            s = samples[si]
            a = attr_cached(si, s, p, automaton)
            ctx = s["T"][max(0, p.c0 - 6):p.c1 + 6]
            f.write(json.dumps(p.to_audit(
                chat_id=s["chat_id"], file_id=s["file_id"],
                conf_thresh=th_star, fast_thresh=fth_star,
                weights=w_star, context=ctx,
                attribution=a), ensure_ascii=False) + "\n")
    print(f"[audit] {len(fired_star)} REPLACE + {n_marks} MARK -> {audit_path}",
          flush=True)

    labels_star = [attr_cached(si, samples[si], p, automaton) for si, p in fired_star]
    n_rep = len(fired_star)
    n_harm_star = sum(1 for a in labels_star if a["delta_concept_err"] > 0)
    replace_stats = {
        "n_replace": n_rep,
        "n_mark": n_marks,
        "n_samples_touched": len({si for si, _ in fired_star}),
        "n_fast": sum(1 for _, p in fired_star if p.channel == "fast"),
        "n_normal": sum(1 for _, p in fired_star if p.channel == "normal"),
        "harmful_concept": n_harm_star,
        "helpful_concept": sum(1 for a in labels_star if a["delta_concept_err"] < 0),
        "neutral": sum(1 for a in labels_star if a["delta_concept_err"] == 0),
        "char_regress": sum(1 for a in labels_star if a["delta_char"] > 0),
        "harmful_rate": (n_harm_star / n_rep if n_rep else None),
        "attribution_note": "每个替换独立作用于原文衡量 Δ；harmful=概念错误数上升"
                            "（误替换主口径）；char_regress=字符编辑距离上升",
    }
    ch_break = channel_breakdown(fired_star, samples, automaton)

    # -- 预登记判定 -------------------------------------------------------------
    d_hcwer = micro_after["hcwer"] - micro_before["hcwer"]
    ci_lo, ci_hi = ci["hcwer_delta"]["ci95_lo"], ci["hcwer_delta"]["ci95_hi"]
    sig_neg = (ci_hi < 0)
    verdict = {
        "criteria_pre_registered": ("存在工作点使 ΔHC-WER 显著为负（session bootstrap "
                                    f"CI95 不含 0）且误替换率 <{MAX_FALSE_RATE:.0%}"),
        "workpoint": {"weights": {"alpha": w_star[0], "beta": w_star[1],
                                  "gamma": w_star[2], "delta": d_user},
                      "fast_thresh": fth_star, "conf_thresh": th_star},
        "delta_hcwer": round(d_hcwer, 6),
        "delta_hcwer_ci95": [ci_lo, ci_hi],
        "harmful_rate": replace_stats["harmful_rate"],
        "n_replace": n_rep,
        "significant_negative": bool(sig_neg),
        "harmful_below_cap": bool(replace_stats["harmful_rate"] is not None
                                  and replace_stats["harmful_rate"] < MAX_FALSE_RATE),
    }
    verdict["pass"] = bool(verdict["significant_negative"]
                           and verdict["harmful_below_cap"])
    verdict["conclusion"] = ("lexical_channel_standalone_viable"
                             if verdict["pass"] else "dual_channel_required")
    verdict["interpretation"] = (
        "词法（+拼音）单通道可进论文" if verdict["pass"] else
        "词法通道必须配 LLM 慢通道语义确认（论文双通道设计的动机证据）")
    print(f"[verdict] pass={verdict['pass']} → {verdict['conclusion']} "
          f"(ΔHC-WER={d_hcwer:+.5f} CI[{ci_lo:+.5f},{ci_hi:+.5f}], "
          f"harmful={(replace_stats['harmful_rate'] or 0) * 100:.1f}%)",
          flush=True)

    # -- top-20 纠错案例（论文图素材） ------------------------------------------
    case_thresh = th_star
    case_fired = fired_star
    diagnostic = False
    if n_rep < 20:
        cand_rows = [r for r in sweep_rows if r["n_replace"] > 0]
        if cand_rows:
            best_row = max(cand_rows,
                           key=lambda r: (r["false_replace"]["helpful_concept"],
                                          -r["n_replace"]))
            case_thresh = best_row["conf_thresh"]
            _, case_fired = sweep_data[case_thresh]
            diagnostic = True
            print(f"[cases] th_star={th_star} 替换数 {n_rep}<20，改用诊断阈值 "
                  f"{case_thresh}（helpful 最多）取案例", flush=True)
    case_pool = []
    for si, p in case_fired:
        s = samples[si]
        a = attr_cached(si, s, p, automaton)
        case_pool.append({
            "chat_id": s["chat_id"], "file_id": s["file_id"],
            "audio": f"gen_audio/query/{s['file_id']}.wav",
            "ref_text": s["ref_text"], "hyp_text": s["hyp_text"],
            "orig": p.orig, "new": p.best.concept,
            "span": [p.c0, p.c1], "t_start": p.t_start, "t_end": p.t_end,
            "dist": p.best.dist, "sim": round(p.best.sim, 4),
            "py_sim": round(p.best.py_sim, 4), "homophone": p.best.homophone,
            "fast_path": p.fast_path, "channel": p.channel,
            "freq": p.best.freq, "freq_w": round(p.best.freq_w, 4),
            "asr_conf_mean": round(p.asr_conf_mean, 4),
            "asr_conf_min": round(p.asr_conf_min, 4),
            "score": round(p.score, 4),
            "delta_concept_err": a["delta_concept_err"],
            "delta_char": a["delta_char"],
            "auto_label": a["auto_label"],
            "manual_verdict": None,   # 人工判读回填
        })
    case_pool.sort(key=lambda c: (c["auto_label"] != "helpful",
                                  c["delta_concept_err"], c["delta_char"],
                                  -c["score"]))
    cases = case_pool[:20]
    cases_json.write_text(json.dumps({
        "meta": {"script": "scripts/18_guard_eval.py", "version": "v2_pinyin",
                 "conf_thresh": case_thresh, "fast_thresh": fth_star,
                 "weights": w_star,
                 "diagnostic": diagnostic,
                 "diagnostic_note": ("主工作阈值下替换数<20，案例取自 helpful 最多的"
                                     "扫描阈值，仅作论文讨论素材") if diagnostic else None,
                 "n_replace_total_at_workpoint": n_rep,
                 "selection": "helpful 优先（Δ概念错误↓），不足 20 以 neutral/harmful 补足",
                 "auto_label_def": replace_stats["attribution_note"]},
        "cases": cases}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# HC-WER Guard top 纠错案例 v2（词法+拼音通道，论文图素材）", "",
             f"- 工作点 weights α={w_star[0]},β={w_star[1]},γ={w_star[2]},δ={d_user}；"
             f"conf_thresh = {th_star}，fast_thresh = {fth_star}（{choice_note}）",
             f"- 案例取数阈值 = {case_thresh}"
             + ("（诊断性：主阈值下替换不足 20 条）" if diagnostic else ""),
             f"- 替换总数 {n_rep}（fast {replace_stats['n_fast']} / "
             f"normal {replace_stats['n_normal']}），以下 {len(cases)} 条按归因排序"
             "（helpful 优先，harmful 殿后）",
             "- auto_label：helpful=概念错误↓；harmful=概念错误↑（误替换）；"
             "neutral_*=概念错误不变（附字符级变化）",
             "- channel：fast=同音快速通道（py_sim=1.0 且 dist≤2）；"
             "normal=低置信正常通道",
             "- manual_verdict 列由人工判读后回填", "",
             "| # | auto | channel | orig → new | d | sim | py_sim | freq | conf "
             "| score | Δconc | Δchar | ref 上下文 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in enumerate(cases, 1):
        ctx = c["ref_text"][:34] + ("…" if len(c["ref_text"]) > 34 else "")
        lines.append(
            f"| {k} | {c['auto_label']} | {c['channel']} "
            f"| {c['orig']} → {c['new']} "
            f"| {c['dist']} | {c['sim']:.2f} | {c['py_sim']:.2f} | {c['freq']} "
            f"| {c['asr_conf_mean']:.2f} | {c['score']:.3f} "
            f"| {c['delta_concept_err']} | {c['delta_char']} | {ctx} |")
    lines += ["", "## 案例明细（含音频定位）", ""]
    for k, c in enumerate(cases, 1):
        lines += [
            f"### 案例 {k}：{c['orig']} → {c['new']}（{c['auto_label']}, {c['channel']}）",
            f"- chat_id: `{c['chat_id']}`  file_id: `{c['file_id']}`",
            f"- 音频: `{c['audio']}`  时间窗: [{c['t_start']}, {c['t_end']}]s",
            f"- ref: {c['ref_text']}",
            f"- hyp: {c['hyp_text']}",
            f"- 得分分解: py_sim={c['py_sim']}, sim={c['sim']}, "
            f"freq_w={c['freq_w']}, conf_mean={c['asr_conf_mean']}, "
            f"score={c['score']}, homophone={c['homophone']}",
            f"- 归因: Δconcept_err={c['delta_concept_err']}, "
            f"Δchar={c['delta_char']}",
            f"- 人工判读: _待回填_", ""]
    cases_md.parent.mkdir(parents=True, exist_ok=True)
    cases_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[cases] top{len(cases)} -> {cases_json} / {cases_md}", flush=True)

    # -- 收益空间（headroom） -------------------------------------------------
    headroom = None
    discrim = None
    coverage = None
    if not args.skip_headroom:
        print("[headroom] analyzing S/D error reachability ...", flush=True)
        headroom = headroom_analysis(df, lex, automaton,
                                     dist_max=GuardConfig().dist_max)
        hs = headroom["summary"]
        print(f"[headroom] D fixable {hs['D_fixable']}/{hs['D_total']} "
              f"(form {hs['D_fixable_form']}, homophone {hs['D_fixable_homophone']}); "
              f"S fixable {hs['S_fixable']}/{hs['S_total']}", flush=True)
        # 可分性：最宽阈值上的提案质量分解
        _, fired_all = sweep_data[min(SWEEP)]
        rows_d = []
        for si, p in fired_all:
            a = attr_cached(si, samples[si], p, automaton)
            rows_d.append({
                "dist": p.best.dist,
                "len_change": abs(len(p.orig) - len(p.best.concept)),
                "shared": len(set(p.orig) & set(p.best.concept)),
                "py_sim": p.best.py_sim,
                "homophone": p.best.homophone,
                "channel": p.channel,
                "label": a["auto_label"],
            })

        def sub(pred):
            g = [r for r in rows_d if pred(r)]
            h = sum(1 for r in g if r["label"] == "helpful")
            ha = sum(1 for r in g if r["label"] == "harmful")
            return {"n": len(g), "helpful": h, "harmful": ha,
                    "helpful_rate": round(h / len(g), 4) if g else None}

        discrim = {
            "n_total": len(rows_d),
            "by_dist": {"d1": sub(lambda r: r["dist"] == 1),
                        "d2": sub(lambda r: r["dist"] == 2)},
            "by_len_change": {"same_len": sub(lambda r: r["len_change"] == 0),
                              "len_changed": sub(lambda r: r["len_change"] > 0)},
            "by_shared": {"share_char": sub(lambda r: r["shared"] > 0),
                          "no_share": sub(lambda r: r["shared"] == 0)},
            "joint_d1_same_len": sub(
                lambda r: r["dist"] == 1 and r["len_change"] == 0),
            "v2_by_homophone": {"homophone": sub(lambda r: r["homophone"]),
                                "non_homophone": sub(lambda r: not r["homophone"])},
            "v2_by_channel": {"fast": sub(lambda r: r["channel"] == "fast"),
                              "normal": sub(lambda r: r["channel"] == "normal")},
            "note": "在最宽扫描阈值上统计；helpful=替换后概念错误↓。v2 新增同音/"
                    "通道维度可分性。",
        }
        print(f"[discrim] homophone: {discrim['v2_by_homophone']['homophone']}, "
              f"fast: {discrim['v2_by_channel']['fast']}", flush=True)
        # 瓶颈定位：oracle 可修复错误在哪一级丢失
        coverage = coverage_analysis(headroom["fixable_records"], samples, lex)
        print(f"[coverage] rank1={coverage['rank1_correct']}/"
              f"{coverage['n_fixable']}, wrong_top={coverage['candidate_wrong_top']}, "
              f"window_is_concept={coverage['window_is_other_concept']}, "
              f"not_triggered={coverage['window_not_triggered']}", flush=True)
        headroom.pop("fixable_records", None)  # 明细过大，不入 json

    # -- 阈值-收益曲线图 --------------------------------------------------------
    if not args.smoke:
        make_threshold_fig(sweep_rows, th_star, fth_star, w_star, verdict,
                           v1_json, fig_path)
        print(f"[fig] saved -> {fig_path}", flush=True)

    # -- 汇总输出 --------------------------------------------------------------
    out = {
        "meta": {
            "script": "scripts/18_guard_eval.py",
            "version": "v2_pinyin",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": "HC-WER Guard (M3 lexical+pinyin fast channel) before/after "
                       "evaluation on released TTS query audio (EXPERIMENT_PLAN §5.3)",
            "ref": "ASR_train/ASR/query.csv text",
            "hyp": "data/processed/align/query/<file_id>.json text+words "
                   "(faster-whisper large-v3)",
            "guard": {
                "module": "src/mmedfd/guard.py",
                "version": "v2_pinyin",
                "score": "α·pinyin_sim + β·edit_sim(rapidfuzz.ratio/100) + "
                         "γ·freq_w(log1p) − δ·asr_conf(mean word prob)",
                "pinyin": "pypinyin 无声调归一（同音=1.0）；声母/韵母其一相同记"
                          "0.5 替换代价的加权音节编辑距离归一；多音字取首选读音",
                "fast_path": "best 候选与窗口逐字同音(py_sim=1.0)且 dist≤dist_max → "
                             "以 fast_thresh 低阈值放行；mark_only_conf 约束优先",
                "conf_thresh_default": GuardConfig().conf_thresh,
                "fast_thresh_default": GuardConfig().fast_thresh,
                "weights_used": {"alpha": w_star[0], "beta": w_star[1],
                                 "gamma": w_star[2], "delta": d_user},
                "fast_thresh_used": fth_star,
                "conf_thresh_used": th_star,
                "workpoint_choice": choice_note,
                "conf_low": GuardConfig().conf_low,
                "dist_max": GuardConfig().dist_max,
                "min_chars": GuardConfig().min_chars,
                "mark_only_conf": GuardConfig().mark_only_conf,
                "constraints": "≥2字 / 词边界对齐(词级时间戳) / ASR置信度加权 / trie 校验",
                "semantic_channel": "semantic_verify() 预留，当前返回 None(未启用)，"
                                    "全部替换为 provisional",
            },
            "v1_reference": "data/processed/guard_eval_v1.json（词法单通道快照）",
            "n_text_word_mismatch": n_inexact,
            "bootstrap": f"paired session(chat_id)-level cluster bootstrap, "
                         f"B={args.n_boot}, seed={args.seed}, 95% percentile CI",
            "smoke": bool(args.smoke),
        },
        "verdict": verdict,
        "before": micro_before,
        "after": micro_after,
        "delta": {m: (micro_after[m] - micro_before[m])
                  if micro_after[m] is not None else None
                  for m in ("cer", "hcwer", "recall")},
        "bootstrap_ci95": ci,
        "threshold_sweep": sweep_rows,
        "weight_grid": grid,
        "replace_stats": replace_stats,
        "channel_breakdown": ch_break,
        "headroom": headroom,
        "discriminability": discrim,
        "coverage": coverage,
        "outputs": {"json": str(out_json), "audit": str(audit_path),
                    "cases_json": str(cases_json), "cases_md": str(cases_md),
                    "fig": str(fig_path)},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[json] saved -> {out_json}", flush=True)

    print("\n===== SUMMARY (v2 pinyin) =====", flush=True)
    print(f"workpoint weights={w_star} fast={fth_star} th={th_star} ({choice_note})")
    print(f"CER     {micro_before['cer']:.4f} -> {micro_after['cer']:.4f} "
          f"(Δ {out['delta']['cer']:+.5f}, CI95 [{ci['cer_delta']['ci95_lo']:+.5f}, "
          f"{ci['cer_delta']['ci95_hi']:+.5f}])")
    print(f"HC-WER  {micro_before['hcwer']:.4f} -> {micro_after['hcwer']:.4f} "
          f"(Δ {out['delta']['hcwer']:+.5f}, CI95 [{ci['hcwer_delta']['ci95_lo']:+.5f}, "
          f"{ci['hcwer_delta']['ci95_hi']:+.5f}])")
    print(f"recall  {micro_before['recall']:.4f} -> {micro_after['recall']:.4f} "
          f"(Δ {out['delta']['recall']:+.5f}, CI95 [{ci['recall_delta']['ci95_lo']:+.5f}, "
          f"{ci['recall_delta']['ci95_hi']:+.5f}])")
    print(f"replace={n_rep} (fast {replace_stats['n_fast']}/normal "
          f"{replace_stats['n_normal']})  harmful={replace_stats['harmful_concept']} "
          f"({(replace_stats['harmful_rate'] or 0) * 100:.1f}%)  "
          f"helpful={replace_stats['helpful_concept']}  mark={n_marks}")
    print(f"verdict: {verdict['conclusion']} (pass={verdict['pass']})")

    if not args.smoke:
        spath = update_pipeline_summary(cfg, "18_guard_eval", {
            "version": "v2_pinyin",
            "conf_thresh": th_star, "fast_thresh": fth_star, "weights": w_star,
            "verdict": verdict,
            "before": micro_before, "after": micro_after,
            "delta": out["delta"], "bootstrap_ci95": ci,
            "replace_stats": replace_stats, "channel_breakdown": ch_break,
            "outputs": out["outputs"]})
        print(f"pipeline_summary : {spath}")


if __name__ == "__main__":
    sys.exit(main())
