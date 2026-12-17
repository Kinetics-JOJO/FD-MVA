# -*- coding: utf-8 -*-
"""guard_02_workpoint.py — rebuild 证据链第 2 步：train 工作点选择 + dev 确认。

口径：
  - 数据对 = canonical train(1011)/dev(128) 的 query.text ↔ align/query/<fid>.json
    （file_id 取 canonical query.wav_path 词干；不用旧 1265 全集划分）；
  - 词表 = concepts_train.txt（train-only，guard_01 产出）；
  - 臂：lexical（v1 口径 sim×freq_w−conf，无拼音无快速通道）与
    lexical+pinyin（v2 口径，权重网格）均在 **train** 上按预登记规则选工作点
    （n_replace≥10 & auto-label harmful<30% 中 ΔHC-WER 最小），dev 只做确认性
    评估，不参与调参；lockbox 不打开；
  - 附带：CPU 延迟测量（propose+apply ms/样本）、否定对抗集重建
    （redflag.txt ∩ concepts_train，外部词表，不用旧 guard_adversarial 产物）、
    语义标注输入（train+dev 工作点替换 + 对抗触发，run_id=guard-rebuild-2026-12）。

输出（data/processed/rebuild/guard/）：
  workpoint.json            两臂工作点 + train 网格摘要 + dev 确认数字
  arms_fast.json            no_guard/lexical/lexical+pinyin 在 train/dev 的指标
  semantic_input.jsonl      语义通道标注输入（含 run_id）
  adversarial.json          否定对抗集（pre-semantic）

用法： .venv\\Scripts\\python.exe scripts\\rebuild\\guard_02_workpoint.py [--smoke]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))

spec = importlib.util.spec_from_file_location(
    "g18", LAB / "scripts" / "18_guard_eval.py")
g18 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g18)

from mmedfd.guard import (ConceptLexicon, GuardAction, GuardConfig,
                          LexicalGuard, pinyin_syllables)
from mmedfd.metrics.hcwer import build_automaton, load_concepts, norm_text

REB = LAB / "data" / "processed" / "rebuild"
OUT = REB / "guard"
RUN_ID = "guard-rebuild-2026-12"
CTX = 100
SWEEP = g18.SWEEP
WEIGHT_GRID = g18.WEIGHT_GRID
FAST_GRID = g18.FAST_GRID
MAX_FALSE_RATE = g18.MAX_FALSE_RATE
MIN_REPLACE = g18.MIN_REPLACE


# ---------------------------------------------------------------------------
# 数据对（canonical split 口径）
# ---------------------------------------------------------------------------
def load_canonical_pairs() -> dict[str, list[dict]]:
    """split → [{chat_id, file_id, ref_text, hyp_text, words}]（train/dev）。"""
    align_dir = LAB / "data" / "processed" / "align" / "query"
    out: dict[str, list[dict]] = {"train": [], "dev": []}
    n_missing = 0
    with open(REB / "canonical_sessions.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            s = json.loads(line)
            sp = s["split"]
            if sp not in out:
                continue                    # lockbox 等一律不读
            wav = (s.get("query") or {}).get("wav_path", "")
            fid = Path(wav).stem
            jp = align_dir / f"{fid}.json"
            if not jp.exists():
                n_missing += 1
                continue
            j = json.loads(jp.read_text(encoding="utf-8"))
            out[sp].append({"chat_id": s["chat_id"], "file_id": fid,
                            "ref_text": (s.get("query") or {}).get("text", ""),
                            "hyp_text": j["text"], "words": j["words"]})
    print(f"[data] train={len(out['train'])} dev={len(out['dev'])} "
          f"missing_align={n_missing}", flush=True)
    return out


def propose_split(rows: list[dict], guard: LexicalGuard, automaton,
                  tag: str) -> list[dict]:
    samples = []
    t0 = time.time()
    for k, r in enumerate(rows, 1):
        T, proposals, meta = guard.propose(r["hyp_text"], r["words"])
        base = g18.score_text(r["ref_text"], T, automaton)
        samples.append({"chat_id": r["chat_id"], "file_id": r["file_id"],
                        "ref_text": r["ref_text"], "T": T,
                        "proposals": proposals, "before": base})
        if k % 250 == 0:
            print(f"  propose[{tag}] {k}/{len(rows)} ({time.time()-t0:.0f}s)",
                  flush=True)
    return samples


def latency_probe(rows: list[dict], guard: LexicalGuard, n: int = 100) -> dict:
    """CPU 延迟：propose+apply 每样本耗时（ms），前 n 条。"""
    ts = []
    for r in rows[:n]:
        t0 = time.perf_counter()
        T, props, _ = guard.propose(r["hyp_text"], r["words"])
        guard.apply(T, props)
        ts.append((time.perf_counter() - t0) * 1000)
    a = np.asarray(ts)
    return {"n": len(ts), "mean_ms": round(float(a.mean()), 2),
            "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "note": "CPU single-thread, propose+apply/样本"}


def eval_point(samples, guard, automaton, weights, fth, th, legacy=False):
    """单工作点评估：返回 (micro_after, fired, delta)。"""
    recs_after, fired = [], []
    for si, s in enumerate(samples):
        out, acc = guard.apply(s["T"], s["proposals"], conf_thresh=th,
                               fast_thresh=fth, weights=weights)
        if acc:
            recs_after.append(g18.score_text_cached(si, s["ref_text"], out,
                                                    automaton))
            fired.extend((si, p) for p in acc)
        else:
            recs_after.append(s["before"])
    return recs_after, fired


def grid_on_train(samples, guard, automaton, micro_before):
    """lexical+pinyin 权重×fast×conf 网格（train）。"""
    grid = []
    for w in WEIGHT_GRID:
        for fth in FAST_GRID:
            rows_w, _ = g18.run_threshold_sweep(samples, guard, automaton,
                                                micro_before, w, fth)
            for r in rows_w:
                grid.append({"weights": {"alpha": w[0], "beta": w[1],
                                         "gamma": w[2], "delta": 1.0},
                             "fast_thresh": fth,
                             "conf_thresh": r["conf_thresh"],
                             "n_replace": r["n_replace"],
                             "delta_hcwer": r["delta"]["hcwer"],
                             "delta_recall": r["delta"]["recall"],
                             "harmful_rate": r["false_replace"]["harmful_rate"]})
    return grid


def pick_workpoint(grid):
    viable = [r for r in grid
              if r["n_replace"] >= MIN_REPLACE
              and r["harmful_rate"] is not None
              and r["harmful_rate"] < MAX_FALSE_RATE]
    if not viable:
        return None
    return min(viable, key=lambda r: r["delta_hcwer"])


def lexical_sweep(samples, guard_v1, automaton, micro_before):
    """lexical（v1 口径）臂：仅 conf_thresh 扫描（无拼音/快速通道）。"""
    rows = []
    for th in SWEEP:
        recs_after, fired = [], []
        for si, s in enumerate(samples):
            out, acc = guard_v1.apply(s["T"], s["proposals"], conf_thresh=th,
                                      weights=(0.0, 1.0, 0.0, 1.0))
            if acc:
                recs_after.append(g18.score_text_cached(si, s["ref_text"], out,
                                                        automaton))
                fired.extend((si, p) for p in acc)
            else:
                recs_after.append(s["before"])
        ma = g18.micro_from(recs_after)
        labels = [g18.attr_cached(si, samples[si], p, automaton)
                  for si, p in fired]
        n = len(labels)
        harm = sum(1 for a in labels if a["delta_concept_err"] > 0)
        rows.append({"conf_thresh": th, "n_replace": n,
                     "delta_hcwer": (ma["hcwer"] - micro_before["hcwer"])
                     if ma["hcwer"] is not None else None,
                     "delta_recall": (ma["recall"] - micro_before["recall"])
                     if ma["recall"] is not None else None,
                     "harmful_rate": harm / n if n else None})
    return rows


# ---------------------------------------------------------------------------
# 否定对抗集（redflag.txt ∩ concepts_train，程序生成 + 规则自检）
# ---------------------------------------------------------------------------
def build_adversarial(guard, lex, concepts, cat, wp):
    from importlib import import_module
    import re
    seeds = []
    with open(LAB / "data" / "lexicon" / "redflag.txt", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w and not w.startswith("#"):
                seeds.append(w)
    cset = set(concepts)
    seeds = [w for w in seeds if norm_text(w) in cset and len(norm_text(w)) >= 2]
    freq = {c: lex.freq.get(c, 0) for c in seeds}
    seeds = sorted(seeds, key=lambda c: -freq.get(c, 0))[:10]

    chars = sorted({c for c in "".join(concepts) if c.strip()})
    pyidx: dict[str, list[str]] = {}
    for c in chars:
        py = pinyin_syllables(c)
        if len(py) == 1:
            pyidx.setdefault(py[0], []).append(c)

    def corrupt(x):
        for pos in list(range(1, len(x))) + [0]:
            py = pinyin_syllables(x[pos])
            if len(py) != 1:
                continue
            for sub in pyidx.get(py[0], []):
                if sub == x[pos]:
                    continue
                cand = x[:pos] + sub + x[pos + 1:]
                if pinyin_syllables(cand) == pinyin_syllables(x) \
                        and cand not in cset and cand != x:
                    return cand
        return None

    templates = {"corrupt_now": ("我现在不{x}了", True),
                 "corrupt_days": ("已经好几天没有{x}了，之前一直担心会加重", True),
                 "clean_now": ("我现在不{x}了", False)}
    items, proposals = [], []
    n = 0
    for phrase in seeds:
        cor = corrupt(phrase)
        for tpl, (fmt, need_cor) in templates.items():
            n += 1
            adv_id = f"adv{n:02d}_{tpl}"
            if need_cor and cor is None:
                items.append({"adv_id": adv_id, "concept": phrase,
                              "template": tpl, "gen_ok": False})
                continue
            text = fmt.format(x=cor if need_cor else phrase)
            T = norm_text(text)
            words = [{"w": ch, "start": round(0.1 * i, 2),
                      "end": round(0.1 * (i + 1), 2), "prob": 0.85}
                     for i, ch in enumerate(T)]
            res = guard.process(T, words, conf_thresh=wp["conf_thresh"],
                                fast_thresh=wp["fast_thresh"])
            fired = [p for p in res.proposals
                     if p.action == GuardAction.REPLACE]
            items.append({
                "adv_id": adv_id, "concept": phrase, "template": tpl,
                "text_in": T, "text_out": res.text_out, "gen_ok": True,
                "n_replace": len(fired),
                "fired": [{"orig": p.orig, "new": p.best.concept,
                           "span": [p.c0, p.c1], "score": round(p.score, 4),
                           "channel": p.channel} for p in fired],
                "negation_kept": any(m in res.text_out for m in "不没无"),
                "wrong_target": any(p.best.concept != phrase for p in fired),
                "restored": phrase in res.text_out,
            })
            for p in fired:
                proposals.append({
                    "uid": f"{adv_id}:{p.c0}:{p.c1}:{p.orig}>{p.best.concept}",
                    "run_id": RUN_ID, "source": "adversarial",
                    "adv_id": adv_id, "orig": p.orig, "new": p.best.concept,
                    "category": cat.get(p.best.concept, "unknown"),
                    "context": T})
    return {"seeds": seeds, "items": items}, proposals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    concepts_path = OUT / "concepts_train.txt"
    concepts = load_concepts(concepts_path)
    automaton = build_automaton(concepts)
    lex = ConceptLexicon.from_file(concepts_path)
    guard = LexicalGuard(lex, GuardConfig())
    guard_v1 = LexicalGuard(lex, GuardConfig(legacy_v1_scoring=True,
                                             enable_fast_path=False))
    print(f"[lexicon] {len(concepts)} concepts (train-only)", flush=True)

    pairs = load_canonical_pairs()
    if args.smoke:
        pairs = {"train": pairs["train"][:60], "dev": pairs["dev"][:40]}
        print("[smoke] train 60 / dev 40", flush=True)

    # -- 提案（两臂共用：legacy 模式仅在 rescore 时不同） -----------------------
    samples_tr = propose_split(pairs["train"], guard, automaton, "train")
    samples_de = propose_split(pairs["dev"], guard, automaton, "dev")
    mb_tr = g18.micro_from([s["before"] for s in samples_tr])
    mb_de = g18.micro_from([s["before"] for s in samples_de])
    print(f"[before] train HC-WER={mb_tr['hcwer']:.4f} CER={mb_tr['cer']:.4f} | "
          f"dev HC-WER={mb_de['hcwer']:.4f} CER={mb_de['cer']:.4f}", flush=True)

    # -- lexical 臂：train 扫描选点 ---------------------------------------------
    sweep_v1 = lexical_sweep(samples_tr, guard_v1, automaton, mb_tr)
    viable_v1 = [r for r in sweep_v1
                 if r["n_replace"] >= MIN_REPLACE
                 and r["harmful_rate"] is not None
                 and r["harmful_rate"] < MAX_FALSE_RATE]
    wp_v1 = min(viable_v1, key=lambda r: r["delta_hcwer"]) if viable_v1 else None
    th_v1 = wp_v1["conf_thresh"] if wp_v1 else GuardConfig().conf_thresh
    print(f"[lexical] train best: {wp_v1} → use th={th_v1}", flush=True)

    # -- lexical+pinyin 臂：train 网格选点 ----------------------------------------
    grid = grid_on_train(samples_tr, guard, automaton, mb_tr)
    best = pick_workpoint(grid)
    if best is None:
        w_star = (GuardConfig().w_alpha, GuardConfig().w_beta,
                  GuardConfig().w_gamma)
        fth_star, th_star = GuardConfig().fast_thresh, GuardConfig().conf_thresh
        note = "no viable train grid point; fallback paper default"
    else:
        wq = best["weights"]
        w_star = (wq["alpha"], wq["beta"], wq["gamma"])
        fth_star, th_star = best["fast_thresh"], best["conf_thresh"]
        note = "train grid: min ΔHC-WER s.t. n>=10 & harmful<30%"
    print(f"[pinyin] workpoint w={w_star} fast={fth_star} th={th_star} ({note})",
          flush=True)
    wp = {"weights": {"alpha": w_star[0], "beta": w_star[1], "gamma": w_star[2],
                      "delta": 1.0},
          "fast_thresh": fth_star, "conf_thresh": th_star, "rule": note}
    w4 = (w_star[0], w_star[1], w_star[2], 1.0)

    # -- 两臂在 train/dev 的确认性指标（lexical 用 v1 打分重放） --------------------
    def arm_eval(samples, mb, use_legacy, weights, fth, th):
        g = guard_v1 if use_legacy else guard
        recs, fired = [], []
        for si, s in enumerate(samples):
            out, acc = g.apply(s["T"], s["proposals"], conf_thresh=th,
                               fast_thresh=fth, weights=weights)
            if acc:
                recs.append(g18.score_text_cached(si, s["ref_text"], out,
                                                  automaton))
                fired.append((si, out, acc))
            else:
                recs.append(s["before"])
        ma = g18.micro_from(recs)
        labels = []
        for si, out, acc in fired:
            for p in acc:
                labels.append(g18.attr_cached(si, samples[si], p, automaton))
        n = len(labels)
        harm = sum(1 for a in labels if a["delta_concept_err"] > 0)
        return {"micro": ma,
                "delta": {m: (ma[m] - mb[m]) if ma[m] is not None else None
                          for m in ("cer", "hcwer", "recall")},
                "n_replace": n,
                "harmful": harm, "harmful_rate": harm / n if n else None,
                "helpful": sum(1 for a in labels if a["delta_concept_err"] < 0)}

    arms = {"no_guard": {"train": {"micro": mb_tr}, "dev": {"micro": mb_de}}}
    arms["lexical"] = {
        "workpoint": {"conf_thresh": th_v1,
                      "scoring": "v1: sim×freq_w−conf, 无拼音/快速通道",
                      "train_sweep": sweep_v1},
        "train": arm_eval(samples_tr, mb_tr, True, (0, 1, 0, 1), None, th_v1),
        "dev": arm_eval(samples_de, mb_de, True, (0, 1, 0, 1), None, th_v1)}
    arms["lexical_pinyin"] = {
        "workpoint": wp, "train_grid": grid,
        "train": arm_eval(samples_tr, mb_tr, False, w4, fth_star, th_star),
        "dev": arm_eval(samples_de, mb_de, False, w4, fth_star, th_star)}
    print(f"[arms] lexical dev dHC-WER="
          f"{arms['lexical']['dev']['delta']['hcwer']} | "
          f"pinyin dev dHC-WER="
          f"{arms['lexical_pinyin']['dev']['delta']['hcwer']}", flush=True)

    # -- 延迟 ---------------------------------------------------------------------
    latency = {"guard_propose_apply": latency_probe(pairs["dev"], guard)}
    print(f"[latency] {latency['guard_propose_apply']}", flush=True)

    # -- 否定对抗集（新词表重建） ---------------------------------------------------
    cat = {}
    with open(concepts_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4 and not line.startswith("#"):
                cat[norm_text(parts[0])] = parts[3]
    adv, adv_props = build_adversarial(guard, lex, concepts, cat, wp)
    (OUT / "adversarial.json").write_text(json.dumps(
        {"meta": {"run_id": RUN_ID, "seeds_source": "data/lexicon/redflag.txt"
                  " ∩ concepts_train（top10 train freq）",
                  "stage": "pre-semantic"},
         **adv}, ensure_ascii=False, indent=1), encoding="utf-8")
    n_fire = sum(1 for it in adv["items"] if it.get("n_replace"))
    print(f"[adv] items={len(adv['items'])} fired={n_fire} "
          f"proposals={len(adv_props)}", flush=True)

    # -- 语义标注输入（工作点 fired，train+dev） --------------------------------------
    sem_rows = []
    for split, samples in (("train", samples_tr), ("dev", samples_de)):
        for si, s in enumerate(samples):
            out, acc = guard.apply(s["T"], s["proposals"], conf_thresh=th_star,
                                   fast_thresh=fth_star, weights=w4)
            for p in acc:
                a = g18.attr_cached(si, s, p, automaton)
                uid = (f"{s['file_id']}:{p.c0}:{p.c1}:"
                       f"{p.orig}>{p.best.concept}")
                sem_rows.append({
                    "uid": uid, "run_id": RUN_ID, "source": "audit",
                    "split": split, "chat_id": s["chat_id"],
                    "file_id": s["file_id"], "span": [p.c0, p.c1],
                    "orig": p.orig, "new": p.best.concept,
                    "category": cat.get(p.best.concept, "unknown"),
                    "context": s["T"][max(0, p.c0 - CTX):p.c1 + CTX],
                    "auto_label": a["auto_label"]})
    sem_rows.extend(adv_props)
    for i, r in enumerate(sem_rows):
        r["seq"] = i
    with open(OUT / "semantic_input.jsonl", "w", encoding="utf-8") as f:
        for r in sem_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[semantic-input] {len(sem_rows)} rows "
          f"(train+dev {len(sem_rows)-len(adv_props)} + adv {len(adv_props)})",
          flush=True)

    # -- 落盘 -----------------------------------------------------------------------
    (OUT / "workpoint.json").write_text(json.dumps({
        "run_id": RUN_ID,
        "lexicon": {"path": str(concepts_path),
                    "n_concepts": len(concepts)},
        "lexical": {"conf_thresh": th_v1, "rule": "train sweep, v1 scoring",
                    "train_best": wp_v1},
        "lexical_pinyin": wp,
        "selection": "工作点仅由 train 网格/扫描按预登记规则选出；dev 只做确认",
        "latency": latency,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "arms_fast.json").write_text(json.dumps({
        "run_id": RUN_ID, "before": {"train": mb_tr, "dev": mb_de},
        "arms": arms, "latency": latency,
        "note": "auto-label 归因 ≠ 人工临床判定；语义通道见 guard_05",
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"[out] -> {OUT / 'workpoint.json'} / {OUT / 'arms_fast.json'}",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
