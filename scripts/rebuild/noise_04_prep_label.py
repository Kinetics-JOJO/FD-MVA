# -*- coding: utf-8 -*-
"""noise_04_prep_label.py — 噪声条件 Guard 触发与语义判定输入（venv）。

  A. 漂移校验：clean 重跑转写 vs 原 align/query（norm_text 一致率）——证明
     本轮 ASR 管线与 lockbox 原评估口径可复现；
  B. 每条件（clean/snr15/snr10/snr5）用冻结词表/工作点 propose+apply，
     收集触发替换 → noise_semantic_input.jsonl（uid 含条件）。

用法： .venv\\Scripts\\python.exe scripts\\rebuild\\noise_04_prep_label.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, LAB / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g18 = _load("g18", "scripts/18_guard_eval.py")

from mmedfd.guard import ConceptLexicon, GuardAction, GuardConfig, LexicalGuard
from mmedfd.metrics.hcwer import build_automaton, load_concepts, norm_text

OUT = LAB / "data" / "processed" / "rebuild" / "guard"
RUN_ID = "guard-noise-stress-2026-12"
CONDS = ["clean", "snr15", "snr10", "snr5"]
CTX = 100


def main() -> None:
    rows = [json.loads(l) for l in
            open(OUT / "lockbox_pairs.jsonl", encoding="utf-8")]

    # -- A. 漂移校验 ------------------------------------------------------------
    orig_dir = LAB / "data" / "processed" / "align" / "query"
    n_eq = n_tot = 0
    for r in rows:
        a = json.loads((orig_dir / f"{r['file_id']}.json").read_text(encoding="utf-8"))
        b = json.loads((OUT / "noise_align" / "clean"
                        / f"{r['file_id']}.json").read_text(encoding="utf-8"))
        n_eq += norm_text(a["text"]) == norm_text(b["text"])
        n_tot += 1
    drift = {"clean_vs_original_align": {"n": n_tot, "text_equal": n_eq,
                                         "equal_rate": round(n_eq / n_tot, 4)}}
    print(f"[drift] {n_eq}/{n_tot} clean 转写与原 align 完全一致", flush=True)

    # -- B. 各条件触发替换 ---------------------------------------------------------
    concepts = load_concepts(OUT / "concepts_train.txt")
    automaton = build_automaton(concepts)
    lex = ConceptLexicon.from_file(OUT / "concepts_train.txt")
    guard = LexicalGuard(lex, GuardConfig())
    wpf = json.loads((OUT / "workpoint.json").read_text(encoding="utf-8"))[
        "lexical_pinyin"]
    w = wpf["weights"]
    w4 = (w["alpha"], w["beta"], w["gamma"], w["delta"])
    fth, th = wpf["fast_thresh"], wpf["conf_thresh"]
    cat = {}
    with open(OUT / "concepts_train.txt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4 and not line.startswith("#"):
                cat[norm_text(parts[0])] = parts[3]

    n_rows = 0
    cond_stats = {}
    with open(OUT / "noise_semantic_input.jsonl", "w", encoding="utf-8") as f:
        for cond in CONDS:
            n_cond = 0
            for r in rows:
                jp = OUT / "noise_align" / cond / f"{r['file_id']}.json"
                if not jp.exists():
                    continue
                j = json.loads(jp.read_text(encoding="utf-8"))
                T, props, _ = guard.propose(j["text"], j["words"])
                _, acc = guard.apply(T, props, conf_thresh=th,
                                     fast_thresh=fth, weights=w4)
                for p in acc:
                    n_rows += 1
                    n_cond += 1
                    f.write(json.dumps({
                        "uid": f"{cond}:{r['file_id']}:{p.c0}:{p.c1}:"
                               f"{p.orig}>{p.best.concept}",
                        "run_id": RUN_ID, "source": "noise_stress",
                        "condition": cond, "chat_id": r["chat_id"],
                        "file_id": r["file_id"], "span": [p.c0, p.c1],
                        "orig": p.orig, "new": p.best.concept,
                        "py_sim": round(p.best.py_sim, 6),
                        "homophone": p.best.homophone,
                        "category": cat.get(p.best.concept, "unknown"),
                        "context": T[max(0, p.c0 - CTX):p.c1 + CTX]},
                        ensure_ascii=False) + "\n")
            cond_stats[cond] = n_cond
    (OUT / "noise_drift.json").write_text(
        json.dumps(drift, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[prep] fired={n_rows} {cond_stats} -> noise_semantic_input.jsonl",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
