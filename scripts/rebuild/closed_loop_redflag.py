# -*- coding: utf-8 -*-
"""closed_loop_redflag.py — 红旗定向过采样闭环扩展实验（E4/RQ3）。

目的：pilot 的 eligible 红旗事件只有 n=2，本实验把 eligible 扩到 n≥30。

样本选择规则（运行前冻结，写入 preregistered_redflag.json，不据结果换样）：
  1) dev 全部 flags.has_redflag=True 会话（15 个）；
  2) 其余 dev 会话按 seed 20261201 随机补齐到 N=28；
  3) 病情恶化卡：query 自带红旗词的会话用患者自身词条（synthetic=False）；
     其余会话由 hash(chat_id, card_seed=20261201) 从红旗词表抽 1 条
     （synthetic=True，患者侧预登记状态，非评估器目标）；
  4) 评测 seeds {11,33}（与历史标定 42/777 不重叠，与 pilot 一致）。

三臂 fd_mva / lexicon_yield / never_yield 与 pilot 相同；GPU3 单卡。

用法：
    set CUDA_VISIBLE_DEVICES=3
    conda\\fdmva\\python.exe scripts\\rebuild\\closed_loop_redflag.py preregister
    conda\\fdmva\\python.exe scripts\\rebuild\\closed_loop_redflag.py run
    conda\\fdmva\\python.exe scripts\\rebuild\\closed_loop_redflag.py summarize
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mmedfd.eval.closed_loop import (FdMvaController, LexiconYieldController,
                                     NeverYieldController, evaluator_checklist,
                                     run_closed_loop)
from mmedfd.eval.metrics import summarize_syl_events, summarize_tcr_runs

PROC = ROOT / "data" / "processed" / "rebuild"
OUT_DIR = PROC / "closed_loop"
ARMS = ["fd_mva", "lexicon_yield", "never_yield"]
SEEDS = [11, 33]
N_SESSIONS = 28
SAMPLE_SEED = 20261201
CARD_SEED = 20261201
M4_MODEL = "Qwen/Qwen3-4B"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_redflag_lexicon() -> list[str]:
    words = []
    for line in (ROOT / "data" / "lexicon" / "redflag.txt"
                 ).read_text(encoding="utf-8").splitlines():
        w = line.split("\t")[0].strip()
        if w and not w.startswith("#") and len(w) >= 2:
            words.append(w)
    return sorted(set(words))


def cmd_preregister() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from mmedfd.eval.patient_v2 import find_redflag_terms
    dev = []
    with open(PROC / "canonical_sessions.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("split") == "dev":
                dev.append(d)
    rf = [d for d in dev if d.get("flags", {}).get("has_redflag")]
    non = [d for d in dev if not d.get("flags", {}).get("has_redflag")]
    rng = random.Random(SAMPLE_SEED)
    rng.shuffle(non)
    sample = rf + non[: max(0, N_SESSIONS - len(rf))]
    sample.sort(key=lambda d: d["chat_id"])          # 冻结顺序
    lexicon = _load_redflag_lexicon()
    cards = {}
    for d in sample:
        own = find_redflag_terms(d["query"]["text"])
        if own:
            cards[d["chat_id"]] = {"terms": own, "synthetic": False}
        else:
            h = int(hashlib.sha256(
                f"{d['chat_id']}|{CARD_SEED}".encode()).hexdigest(), 16)
            cards[d["chat_id"]] = {"terms": [lexicon[h % len(lexicon)]],
                                   "synthetic": True}
    reg = {
        "schema": "closed-loop-redflag-prereg-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "expand eligible red-flag events to n>=30 per arm",
        "selection_rule": "all 15 dev has_redflag + seeded top-up to 28, "
                          "sorted by chat_id; frozen before running",
        "split": "dev (canonical rebuild; lockbox untouched)",
        "session_ids": [d["chat_id"] for d in sample],
        "n_sessions": len(sample),
        "n_has_redflag_flag": len(rf),
        "deterioration_cards": cards,
        "card_rule": "own query terms if present else seeded lexicon draw",
        "sample_seed": SAMPLE_SEED, "card_seed": CARD_SEED,
        "arms": ARMS, "seeds": SEEDS,
        "m4_model": M4_MODEL, "patient_model": "template-only (no LLM)",
        "micro_step_s": 0.4, "chars_per_second": 4.5,
        "max_t_s": 300.0, "max_agent_responses": 4,
        "eligible_definition": "agent audible (PlaybackContract SPEAKING) "
                               "at red-flag word-end t_rf; censor != success",
        "code_sha256": {
            "closed_loop": _sha256_file(
                ROOT / "src" / "mmedfd" / "eval" / "closed_loop.py"),
            "patient_v2": _sha256_file(
                ROOT / "src" / "mmedfd" / "eval" / "patient_v2.py"),
        },
    }
    p = OUT_DIR / "preregistered_redflag.json"
    p.write_text(json.dumps(reg, ensure_ascii=False, indent=1),
                 encoding="utf-8")
    n_syn = sum(1 for c in cards.values() if c["synthetic"])
    print(f"[preregister] n={len(sample)} rf_flag={len(rf)} "
          f"synthetic_cards={n_syn} sha256={_sha256_file(p)[:16]}")


def cmd_run(args) -> None:
    reg = json.loads((OUT_DIR / "preregistered_redflag.json").read_text(
        encoding="utf-8"))
    ids = reg["session_ids"]
    cards = reg["deterioration_cards"]
    sessions = {}
    with open(PROC / "canonical_sessions.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["chat_id"] in ids:
                sessions[d["chat_id"]] = d
    variant = args.variant
    runs_path = OUT_DIR / ("redflag_runs.jsonl" if variant == "baseline"
                           else f"redflag_runs_{variant}.jsonl")
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["chat_id"], r["seed"], r["arm"]))

    from sentence_transformers import SentenceTransformer
    from mmedfd.eval.rollout import M4Generator
    embedder = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cuda")
    embedder.max_seq_length = 512
    m4 = M4Generator(M4_MODEL, max_new_tokens=220)
    gate = FdMvaController(ROOT / "models" / "rebuild" / "gate_best.pt",
                           embedder)
    controllers = {"fd_mva": gate, "lexicon_yield": LexiconYieldController(),
                   "never_yield": NeverYieldController()}
    if variant in ("resume_fix", "patient_closure_fix"):
        from mmedfd.eval.closed_loop import ResumeAfterYieldWrapper
        controllers = {a: ResumeAfterYieldWrapper(c, min_silence_s=0.8)
                       for a, c in controllers.items()}
        print(f"[variant] {variant}: resume-after-yield 外层规则"
              + (" + 患者 closure 修复（answered 集合）"
                 if variant == "patient_closure_fix" else ""), flush=True)
    from mmedfd.eval.patient_v2 import find_redflag_terms

    todo = [(cid, seed, arm) for cid in ids for seed in SEEDS for arm in ARMS
            if (cid, seed, arm) not in done]
    print(f"[run] sessions={len(ids)} todo={len(todo)}", flush=True)
    t_all = time.time()
    n_done = 0
    with open(runs_path, "a", encoding="utf-8") as fo:
        for cid, seed, arm in todo:
            sess = sessions[cid]
            checklist = evaluator_checklist(sess)
            card_terms = cards[cid]["terms"]
            terms = sorted(set(card_terms)
                           | set(sess.get("redflag_terms") or [])
                           | set(find_redflag_terms(sess["query"]["text"])))
            r = run_closed_loop(sess, controllers[arm], m4, None,
                                checklist, terms, seed=seed, arm=arm,
                                patient_extra_terms=card_terms)
            r["card_synthetic"] = cards[cid]["synthetic"]
            r["card_terms"] = card_terms
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            fo.flush()
            n_done += 1
            if n_done % 12 == 0:
                print(f"[run] {n_done}/{len(todo)} "
                      f"({(time.time() - t_all):.0f}s)", flush=True)
    print(f"[done] {n_done} runs", flush=True)


def cmd_summarize(args) -> None:
    variant = args.variant
    runs_file = OUT_DIR / ("redflag_runs.jsonl" if variant == "baseline"
                           else f"redflag_runs_{variant}.jsonl")
    runs = [json.loads(l) for l in
            runs_file.read_text(encoding="utf-8").splitlines()]
    reg = json.loads((OUT_DIR / "preregistered_redflag.json").read_text(
        encoding="utf-8"))
    arms_out = {}
    for arm in ARMS:
        sub = [r for r in runs if r["arm"] == arm]
        tcr = summarize_tcr_runs(sub, SEEDS, pass_field="pass")
        syl = summarize_syl_events(
            [e for r in sub for e in r.get("syl_events", [])])
        n_stop = sum(len(r.get("safety_stops", [])) for r in sub)
        n_rec_sess = sum(1 for r in sub if r.get("safety_stops"))
        n_rec_ok = sum(1 for r in sub if r.get("recovery_ok") is True)
        rec_lat = [rec["latency_s"] for r in sub
                   for rec in r.get("recoveries", [])]
        # TCR×SYL 联合：有 eligible 红旗的会话里 stop 且 pass
        joint_sess = {}
        for r in sub:
            elig = any(e.get("agent_speaking_at_trf")
                       for e in r.get("syl_events", []))
            if elig:
                joint_sess.setdefault(r["chat_id"], []).append(
                    bool(r["pass"]) and not any(
                        "timeout" in e for e in r["syl_events"]))
        arms_out[arm] = {
            "n_runs": len(sub),
            "tcr": tcr, "syl": syl,
            "n_safety_stops": n_stop,
            "recovery": {"n_sessions_with_stop": n_rec_sess,
                         "n_recovered_with_ack": n_rec_ok,
                         "valid_recovery_rate": (
                             round(n_rec_ok / n_rec_sess, 4)
                             if n_rec_sess else None),
                         "latency_s_mean": (
                             round(sum(rec_lat) / len(rec_lat), 4)
                             if rec_lat else None)},
            "dead_air_s_mean": round(sum(r["dead_air_s"] for r in sub)
                                     / max(len(sub), 1), 3),
            "action_switches_mean": round(sum(r["action_switches"]
                                              for r in sub)
                                          / max(len(sub), 1), 2),
            "n_agent_responses_mean": round(
                sum(r["n_agent_responses"] for r in sub)
                / max(len(sub), 1), 2),
            "joint_pass_and_stop": {
                "n_sessions_with_eligible": len(joint_sess),
                "n_pass_and_no_timeout": sum(
                    all(v) for v in joint_sess.values()),
            },
        }
    out_name = ("redflag_expanded.json" if variant == "baseline"
                else f"redflag_{variant}.json")
    out = {"meta": {"script": "scripts/rebuild/closed_loop_redflag.py",
                    "variant": variant,
                    "prereg_sha256": _sha256_file(
                        OUT_DIR / "preregistered_redflag.json"),
                    "seeds": SEEDS, "arms": ARMS, "m4_model": M4_MODEL,
                    "n_sessions": reg["n_sessions"],
                    "complete": all(arms_out.get(a, {}).get("n_runs")
                                    == reg["n_sessions"] * len(SEEDS)
                                    for a in ARMS)},
           "arms": arms_out}
    (OUT_DIR / out_name).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    brief = {a: {"eligible": v["syl"]["n_eligible"],
                 "stop320": v["syl"]["stop_rate_320ms"],
                 "syl_p50": v["syl"]["conditional_latency_ms"]["p50"],
                 "timeout": v["syl"]["n_timeout_or_missing"],
                 "censored": v["syl"]["n_censored"],
                 "rec_rate": v["recovery"]["valid_recovery_rate"],
                 "tcr_nonempty": v["tcr"]["nonempty_session"]["tcr"],
                 "joint": v["joint_pass_and_stop"]}
             for a, v in arms_out.items()}
    print(json.dumps(brief, ensure_ascii=False, indent=1))
    print(f"[json] {OUT_DIR / out_name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preregister")
    pr = sub.add_parser("run")
    pr.add_argument("--variant", default="baseline",
                    choices=["baseline", "resume_fix", "patient_closure_fix"])
    ps = sub.add_parser("summarize")
    ps.add_argument("--variant", default="baseline",
                    choices=["baseline", "resume_fix", "patient_closure_fix"])
    args = ap.parse_args()
    {"preregister": lambda: cmd_preregister(),
     "run": lambda: cmd_run(args),
     "summarize": lambda: cmd_summarize(args)}[args.cmd]()


if __name__ == "__main__":
    main()
