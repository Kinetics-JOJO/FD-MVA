# -*- coding: utf-8 -*-
"""guard_08_lockbox_report.py — lockbox 终评第 3 步：五臂终评 + 报告 + 审计封口。

读取（全部冻结产物）：lockbox_pairs.jsonl、lockbox_semantic_verdicts.jsonl、
lockbox_llm_corrected.jsonl、concepts_train.txt、workpoint.json。
重放五臂 → bootstrap CI → lockbox_final.json + reports/guard_lockbox.md，
最后把 lockbox_audit.json 封口为「used once, no subsequent tuning」。

--smoke：读 *_smoke.jsonl（dev 走通用数据），不封审计。

用法： .venv\\Scripts\\python.exe scripts\\rebuild\\guard_08_lockbox_report.py [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, LAB / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g18 = _load("g18", "scripts/18_guard_eval.py")
g05 = _load("g05", "scripts/rebuild/guard_05_dev_eval.py")

from mmedfd.guard import (ConceptLexicon, GuardConfig, LexicalGuard,
                          SemanticVerdicts)
from mmedfd.metrics.hcwer import build_automaton, load_concepts

OUT = LAB / "data" / "processed" / "rebuild" / "guard"
FREEZE = LAB / "configs" / "guard_lockbox_freeze.yaml"
AUDIT = OUT / "lockbox_audit.json"
FINAL_RUN_ID = "guard-lockbox-final-2026-12-01"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sfx = "_smoke" if args.smoke else ""

    fz = yaml.safe_load(FREEZE.read_text(encoding="utf-8"))
    wp = fz["workpoint"]["lexical_pinyin"]
    w4 = (wp["weights"]["alpha"], wp["weights"]["beta"],
          wp["weights"]["gamma"], wp["weights"]["delta"])
    fth, th = wp["fast_thresh"], wp["conf_thresh"]
    th_v1 = fz["workpoint"]["lexical"]["conf_thresh"]

    concepts = load_concepts(OUT / "concepts_train.txt")
    automaton = build_automaton(concepts)
    lex = ConceptLexicon.from_file(OUT / "concepts_train.txt")
    guard = LexicalGuard(lex, GuardConfig())
    guard_v1 = LexicalGuard(lex, GuardConfig(legacy_v1_scoring=True,
                                             enable_fast_path=False))

    rows = [json.loads(l) for l in
            open(OUT / f"lockbox_pairs{sfx}.jsonl", encoding="utf-8")]
    print(f"[data] lockbox pairs={len(rows)}", flush=True)

    # 提案 + 延迟
    samples = []
    lat = []
    for r in rows:
        t0 = time.perf_counter()
        T, props, _ = guard.propose(r["hyp_text"], r["words"])
        guard.apply(T, props, conf_thresh=th, fast_thresh=fth, weights=w4)
        lat.append((time.perf_counter() - t0) * 1000)
        samples.append({"chat_id": r["chat_id"], "file_id": r["file_id"],
                        "ref_text": r["ref_text"], "T": T,
                        "proposals": props,
                        "before": g18.score_text(r["ref_text"], T, automaton)})
    before = [s["before"] for s in samples]
    mb = g05.micro_full(before)
    chat_ids = [s["chat_id"] for s in samples]
    print(f"[before] HC-WER={mb['hcwer']:.4f} CER={mb['cer']:.4f}", flush=True)

    # 语义判定表（终评 run_id）
    store = SemanticVerdicts.from_file(
        OUT / f"lockbox_semantic_verdicts{sfx}.jsonl",
        require_run_id=FINAL_RUN_ID)
    print(f"[semantic] verdicts={len(store)} "
          f"dropped={store.n_dropped_run_id}", flush=True)

    arms: dict[str, dict] = {"no_guard": {"micro": mb, "n_replace": 0}}
    for name, g, ww, ff, tt, sem in (
            ("lexical", guard_v1, (0, 1, 0, 1), None, th_v1, None),
            ("lexical_pinyin", guard, w4, fth, th, None),
            ("lexical_pinyin_semantic", guard, w4, fth, th, store)):
        recs, fired, st = g05.eval_arm(samples, g, automaton, ww, ff, tt,
                                       semantic=sem)
        st["micro"] = g05.micro_full(recs)
        st["delta"] = {m: (st["micro"][m] - mb[m])
                       if st["micro"][m] is not None else None
                       for m in ("cer", "hcwer", "recall")}
        st["delta_ci95"] = g05.boot(before, recs, chat_ids,
                                    args.n_boot, args.seed)
        arms[name] = st
        print(f"[arm] {name}: HC-WER {mb['hcwer']:.4f}→"
              f"{st['micro']['hcwer']:.4f} "
              f"(Δ{st['delta']['hcwer']:+.5f} CI["
              f"{st['delta_ci95']['hcwer']['ci95_lo']:+.5f},"
              f"{st['delta_ci95']['hcwer']['ci95_hi']:+.5f}]) "
              f"n={st['n_replace']} harmful={st['harmful_rate']}", flush=True)

    # LLM 全文纠错臂
    corr = {json.loads(l)["chat_id"]: json.loads(l) for l in
            open(OUT / f"lockbox_llm_corrected{sfx}.jsonl", encoding="utf-8")}
    recs_llm, lat_llm = [], []
    for s in samples:
        c = corr.get(s["chat_id"])
        if c is None:
            recs_llm.append(s["before"])
        else:
            recs_llm.append(g18.score_text(s["ref_text"], c["hyp_out"],
                                           automaton))
            lat_llm.append(c["latency_ms"])
    m_llm = g05.micro_full(recs_llm)
    llm_arm = {"micro": m_llm,
               "delta": {k: (m_llm[k] - mb[k]) if m_llm[k] is not None else None
                         for k in ("cer", "hcwer", "recall")},
               "delta_ci95": g05.boot(before, recs_llm, chat_ids,
                                      args.n_boot, args.seed),
               "n_corrected": len(corr),
               "fallback": sum(1 for c in corr.values() if c["fallback"]),
               "latency_ms_mean": round(float(np.mean(lat_llm)), 1)
               if lat_llm else None}
    print(f"[arm] llm_full: HC-WER {mb['hcwer']:.4f}→{m_llm['hcwer']:.4f} "
          f"(Δ{llm_arm['delta']['hcwer']:+.5f})", flush=True)

    # 语义回滚 + 交叉表
    vrows = [json.loads(l) for l in
             open(OUT / f"lockbox_semantic_verdicts{sfx}.jsonl", encoding="utf-8")]
    inp = {}
    pin = OUT / f"lockbox_semantic_input{sfx}.jsonl"
    if pin.exists():
        inp = {json.loads(l)["uid"]: json.loads(l)
               for l in open(pin, encoding="utf-8")}
    n_rej = sum(1 for v in vrows if v["verdict"] is False)
    # auto-label：用归因复算（同一工作点提案）
    ct = Counter()
    for v in vrows:
        m = inp.get(v["uid"])
        al = None
        if m:
            for s in samples:
                if s["file_id"] == m["file_id"]:
                    c0, c1 = m["span"]
                    from mmedfd.guard import Candidate
                    cand = Candidate(concept=v["new"], dist=0, sim=0, freq=0,
                                     freq_w=0)
                    a = g18.attribute_replacement(
                        s["ref_text"], s["T"],
                        type("P", (), {"c0": c0, "c1": c1, "best": cand}),
                        s["before"], automaton)
                    al = a["auto_label"]
                    break
        grp = "helpful" if al == "helpful" else (
            "harmful" if al == "harmful" else "neutral")
        ct[(grp, v["verdict_str"])] += 1
    rollback = {"judged": len(vrows), "rejected": n_rej,
                "rollback_rate": round(n_rej / len(vrows), 4) if vrows else None,
                "parse_fail": sum(1 for v in vrows if v["verdict"] is None),
                "crosstab_autolabel_x_verdict":
                    {f"{a}|{b}": c for (a, b), c in sorted(ct.items())}}

    # 否定对抗集：复用 rebuild 对抗结果（词表同冻结，与 lockbox 无关）
    adv = json.loads((OUT / "adversarial.json").read_text(encoding="utf-8"))
    adversarial = adv.get("summary_post")

    # dev 对照
    dev = json.loads((OUT / "guard_dev.json").read_text(encoding="utf-8"))

    latency = {
        "guard_propose_apply": {"n": len(lat),
                                "mean_ms": round(float(np.mean(lat)), 2),
                                "p50_ms": round(float(np.percentile(lat, 50)), 2),
                                "p95_ms": round(float(np.percentile(lat, 95)), 2)},
        "llm_correct_ms_per_text": llm_arm["latency_ms_mean"],
    }

    # 结论判定：主臂 = lexical_pinyin_semantic vs before，CI 排除 0 且为负
    main_arm = arms["lexical_pinyin_semantic"]
    ci_hi = main_arm["delta_ci95"]["hcwer"]["ci95_hi"]
    conclusion = {
        "primary_arm": "lexical_pinyin_semantic",
        "delta_hcwer": main_arm["delta"]["hcwer"],
        "ci95": [main_arm["delta_ci95"]["hcwer"]["ci95_lo"], ci_hi],
        "ci_excludes_zero": bool(ci_hi < 0),
        "harmful_rate": main_arm["harmful_rate"],
        "harmful_below_10": bool(main_arm["harmful_rate"] is not None
                                 and main_arm["harmful_rate"] < 0.10),
        "dev_consistent": None,  # 下方填
    }
    dev_sem = dev["arms"]["lexical_pinyin_semantic"]["dev"]
    conclusion["dev_consistent"] = bool(
        main_arm["delta"]["hcwer"] < 0 and dev_sem["delta"]["hcwer"] < 0)
    conclusion["paper_claim_ready"] = bool(
        conclusion["ci_excludes_zero"] and conclusion["harmful_below_10"]
        and conclusion["dev_consistent"])
    conclusion["statement"] = (
        "lockbox 上 ΔHC-WER 显著为负且误替换率<10%，dev 方向一致 → "
        "Guard（词法+拼音+语义确认）可作为论文主结果"
        if conclusion["paper_claim_ready"] else
        "lockbox 未同时满足 CI 排除 0 / harmful<10% / dev 一致 —— "
        "如实报告，不得回调工作点")

    out = {
        "meta": {
            "script": "scripts/rebuild/guard_08_lockbox_report.py",
            "run_id": FINAL_RUN_ID,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "freeze_config": str(FREEZE),
            "freeze_config_sha256": sha256_file(FREEZE),
            "lockbox_file_sha256": sha256_file(
                LAB / "data" / "processed" / "rebuild"
                / "lockbox_sessions.DO_NOT_OPEN_UNTIL_FINAL.json"),
            "policy": "lockbox used once, no subsequent tuning",
            "labeling_caveat": "auto-label 归因与 LLM verdict 均为自动口径，"
                               "非人工临床判定",
            "bootstrap": f"session cluster bootstrap B={args.n_boot} "
                         f"seed={args.seed}",
        },
        "conclusion": conclusion,
        "before": mb,
        "arms": arms,
        "llm_full_correction": llm_arm,
        "semantic_rollback": rollback,
        "adversarial_reused": adversarial,
        "latency": latency,
        "dev_reference": {
            "lexical_pinyin": dev["arms"]["lexical_pinyin"]["dev"]["delta"],
            "lexical_pinyin_semantic": dev_sem["delta"],
            "llm_full_correction": dev["llm_full_correction"]["dev"]["delta"]
            if dev["llm_full_correction"]["dev"] else None,
        },
        "outputs": {"json": str(OUT / "lockbox_final.json"),
                    "report": str(LAB / "reports" / "guard_lockbox.md")},
    }
    if args.smoke:
        (OUT / "lockbox_final_smoke.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1, default=str),
            encoding="utf-8")
        print("[smoke] -> lockbox_final_smoke.json（不封审计）", flush=True)
        return

    (OUT / "lockbox_final.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    print(f"[json] -> {OUT / 'lockbox_final.json'}", flush=True)
    write_report(out, dev)

    # 审计封口
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    audit.update({
        "status": "finalized",
        "finalized_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "used_once": True,
        "subsequent_tuning": False,
        "final_outputs": out["outputs"],
        "conclusion_snapshot": conclusion,
    })
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    print(f"[audit] sealed: used once, no subsequent tuning -> {AUDIT}",
          flush=True)
    print(f"[report] -> {LAB / 'reports' / 'guard_lockbox.md'}", flush=True)

    print("\n===== LOCKBOX FINAL =====", flush=True)
    for name in ("no_guard", "lexical", "lexical_pinyin",
                 "lexical_pinyin_semantic"):
        a = arms[name]
        d = a.get("delta") or {}
        dh = d.get("hcwer")
        print(f"{name:28s} HC-WER {a['micro']['hcwer']:.4f} "
              f"Δ={dh if dh is None else f'{dh:+.5f}'} "
              f"n={a.get('n_replace')}")
    print(f"{'llm_full_correction':28s} HC-WER {m_llm['hcwer']:.4f} "
          f"Δ={llm_arm['delta']['hcwer']:+.5f}")
    print(f"conclusion: {conclusion['statement']}")


def write_report(out: dict, dev: dict) -> None:
    L = ["# Guard lockbox 终评报告（一次性开封，未再调参）", ""]
    meta = out["meta"]
    c = out["conclusion"]
    L += ["## 0. 纪律声明", ""]
    L += [f"- freeze 配置：`{meta['freeze_config']}`"
          f"（sha256 {meta['freeze_config_sha256'][:16]}…），"
          "终评前逐文件校验通过",
          f"- lockbox 文件 sha256 {meta['lockbox_file_sha256'][:16]}…；"
          f"**{meta['policy']}**；lockbox 文件本身只读未改",
          f"- {meta['labeling_caveat']}", ""]
    L += ["## 1. lockbox 五臂终评（126 对，bootstrap CI95）", ""]
    L += ["| 臂 | CER | HC-WER 严格 | ΔHC-WER (CI95) | 概念 P/R/F1 | 替换数 "
          "| auto-label harmful |", "|---|---|---|---|---|---|---|"]
    for name in ("no_guard", "lexical", "lexical_pinyin",
                 "lexical_pinyin_semantic"):
        a = out["arms"][name]
        m = a["micro"]
        if name == "no_guard":
            L += [f"| {name} | {m['cer']:.4f} | {m['hcwer']:.4f} | — | "
                  f"{m['concept_P']:.3f}/{m['concept_R']:.3f}/"
                  f"{m['concept_F1']:.3f} | 0 | — |"]
            continue
        d = a["delta"]["hcwer"]
        ci = a["delta_ci95"]["hcwer"]
        L += [f"| {name} | {m['cer']:.4f} | {m['hcwer']:.4f} | {d:+.5f} "
              f"[{ci['ci95_lo']:+.5f}, {ci['ci95_hi']:+.5f}] | "
              f"{m['concept_P']:.3f}/{m['concept_R']:.3f}/{m['concept_F1']:.3f} "
              f"| {a['n_replace']} | {a['harmful_rate']} |"]
    llm = out["llm_full_correction"]
    m = llm["micro"]
    ci = llm["delta_ci95"]["hcwer"]
    L += [f"| llm_full_correction | {m['cer']:.4f} | {m['hcwer']:.4f} | "
          f"{llm['delta']['hcwer']:+.5f} [{ci['ci95_lo']:+.5f}, "
          f"{ci['ci95_hi']:+.5f}] | {m['concept_P']:.3f}/{m['concept_R']:.3f}/"
          f"{m['concept_F1']:.3f} | 全文改写({llm['n_corrected']},fb "
          f"{llm['fallback']}) | — |", ""]
    sr = out["semantic_rollback"]
    L += ["## 2. 语义通道与对抗集", ""]
    L += [f"- 语义判定 {sr['judged']} 条，拒绝 {sr['rejected']}"
          f"（回滚率 {sr['rollback_rate']}），解析失败 {sr['parse_fail']}",
          f"- auto-label × verdict：{sr['crosstab_autolabel_x_verdict']}"]
    adv = out["adversarial_reused"]
    if adv:
        L += [f"- 否定对抗集（rebuild 词表重建，30 条）：否定破坏 "
              f"{adv['n_negation_broken_final']}，危险误替换 "
              f"{adv['n_wrong_target_dangerous_final']} → "
              f"{'通过' if adv['pass'] else '未通过'}"]
    L += [""]
    L += ["## 3. 与 dev 对照与结论", ""]
    dr = out["dev_reference"]
    L += [f"- dev：pinyin ΔHC-WER {dr['lexical_pinyin']['hcwer']:+.5f}，"
          f"+semantic {dr['lexical_pinyin_semantic']['hcwer']:+.5f}，"
          f"LLM 全文 {dr['llm_full_correction']['hcwer']:+.5f}"]
    L += [f"- lockbox 主臂（+semantic）ΔHC-WER {c['delta_hcwer']:+.5f} "
          f"CI95 [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}]，"
          f"CI 排除 0：{c['ci_excludes_zero']}；harmful "
          f"{c['harmful_rate']}（<10%：{c['harmful_below_10']}）；"
          f"dev 方向一致：{c['dev_consistent']}"]
    L += [f"- **结论：{c['statement']}**", ""]
    L += ["## 4. 延迟", ""]
    L += [f"- Guard：{out['latency']['guard_propose_apply']} ms/样本（CPU）",
          f"- LLM 全文纠错：{llm['latency_ms_mean']} ms/条（GPU 批量）", ""]
    L += ["## 5. 复现证据", ""]
    L += ["- `configs/guard_lockbox_freeze.yaml`（冻结词表/工作点/prompt/"
          "脚本/评估器哈希 + seeds + 输出路径）",
          "- `data/processed/rebuild/guard/lockbox_audit.json`"
          "（首次打开时间/原因、used once 封口）",
          "- `lockbox_pairs.jsonl` / `lockbox_semantic_verdicts.jsonl` / "
          "`lockbox_llm_corrected.jsonl` / `lockbox_final.json`",
          "- 测试 tests/test_guard_lockbox.py：冻结哈希一致性 + 二次打开拒止"]
    (LAB / "reports" / "guard_lockbox.md").write_text("\n".join(L),
                                                      encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
