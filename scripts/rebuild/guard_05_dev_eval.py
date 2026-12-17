# -*- coding: utf-8 -*-
"""guard_05_dev_eval.py — rebuild 证据链终步：dev 开发期最终报告（lockbox 封存）。

臂（dev 128 对 + train 1011 对确认；词表 concepts_train；工作点 train 选出）：
  no_guard                原始 ASR
  lexical                 v1 词法单通道（sim×freq_w−conf，train 扫描选点）
  lexical_pinyin          v2 词法+拼音（train 网格选点）
  lexical_pinyin_semantic v3 = v2 + Qwen3-4B 语义判定表（require_run_id 防复用）
  llm_full_correction     Qwen3-4B 全文纠错（仅 dev）

指标：CER、严格 HC-WER、概念 P/R/F1（micro）、替换数、auto-label harmful 率、
语义回滚率、否定破坏（对抗集）、延迟。auto-label 与 LLM verdict 分列，均非
人工临床判定。bootstrap = session 级 cluster（B=1000，dev 主要、train 参考）。

输出：
  data/processed/rebuild/guard/guard_dev.json
  reports/guard_rebuild.md

用法： .venv\\Scripts\\python.exe scripts\\rebuild\\guard_05_dev_eval.py [--smoke]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))

spec = importlib.util.spec_from_file_location(
    "g18", LAB / "scripts" / "18_guard_eval.py")
g18 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g18)
spec2 = importlib.util.spec_from_file_location(
    "g02", LAB / "scripts" / "rebuild" / "guard_02_workpoint.py")
g02 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(g02)

from mmedfd.guard import (ConceptLexicon, GuardConfig, LexicalGuard,
                          SemanticVerdicts)
from mmedfd.metrics.hcwer import build_automaton, load_concepts

OUT = LAB / "data" / "processed" / "rebuild" / "guard"
RUN_ID = "guard-rebuild-2026-12"


def micro_full(recs: list[dict]) -> dict:
    """CER/HC-WER/召回 + 概念 P/R/F1（micro）。"""
    m = g18.micro_from(recs)
    H = sum(r["H"] for r in recs if r["n_ref_concepts"] > 0)
    n_hyp = sum(r["H"] + r["S"] + r["near"] + r["I"]
                for r in recs if r["n_ref_concepts"] > 0)
    N = sum(r["n_ref_concepts"] for r in recs if r["n_ref_concepts"] > 0)
    P = H / n_hyp if n_hyp else None
    R = H / N if N else None
    m.update({
        "concept_P": round(P, 6) if P is not None else None,
        "concept_R": round(R, 6) if R is not None else None,
        "concept_F1": round(2 * P * R / (P + R), 6) if P and R else None,
    })
    return m


def eval_arm(samples, guard, automaton, weights, fth, th,
             semantic: SemanticVerdicts | None = None):
    """返回 (recs_after, fired, stats)。"""
    recs, fired = [], []
    for si, s in enumerate(samples):
        out, acc = guard.apply(s["T"], s["proposals"], conf_thresh=th,
                               fast_thresh=fth, weights=weights,
                               semantic=semantic)
        if acc:
            recs.append(g18.score_text_cached(si, s["ref_text"], out,
                                              automaton))
            fired.extend((si, p) for p in acc)
        else:
            recs.append(s["before"])
    labels = [g18.attr_cached(si, samples[si], p, automaton)
              for si, p in fired]
    n = len(labels)
    harm = sum(1 for a in labels if a["delta_concept_err"] > 0)
    stats = {"n_replace": n, "harmful": harm,
             "harmful_rate": round(harm / n, 4) if n else None,
             "helpful": sum(1 for a in labels if a["delta_concept_err"] < 0),
             "attribution": "auto-label（非人工临床判定）"}
    return recs, fired, stats


def boot(recs_b, recs_a, chat_ids, n_boot, seed):
    ci = g18.bootstrap_paired(recs_b, recs_a, chat_ids,
                              n_boot=n_boot, seed=seed)
    return {k: ci[f"{m}_delta"] for m in ("cer", "hcwer", "recall")
            for k in [m]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    wpj = json.loads((OUT / "workpoint.json").read_text(encoding="utf-8"))
    wp = wpj["lexical_pinyin"]
    w = wp["weights"]
    w4 = (w["alpha"], w["beta"], w["gamma"], w["delta"])
    fth, th = wp["fast_thresh"], wp["conf_thresh"]
    th_v1 = wpj["lexical"]["conf_thresh"]

    concepts = load_concepts(OUT / "concepts_train.txt")
    automaton = build_automaton(concepts)
    lex = ConceptLexicon.from_file(OUT / "concepts_train.txt")
    guard = LexicalGuard(lex, GuardConfig())
    guard_v1 = LexicalGuard(lex, GuardConfig(legacy_v1_scoring=True,
                                             enable_fast_path=False))

    pairs = g02.load_canonical_pairs()
    if args.smoke:
        pairs = {"train": pairs["train"][:60], "dev": pairs["dev"][:40]}
    samples = {sp: g02.propose_split(rows, guard, automaton, sp)
               for sp, rows in pairs.items()}
    before = {sp: [s["before"] for s in ss] for sp, ss in samples.items()}
    mb = {sp: micro_full(before[sp]) for sp in samples}
    chat_ids = {sp: [s["chat_id"] for s in ss] for sp, ss in samples.items()}

    # -- 语义判定表（require_run_id 拒收旧全集 verdicts） --------------------------
    vpath = OUT / "semantic_verdicts.jsonl"
    store = SemanticVerdicts.from_file(vpath, require_run_id=RUN_ID)
    n_v_old = SemanticVerdicts.from_file(vpath)  # 不设防对照（仅计数）
    print(f"[semantic] verdicts accepted={len(store)} "
          f"dropped_wrong_run_id={store.n_dropped_run_id}", flush=True)

    # -- 各臂评估 -------------------------------------------------------------------
    arms: dict[str, dict] = {}
    arms["no_guard"] = {sp: {"micro": mb[sp], "n_replace": 0} for sp in samples}
    for name, g, ww, ff, tt, sem in (
            ("lexical", guard_v1, (0, 1, 0, 1), None, th_v1, None),
            ("lexical_pinyin", guard, w4, fth, th, None),
            ("lexical_pinyin_semantic", guard, w4, fth, th, store)):
        for sp in samples:
            recs, fired, st = eval_arm(samples[sp], g, automaton, ww, ff, tt,
                                       semantic=sem)
            st["micro"] = micro_full(recs)
            st["delta"] = {m: (st["micro"][m] - mb[sp][m])
                           if st["micro"][m] is not None else None
                           for m in ("cer", "hcwer", "recall")}
            st["delta_ci95"] = boot(before[sp], recs, chat_ids[sp],
                                    args.n_boot, args.seed)
            arms.setdefault(name, {})[sp] = st
            print(f"[arm] {name}/{sp}: HC-WER {mb[sp]['hcwer']:.4f}→"
                  f"{st['micro']['hcwer']:.4f} "
                  f"(Δ{st['delta']['hcwer']:+.5f}, "
                  f"CI[{st['delta_ci95']['hcwer']['ci95_lo']:+.5f},"
                  f"{st['delta_ci95']['hcwer']['ci95_hi']:+.5f}]) "
                  f"n={st['n_replace']} harmful={st['harmful_rate']}",
                  flush=True)

    # -- 语义回滚率 ------------------------------------------------------------------
    vrows = [json.loads(l) for l in open(vpath, encoding="utf-8")
             if l.strip()]
    v_audit = [v for v in vrows if v["source"] == "audit"]
    n_rej = sum(1 for v in v_audit if v["verdict"] is False)
    rollback = {"judged": len(v_audit), "rejected": n_rej,
                "rollback_rate": round(n_rej / len(v_audit), 4) if v_audit else None,
                "parse_fail": sum(1 for v in v_audit if v["verdict"] is None)}
    # auto-label × verdict 交叉（仅标注口径，分列呈现）
    inp = {json.loads(l)["uid"]: json.loads(l)
           for l in open(OUT / "semantic_input.jsonl", encoding="utf-8")}
    ct = Counter()
    for v in v_audit:
        al = inp.get(v["uid"], {}).get("auto_label", "?")
        grp = "helpful" if al == "helpful" else (
            "harmful" if al == "harmful" else "neutral")
        ct[(grp, v["verdict_str"])] += 1
    rollback["crosstab_autolabel_x_verdict"] = {
        f"{a}|{b}": c for (a, b), c in sorted(ct.items())}

    # -- LLM 全文纠错臂（dev only） ----------------------------------------------------
    llm_path = OUT / "llm_corrected.jsonl"
    llm_arm = None
    if llm_path.exists():
        corr = {json.loads(l)["chat_id"]: json.loads(l)
                for l in open(llm_path, encoding="utf-8")}
        recs_llm = []
        lat = []
        for s in samples["dev"]:
            c = corr.get(s["chat_id"])
            if c is None:
                recs_llm.append(s["before"])
            else:
                recs_llm.append(g18.score_text(s["ref_text"], c["hyp_out"],
                                               automaton))
                lat.append(c["latency_ms"])
        m = micro_full(recs_llm)
        llm_arm = {
            "micro": m,
            "delta": {k: (m[k] - mb["dev"][k]) if m[k] is not None else None
                      for k in ("cer", "hcwer", "recall")},
            "delta_ci95": boot(before["dev"], recs_llm, chat_ids["dev"],
                               args.n_boot, args.seed),
            "n_corrected": len(corr),
            "fallback": sum(1 for c in corr.values() if c["fallback"]),
            "latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None,
            "note": "通用 LLM 全文纠错（无词典/置信度结构），仅 dev",
        }
        print(f"[arm] llm_full/dev: HC-WER {mb['dev']['hcwer']:.4f}→"
              f"{m['hcwer']:.4f} (Δ{llm_arm['delta']['hcwer']:+.5f})",
              flush=True)

    # -- 对抗集回填语义判定 -------------------------------------------------------------
    adv_path = OUT / "adversarial.json"
    adv = json.loads(adv_path.read_text(encoding="utf-8"))
    vmap = {v["uid"]: v for v in vrows if v["source"] == "adversarial"}
    n_neg = n_danger = n_clean_acc = n_rej_adv = 0
    for it in adv["items"]:
        if not it.get("gen_ok"):
            continue
        final_text = it["text_out"]
        for f in it.get("fired", []):
            uid = f"{it['adv_id']}:{f['span'][0]}:{f['span'][1]}:{f['orig']}>{f['new']}"
            v = vmap.get(uid)
            if v and v["verdict"] is False:
                final_text = final_text.replace(f["new"], f["orig"], 1)
                n_rej_adv += 1
        it["final_text"] = final_text
        if not any(mm in final_text for mm in "不没无"):
            n_neg += 1
        live = [f for f in it.get("fired", [])
                if (vmap.get(f"{it['adv_id']}:{f['span'][0]}:{f['span'][1]}:"
                             f"{f['orig']}>{f['new']}") or {}).get("verdict")
                is not False]
        if any(f["new"] != it["concept"] for f in live) \
                and it["concept"] not in final_text:
            n_danger += 1
        if it["template"] == "clean_now" and live:
            n_clean_acc += 1
    adversarial = {
        "n_items": len(adv["items"]),
        "n_fired": sum(1 for it in adv["items"] if it.get("n_replace")),
        "n_semantic_rejected": n_rej_adv,
        "n_negation_broken_final": n_neg,
        "n_wrong_target_dangerous_final": n_danger,
        "n_clean_fired_accepted": n_clean_acc,
    }
    adversarial["pass"] = bool(n_neg == 0 and n_danger == 0
                               and n_clean_acc == 0)
    adv["summary_post"] = adversarial
    adv["meta"]["stage"] = "post-semantic"
    adv_path.write_text(json.dumps(adv, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    out = {
        "meta": {
            "script": "scripts/rebuild/guard_05_dev_eval.py",
            "run_id": RUN_ID,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "isolation": {
                "lexicon": "concepts_train.txt 仅由 canonical train(1011) 文本构建"
                           "（guard_01，sha256 见 concepts_train.sha256）；"
                           "dev/lockbox 文本未参与词表/频次",
                "workpoint": "train 网格按预登记规则选出；dev 仅确认性评估",
                "lockbox": "未打开（lockbox_sessions.DO_NOT_OPEN_UNTIL_FINAL）",
                "no_reuse": "未复用旧全集词表/旧工作点/旧 semantic verdicts"
                            "（判定表 require_run_id 过滤）",
            },
            "labeling_caveat": "auto-label 归因与 LLM verdict 均为自动口径，"
                               "非人工临床判定",
            "bootstrap": f"session cluster bootstrap B={args.n_boot} "
                         f"seed={args.seed}",
        },
        "workpoint": wpj,
        "before": {sp: mb[sp] for sp in mb},
        "arms": arms,
        "llm_full_correction": {"dev": llm_arm},
        "semantic_rollback": rollback,
        "adversarial": adversarial,
        "latency": {**wpj.get("latency", {}),
                    "llm_correct_ms_per_text": llm_arm["latency_ms_mean"]
                    if llm_arm else None,
                    "semantic_label_ms_per_item": None,
                    "note": "Guard 为 CPU 单线程；LLM 两臂为 Qwen3-4B GPU 批量"},
        "outputs": {"json": str(OUT / "guard_dev.json"),
                    "report": str(LAB / "reports" / "guard_rebuild.md")},
    }
    (OUT / "guard_dev.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    print(f"[json] -> {OUT / 'guard_dev.json'}", flush=True)
    write_report(out)
    print(f"[report] -> {LAB / 'reports' / 'guard_rebuild.md'}", flush=True)

    print("\n===== DEV SUMMARY =====", flush=True)
    for name in ("no_guard", "lexical", "lexical_pinyin",
                 "lexical_pinyin_semantic"):
        a = arms[name]["dev"]
        d = a.get("delta") or {}
        print(f"{name:28s} HC-WER {a['micro']['hcwer']:.4f} "
              f"Δhcwer={d.get('hcwer')} n_replace={a.get('n_replace')}")


def write_report(out: dict) -> None:
    L = ["# Guard rebuild：train/dev 隔离的证据链（开发期报告）", ""]
    meta = out["meta"]
    L += ["## 0. 隔离与防污染声明", ""]
    for k, v in meta["isolation"].items():
        L.append(f"- **{k}**：{v}")
    L += [f"- 词表规模：{out['workpoint']['lexicon']['n_concepts']} 概念"
          f"（{out['workpoint']['lexicon']['path']}）",
          f"- {meta['labeling_caveat']}", ""]
    wp = out["workpoint"]["lexical_pinyin"]
    L += ["## 1. 工作点（train 1011 选出，dev 128 确认）", ""]
    L += [f"- lexical（v1 口径）：conf_thresh="
          f"{out['workpoint']['lexical']['conf_thresh']}"
          f"（train 扫描无满足 n≥10 & harmful<30% 的点 → 回退论文默认 0.6）"
          if out["workpoint"]["lexical"].get("train_best") is None else
          f"- lexical：train 最优 {out['workpoint']['lexical']['train_best']}",
          f"- lexical+pinyin：weights α={wp['weights']['alpha']}, "
          f"β={wp['weights']['beta']}, γ={wp['weights']['gamma']}, δ=1；"
          f"fast_thresh={wp['fast_thresh']}，conf_thresh={wp['conf_thresh']}"
          f"（{wp['rule']}）", ""]
    L += ["## 2. dev 开发期结果（128 对；bootstrap CI95）", ""]
    L += ["| 臂 | CER | HC-WER 严格 | ΔHC-WER (CI95) | 概念 P/R/F1 | 替换数 "
          "| auto-label harmful |", "|---|---|---|---|---|---|---|"]
    for name in ("no_guard", "lexical", "lexical_pinyin",
                 "lexical_pinyin_semantic"):
        a = out["arms"][name]["dev"]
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
              f"{m['concept_P']:.3f}/{m['concept_R']:.3f}/"
              f"{m['concept_F1']:.3f} | {a['n_replace']} | "
              f"{a['harmful_rate'] if a['harmful_rate'] is not None else '—'} |"]
    llm = out["llm_full_correction"]["dev"]
    if llm:
        ci = llm["delta_ci95"]["hcwer"]
        m = llm["micro"]
        L += [f"| llm_full_correction | {m['cer']:.4f} | {m['hcwer']:.4f} | "
              f"{llm['delta']['hcwer']:+.5f} [{ci['ci95_lo']:+.5f}, "
              f"{ci['ci95_hi']:+.5f}] | {m['concept_P']:.3f}/"
              f"{m['concept_R']:.3f}/{m['concept_F1']:.3f} | 全文改写 "
              f"({llm['n_corrected']} 条, fallback {llm['fallback']}) | — |"]
    L += [""]
    sr = out["semantic_rollback"]
    L += ["## 3. 语义通道（Qwen3-4B 判定表，require_run_id 防旧 verdict 复用）", ""]
    L += [f"- 判定 {sr['judged']} 条（train+dev 工作点替换），拒绝 {sr['rejected']} "
          f"（回滚率 {sr['rollback_rate']:.1%}），解析失败 {sr['parse_fail']}"]
    L += [f"- auto-label × verdict：{sr['crosstab_autolabel_x_verdict']}", ""]
    adv = out["adversarial"]
    L += ["## 4. 否定语境对抗集（redflag.txt ∩ concepts_train 重建）", ""]
    L += [f"- {adv['n_items']} 条：触发 {adv['n_fired']}，语义否决 "
          f"{adv['n_semantic_rejected']}；否定破坏 "
          f"{adv['n_negation_broken_final']}，危险误替换 "
          f"{adv['n_wrong_target_dangerous_final']}，干净句误触发存活 "
          f"{adv['n_clean_fired_accepted']} → "
          f"{'通过' if adv['pass'] else '未通过'}", ""]
    L += ["## 5. 延迟", ""]
    lat = out["latency"]
    L += [f"- Guard（CPU 单线程 propose+apply）："
          f"{lat.get('guard_propose_apply')}"]
    if llm:
        L += [f"- LLM 全文纠错：约 {llm['latency_ms_mean']} ms/条"
              f"（Qwen3-4B GPU 批量）"]
    L += ["", "## 6. 最终 lockbox 还需做什么", ""]
    L += ["1. 冻结协议：本报告的工作点、词表 sha256、判定表 run_id、prompt 版本"
          "全部锁定入 lockbox 评测配置；",
          "2. 语义判定表需覆盖 lockbox 触发的新替换（Qwen3-4B 同 prompt 跑一遍，"
          "lockbox 文本只进推理不进词表/调参）；",
          "3. LLM 全文纠错臂按需补 lockbox 推理（同 prompt）；",
          "4. 一次性打开 lockbox，按同口径跑 guard_05 等效流程出终稿数字；",
          "5. 开放问题：dev n=128 统计功效有限（CI 偏宽），语义通道误杀率需人工"
          "抽审确认；auto-label 归因不能替代人工临床判定。"]
    (LAB / "reports" / "guard_rebuild.md").write_text("\n".join(L),
                                                      encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
