# -*- coding: utf-8 -*-
"""noise_06_eval.py — Guard 真实环境噪声压力测试终评（venv）。

条件：clean（=lockbox 原转写，126/126 漂移校验一致）+ snr15/10/5
（DEMAND 真实办公楼走廊/食堂录音混合，冻结协议，SNR 预先固定未按结果调整）。
臂：no_guard / lexical+pinyin / +semantic(Qwen) / +semantic(InternLM 可选)。
指标：CER、HC-WER 严格、概念 P/R/F1、替换数、auto-label harmful、
否定破坏（P2 规则）、bootstrap CI（session cluster, B=1000, seed=42）。
负面结果原样保留；lockbox 仅 post-hoc sensitivity，未据结果改 SNR/模型/阈值。

P2 错误类型学（规则口径，小样本只报计数）：
  语音形式：homophone_full(py_sim=1.0) / near(0.5≤py<1.0) / other(<0.5)
  语义风险：negation_flip（span 前 4 字内含否定标记 不/没/无/未 且 LLM 拒绝）
            redflag_change（new ∈ redflag.txt 且 LLM 拒绝）
            none
输出：
  data/processed/rebuild/guard/noise_stress.json
  reports/guard_noise_stress.md
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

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
from mmedfd.metrics.hcwer import build_automaton, load_concepts, norm_text

OUT = LAB / "data" / "processed" / "rebuild" / "guard"
RUN_QWEN = "guard-noise-stress-2026-12"
RUN_ILM = "cross-family-noise-v1"
CONDS = ["clean", "snr15", "snr10", "snr5"]
NEG_MARKERS = "不没无未"


def load_redflag() -> set[str]:
    out = set()
    with open(LAB / "data" / "lexicon" / "redflag.txt", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w and not w.startswith("#"):
                out.add(norm_text(w))
    return out


def main() -> None:
    concepts = load_concepts(OUT / "concepts_train.txt")
    automaton = build_automaton(concepts)
    lex = ConceptLexicon.from_file(OUT / "concepts_train.txt")
    guard = LexicalGuard(lex, GuardConfig())
    wpf = json.loads((OUT / "workpoint.json").read_text(encoding="utf-8"))[
        "lexical_pinyin"]
    w = wpf["weights"]
    w4 = (w["alpha"], w["beta"], w["gamma"], w["delta"])
    fth, th = wpf["fast_thresh"], wpf["conf_thresh"]
    redflag = load_redflag()

    store_q = SemanticVerdicts.from_file(OUT / "noise_semantic_verdicts.jsonl",
                                         require_run_id=RUN_QWEN)
    ilm_path = OUT / "noise_ilm_verdicts.jsonl"
    store_i = (SemanticVerdicts.from_file(ilm_path, require_run_id=RUN_ILM)
               if ilm_path.exists() else None)
    vq = {json.loads(l)["uid"]: json.loads(l)
          for l in open(OUT / "noise_semantic_verdicts.jsonl", encoding="utf-8")}

    rows = [json.loads(l) for l in
            open(OUT / "lockbox_pairs.jsonl", encoding="utf-8")]

    conditions: dict[str, dict] = {}
    for cond in CONDS:
        samples = []
        for r in rows:
            j = json.loads((OUT / "noise_align" / cond
                            / f"{r['file_id']}.json").read_text(encoding="utf-8"))
            T, props, _ = guard.propose(j["text"], j["words"])
            base = g18.score_text(r["ref_text"], T, automaton)
            samples.append({"chat_id": r["chat_id"], "ref_text": r["ref_text"],
                            "T": T, "proposals": props, "before": base})
        before = [s["before"] for s in samples]
        mb = g05.micro_full(before)
        chat_ids = [s["chat_id"] for s in samples]
        arms: dict[str, dict] = {"no_guard": {"micro": mb, "n_replace": 0}}

        for name, store in (("lexical_pinyin", None),
                            ("lexical_pinyin_semantic", store_q),
                            ("lexical_pinyin_semantic_ilm", store_i)):
            if name.endswith("_ilm") and store is None:
                continue
            recs, fired = [], []
            for si, s in enumerate(samples):
                out_t, acc = guard.apply(s["T"], s["proposals"], conf_thresh=th,
                                         fast_thresh=fth, weights=w4,
                                         semantic=store)
                if acc:
                    recs.append(g18.score_text_cached(si, s["ref_text"], out_t,
                                                      automaton))
                    fired.extend((si, p) for p in acc)
                else:
                    recs.append(s["before"])
            ma = g05.micro_full(recs)
            labels = [g18.attr_cached(si, samples[si], p, automaton)
                      for si, p in fired]
            n = len(labels)
            harm = sum(1 for a in labels if a["delta_concept_err"] > 0)
            # 否定破坏：存活替换中 span 前 4 字含否定标记且 auto-label=harmful
            breach = 0
            for si, p in fired:
                s = samples[si]
                pre = s["T"][max(0, p.c0 - 4):p.c0]
                a = g18.attr_cached(si, s, p, automaton)
                if any(m in pre for m in NEG_MARKERS) \
                        and a["delta_concept_err"] > 0:
                    breach += 1
            st = {"micro": ma,
                  "delta": {m: (ma[m] - mb[m]) if ma[m] is not None else None
                            for m in ("cer", "hcwer", "recall")},
                  "delta_ci95": g05.boot(before, recs, chat_ids, 1000, 42),
                  "n_replace": n, "harmful": harm,
                  "harmful_rate": round(harm / n, 4) if n else None,
                  "helpful": sum(1 for a in labels if a["delta_concept_err"] < 0),
                  "negation_breach": breach}
            arms[name] = st
        conditions[cond] = {
            "before": mb, "arms": arms,
            "n_fired_pre_semantic": None,  # 由 input 统计回填
        }

    # P2 类型学：对每条件全部触发替换（pre-semantic，input jsonl 为准）
    inp = [json.loads(l) for l in
           open(OUT / "noise_semantic_input.jsonl", encoding="utf-8")]
    type_by_cond = {}
    for cond in CONDS:
        items = [r for r in inp if r["condition"] == cond]
        cnt = Counter()
        for r in items:
            ps = r.get("py_sim") or 0.0
            form = ("homophone_full" if ps >= 1.0
                    else "homophone_near" if ps >= 0.5 else "other")
            v = vq.get(r["uid"])
            rejected = v is not None and v["verdict"] is False
            ctx = r["context"]
            k = ctx.find(r["orig"])
            pre = ctx[max(0, k - 4):k] if k >= 0 else ""
            neg = any(m in pre for m in NEG_MARKERS)
            if neg and rejected:
                risk = "negation_flip"
            elif r["new"] in redflag and rejected:
                risk = "redflag_change"
            else:
                risk = "none"
            cnt[(form, risk)] += 1
        conditions[cond]["n_fired_pre_semantic"] = len(items)
        conditions[cond]["p2_typology_counts"] = {
            f"{a}|{b}": c for (a, b), c in sorted(cnt.items())}

    # 语义回滚统计
    rb = {}
    for cond in CONDS:
        vs = [v for v in vq.values() if v["condition"] == cond]
        n_rej = sum(1 for v in vs if v["verdict"] is False)
        rb[cond] = {"judged": len(vs), "rejected": n_rej,
                    "rollback_rate": round(n_rej / len(vs), 4) if vs else None}
    ilm_note = None
    if ilm_path.exists():
        vi = [json.loads(l) for l in open(ilm_path, encoding="utf-8")]
        agree = {}
        for cond in CONDS:
            ps = [(vq.get(v["uid"], {}).get("verdict"), v["verdict"])
                  for v in vi if v["condition"] == cond
                  and vq.get(v["uid"], {}).get("verdict") is not None
                  and v["verdict"] is not None]
            agree[cond] = round(sum(1 for a, b in ps if a == b) / len(ps), 4) \
                if ps else None
        ilm_note = {"agreement_with_qwen_by_cond": agree}

    out = {
        "meta": {
            "script": "scripts/rebuild/noise_06_eval.py",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": "Guard 真实环境噪声压力测试（DEMAND 非医院环境录音，"
                       "15/10/5 dB 受控混合）——lockbox 仅 post-hoc sensitivity，"
                       "未据结果改 SNR/模型/阈值",
            "asr": "faster-whisper large-v3 fp16, zh, beam5, word_timestamps, "
                   "cond_on_prev=False, temp=0（与 lockbox 原评估一致；"
                   "clean 重跑 126/126 文本一致）",
            "noise": "configs/noise_sources_v1.yaml + noise_manifest.json"
                     "（CC BY-SA 3.0，署名保留；混合音频不再分发）",
            "claim_boundary": "只称『真实环境噪声（非医院）』；"
                              "不构成医院/临床声学验证",
            "bootstrap": "session cluster B=1000 seed=42",
            "caveat": "auto-label 与 LLM verdict 均为自动口径，非人工临床判定",
        },
        "drift_check": json.loads((OUT / "noise_drift.json")
                                  .read_text(encoding="utf-8")),
        "conditions": conditions,
        "semantic_rollback_by_cond": rb,
        "cross_family": ilm_note,
        "outputs": {"json": str(OUT / "noise_stress.json"),
                    "report": str(LAB / "reports" / "guard_noise_stress.md")},
    }
    (OUT / "noise_stress.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    print(f"[json] -> {OUT / 'noise_stress.json'}", flush=True)
    write_report(out)
    print(f"[report] -> {LAB / 'reports' / 'guard_noise_stress.md'}", flush=True)

    print("\n===== NOISE STRESS =====", flush=True)
    for cond in CONDS:
        c = conditions[cond]
        for name in ("no_guard", "lexical_pinyin", "lexical_pinyin_semantic"):
            a = c["arms"][name]
            d = a.get("delta") or {}
            dh = d.get("hcwer")
            print(f"{cond:6s} {name:28s} HC-WER {a['micro']['hcwer']:.4f} "
                  f"Δ={dh if dh is None else f'{dh:+.5f}'} "
                  f"n={a.get('n_replace')} harmful={a.get('harmful_rate')}",
                  flush=True)


def write_report(out: dict) -> None:
    L = ["# Guard 真实环境噪声压力测试（DEMAND 非医院环境录音）", ""]
    m = out["meta"]
    L += ["## 0. 许可与边界", ""]
    L += ["- 噪声源：DEMAND（zenodo.org/records/1227121）OHALLWAY（真实办公楼"
          "走廊）/ PCAFETER（真实办公楼食堂），CC BY-SA 3.0——署名保留于 "
          "noise_manifest.json；混合音频仅用于评估，不在本报告/附件中再分发",
          "- HAN（医院环境声）按审查**禁用**；本实验**只能称真实环境噪声"
          "（非医院）**，不构成医院/临床声学验证",
          "- ASR 假设：faster-whisper large-v3 fp16、zh、beam5、贪心、"
          "词级时间戳，与 lockbox 原评估逐参一致；clean 重跑 126/126 文本"
          "完全一致（漂移校验见 noise_drift.json）",
          "- SNR 15/10/5 dB 预先固定，未按结果调整；lockbox 仅 post-hoc "
          "sensitivity；auto-label/LLM verdict 为自动口径", ""]
    L += ["## 1. 逐条件数字（126 会话，bootstrap CI95）", ""]
    for cond in CONDS:
        c = out["conditions"][cond]
        L += [f"### {cond}（触发替换 pre-semantic {c['n_fired_pre_semantic']} 条）",
              "",
              "| 臂 | CER | HC-WER | ΔHC-WER (CI95) | 概念 P/R/F1 | 替换 "
              "| harmful | 否定破坏 |", "|---|---|---|---|---|---|---|---|"]
        for name in ("no_guard", "lexical_pinyin", "lexical_pinyin_semantic",
                     "lexical_pinyin_semantic_ilm"):
            a = c["arms"].get(name)
            if not a:
                continue
            mm = a["micro"]
            if name == "no_guard":
                L += [f"| {name} | {mm['cer']:.4f} | {mm['hcwer']:.4f} | — | "
                      f"{mm['concept_P']:.3f}/{mm['concept_R']:.3f}/"
                      f"{mm['concept_F1']:.3f} | 0 | — | — |"]
                continue
            d = a["delta"]["hcwer"]
            ci = a["delta_ci95"]["hcwer"]
            L += [f"| {name} | {mm['cer']:.4f} | {mm['hcwer']:.4f} | {d:+.5f} "
                  f"[{ci['ci95_lo']:+.5f}, {ci['ci95_hi']:+.5f}] | "
                  f"{mm['concept_P']:.3f}/{mm['concept_R']:.3f}/"
                  f"{mm['concept_F1']:.3f} | {a['n_replace']} | "
                  f"{a['harmful_rate']} | {a['negation_breach']} |"]
        rb = out["semantic_rollback_by_cond"][cond]
        L += [f"- 语义回滚（Qwen）：{rb['rejected']}/{rb['judged']}"
              f"（{rb['rollback_rate']}）", ""]
    L += ["## 2. P2 错误类型学（规则口径，小样本只报计数）", ""]
    L += ["| 条件 | 计数（语音形式\\|语义风险） |", "|---|---|"]
    for cond in CONDS:
        L += [f"| {cond} | {out['conditions'][cond]['p2_typology_counts']} |"]
    L += ["", "## 3. 跨家族验证器（可选敏感性）", ""]
    if out["cross_family"]:
        L += [f"- InternLM vs Qwen agreement："
              f"{out['cross_family']['agreement_with_qwen_by_cond']}"]
    else:
        L += ["- 未运行（可选臂）"]
    L += ["", "## 4. 结论与负面结果", ""]
    sem = [out["conditions"][c]["arms"]["lexical_pinyin_semantic"] for c in CONDS]
    sig = [c for c, a in zip(CONDS, sem)
           if a["delta_ci95"]["hcwer"]["ci95_hi"] < 0]
    L += [f"- ΔHC-WER 显著为负（CI 排除 0）的条件：{sig if sig else '无'}",
          "- 数值恶化的条件（若有）原样保留在上表；本实验不构成临床声学结论",
          "", "## 5. 复现", ""]
    L += ["```",
          ".venv/Scripts/python.exe scripts/rebuild/noise_01_fetch.py",
          ".venv/Scripts/python.exe scripts/rebuild/noise_02_mix.py --check",
          ".venv/Scripts/python.exe scripts/rebuild/noise_02_mix.py",
          "CUDA_VISIBLE_DEVICES=1 .venv/Scripts/python.exe scripts/rebuild/noise_03_asr.py",
          ".venv/Scripts/python.exe scripts/rebuild/noise_04_prep_label.py",
          "CUDA_VISIBLE_DEVICES=1 HF_HOME=data/cache conda/fdmva/python.exe "
          "scripts/rebuild/noise_05_label.py",
          ".venv/Scripts/python.exe scripts/rebuild/noise_06_eval.py",
          "```"]
    (LAB / "reports" / "guard_noise_stress.md").write_text(
        "\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
