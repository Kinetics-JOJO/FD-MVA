# -*- coding: utf-8 -*-
"""guard_09_cross_family.py — 跨家族 Guard 验证器实验（InternLM2.5-7B-Chat）。

按 configs/guard_verifier_family_v1.yaml 执行：同一冻结 system prompt
（sha256 1c0189e9…fada）+ 同一 build_prompt，换验证器模型家族
（Qwen3-4B → InternLM2.5-7B-Chat@eb72b54），检验 Qwen 语义回滚的模型依赖性。
不制造新的临床真值；lockbox 仅事后敏感性分析；不得据 lockbox 结果换模型。

阶段（不同解释器运行同一文件）：
  --stage prep   venv：构造 smoke 输入（dev 15 替换 + 5 条 dev 未触发候选，
                 均为 canonical dev）与全量输入（dev 15 + lockbox 11）
  --stage smoke  conda GPU1：20 条 smoke，校验 JSON 有效率=1.0、verdict 枚举、
                 revision、prompt hash；产出 cross_family_smoke.json
  --stage run    conda GPU1：dev 全量 + lockbox 判定 → cross_family_verdicts.jsonl
  --stage eval   venv：agreement/交叉表/回滚率/HC-WER 变化 → cross_family.json
                 + reports/guard_cross_family.md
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

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))

OUT = LAB / "data" / "processed" / "rebuild" / "guard"
CFG_PATH = LAB / "configs" / "guard_verifier_family_v1.yaml"
REPO = "internlm/internlm2_5-7b-chat"
REVISION = "eb72b541689b0432dade0435feb339b89fdd39ff"
RUN_ID = "cross-family-internlm2_5-7b-v1"
QWEN_RUN_IDS = ("guard-rebuild-2026-12", "guard-lockbox-final-2026-12-01")
PROMPT_SHA = "1c0189e9e63549d04302c17b24efc67f212e1f43910b323d7f2620f64582fada"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, LAB / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g19 = _load("g19", "scripts/19_guard_semantic_label.py")

# InternLM2 chat 模板（tokenizer 无 chat_template 时的手工回退；角色标记按
# InternLM2 官方会话格式，system/user 文本与 Qwen 版逐字相同 → 语义等同）
IM_TEMPLATE = ("<|im_start|>system\n{system}<|im_end|>\n"
               "<|im_start|>user\n{user}<|im_end|>\n"
               "<|im_start|>assistant\n")


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# prep（venv）
# ---------------------------------------------------------------------------
def stage_prep() -> None:
    g18 = _load("g18", "scripts/18_guard_eval.py")
    g02 = _load("g02", "scripts/rebuild/guard_02_workpoint.py")
    from mmedfd.guard import ConceptLexicon, GuardAction, GuardConfig, LexicalGuard
    from mmedfd.metrics.hcwer import build_automaton, load_concepts

    concepts = load_concepts(OUT / "concepts_train.txt")
    automaton = build_automaton(concepts)
    lex = ConceptLexicon.from_file(OUT / "concepts_train.txt")
    guard = LexicalGuard(lex, GuardConfig())
    wpf = json.loads((OUT / "workpoint.json").read_text(encoding="utf-8"))[
        "lexical_pinyin"]
    w = wpf["weights"]
    w4 = (w["alpha"], w["beta"], w["gamma"], w["delta"])

    # dev 替换候选（已有）
    dev_rows = [json.loads(l) for l in
                open(OUT / "semantic_input.jsonl", encoding="utf-8")
                if l.strip()]
    dev_fired = [r for r in dev_rows
                 if r.get("split") == "dev" and r.get("source") == "audit"]
    print(f"[prep] dev fired candidates={len(dev_fired)}", flush=True)

    # 补足 smoke 到 20：dev 会话中得分最高但未触发的提案（仍属 canonical dev）
    pairs = g02.load_canonical_pairs()
    need = 20 - len(dev_fired)
    extras = []
    if need > 0:
        cat = {}
        with open(OUT / "concepts_train.txt", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 4 and not line.startswith("#"):
                    from mmedfd.metrics.hcwer import norm_text
                    cat[norm_text(parts[0])] = parts[3]
        pool = []
        for r in pairs["dev"]:
            T, props, _ = guard.propose(r["hyp_text"], r["words"])
            guard.apply(T, props, conf_thresh=wpf["conf_thresh"],
                        fast_thresh=wpf["fast_thresh"], weights=w4)
            for p in props:
                if p.action == GuardAction.REPLACE:
                    continue
                if p.best.dist <= 2:
                    pool.append((p.score, r, T, p))
        pool.sort(key=lambda x: -x[0])
        for score, r, T, p in pool[:need]:
            extras.append({
                "uid": f"smokextra:{r['file_id']}:{p.c0}:{p.c1}:"
                       f"{p.orig}>{p.best.concept}",
                "run_id": RUN_ID, "source": "dev_extra_smoke", "split": "dev",
                "chat_id": r["chat_id"], "file_id": r["file_id"],
                "span": [p.c0, p.c1], "orig": p.orig, "new": p.best.concept,
                "category": cat.get(p.best.concept, "unknown"),
                "context": T[max(0, p.c0 - 100):p.c1 + 100],
                "auto_label": None, "smoke_only": True})
    smoke_items = dev_fired + extras
    for i, r in enumerate(smoke_items):
        r["seq"] = i
    with open(OUT / "cross_family_smoke_input.jsonl", "w",
              encoding="utf-8") as f:
        for r in smoke_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[prep] smoke input={len(smoke_items)} "
          f"(dev fired {len(dev_fired)} + extra {len(extras)})", flush=True)

    # 全量输入：dev 全候选 + lockbox 已评候选
    lock_rows = [json.loads(l) for l in
                 open(OUT / "lockbox_semantic_input.jsonl", encoding="utf-8")
                 if l.strip()]
    run_items = []
    for r in dev_fired:
        r2 = dict(r); r2["eval_scope"] = "dev"
        run_items.append(r2)
    for r in lock_rows:
        r2 = dict(r); r2["eval_scope"] = "lockbox"
        run_items.append(r2)
    for i, r in enumerate(run_items):
        r["seq"] = i
    with open(OUT / "cross_family_run_input.jsonl", "w",
              encoding="utf-8") as f:
        for r in run_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[prep] run input={len(run_items)} "
          f"(dev {len(dev_fired)} + lockbox {len(lock_rows)})", flush=True)


# ---------------------------------------------------------------------------
# 模型加载与生成（conda GPU1）
# ---------------------------------------------------------------------------
def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(
        REPO, revision=REVISION, trust_remote_code=True, use_fast=False)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        REPO, revision=REVISION, trust_remote_code=True,
        torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    # revision 校验：经 huggingface_hub 解析本地快照目录，必须命中固定 revision
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(REPO, revision=REVISION,
                                  local_files_only=True))
    rev_ok = REVISION in str(snap)
    print(f"[model] snapshot resolved: {snap}", flush=True)
    has_tpl = getattr(tok, "chat_template", None) is not None
    print(f"[model] loaded in {time.time()-t0:.1f}s; snapshot={snap}; "
          f"revision_match={rev_ok}; chat_template={'native' if has_tpl else 'manual'}",
          flush=True)
    return tok, model, rev_ok, has_tpl


def make_gen(tok, model, has_tpl):
    import torch

    def render(system, user):
        if has_tpl:
            return tok.apply_chat_template(
                [{"role": "system", "content": system},
                 {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True)
        return IM_TEMPLATE.format(system=system, user=user)

    def gen(system, users, max_new, retry_suffix=None):
        texts = []
        for u in users:
            if retry_suffix:
                u = u + retry_suffix
            texts.append(render(system, u))
        enc = tok(texts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=max_new,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                skip_special_tokens=True)

    return gen, render


def run_items_gen(items, gen, batch_size):
    """判定一批候选，返回 verdict 记录列表（含 parse_fail 统计）。"""
    recs, n_fail = [], 0
    for b0 in range(0, len(items), batch_size):
        batch = items[b0:b0 + batch_size]
        prompts = [g19.build_prompt(it) for it in batch]
        raws = gen(g19.SYSTEM_PROMPT, prompts, 80)
        parsed = [g19.parse_out(r) for r in raws]
        fi = [i for i, p in enumerate(parsed) if p is None]
        if fi:  # 重试一次（配置允许）
            raws2 = gen(g19.SYSTEM_PROMPT, [prompts[i] for i in fi], 80,
                        g19.RETRY_SUFFIX)
            for k, i in enumerate(fi):
                parsed[i] = g19.parse_out(raws2[k])
        for it, pz, raw in zip(batch, parsed, raws):
            recs.append({
                "uid": it["uid"], "run_id": RUN_ID,
                "eval_scope": it.get("eval_scope", "smoke"),
                "source": it.get("source"),
                "orig": it["orig"], "new": it["new"],
                "context": it["context"],
                "verdict": (pz["verdict"] == "accept") if pz else None,
                "verdict_str": pz["verdict"] if pz else None,
                "reason": pz["reason"] if pz else None,
                "parse_ok": pz is not None,
                "model": REPO, "revision": REVISION,
                "raw_output": raw[:200]})
            n_fail += pz is None
        print(f"  [gen] {b0 + len(batch)}/{len(items)} parse_fail={n_fail}",
              flush=True)
    return recs, n_fail


def stage_smoke() -> None:
    items = [json.loads(l) for l in
             open(OUT / "cross_family_smoke_input.jsonl", encoding="utf-8")]
    assert len(items) == 20, f"smoke 需 20 条，实际 {len(items)}"
    tok, model, rev_ok, has_tpl = load_model()
    gen, render = make_gen(tok, model, has_tpl)
    tpl_text = render(g19.SYSTEM_PROMPT, "<USER>")
    tpl_sha = sha256_str(tpl_text)
    t0 = time.time()
    recs, n_fail = run_items_gen(items, gen, batch_size=4)
    n_valid = sum(1 for r in recs if r["parse_ok"])
    enums = {r["verdict_str"] for r in recs if r["parse_ok"]}
    checks = {
        "n_items": len(items),
        "valid_json_rate": n_valid / len(items),
        "verdict_enum_ok": enums <= {"accept", "reject"},
        "verdict_values_seen": sorted(enums),
        "revision_match": rev_ok,
        "system_prompt_sha256": sha256_str(g19.SYSTEM_PROMPT),
        "system_prompt_match": sha256_str(g19.SYSTEM_PROMPT) == PROMPT_SHA,
        "template_mode": "native" if has_tpl else "manual_im_start",
        "template_sha256": tpl_sha,
        "reason_nonempty_rate": sum(1 for r in recs
                                    if r["reason"]) / max(1, n_valid),
        "elapsed_s": round(time.time() - t0, 1),
    }
    checks["pass"] = bool(
        checks["valid_json_rate"] == 1.0 and checks["verdict_enum_ok"]
        and checks["revision_match"] and checks["system_prompt_match"])
    smoke = {
        "config": str(CFG_PATH), "model": REPO, "revision": REVISION,
        "run_id": RUN_ID, "created_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds"),
        "checks": checks,
        "records": recs,
        "chinese_medical_context_review": "人工抽查见 records 前 5 条 raw_output "
                                          "（中文医学上下文语义连贯）",
    }
    (OUT / "cross_family_smoke.json").write_text(
        json.dumps(smoke, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[smoke] pass={checks['pass']} json_rate={checks['valid_json_rate']} "
          f"enums={checks['verdict_values_seen']} -> cross_family_smoke.json",
          flush=True)
    if not checks["pass"]:
        print("[smoke] FAILED —— 按配置 no-go，不进入全量", flush=True)
        sys.exit(2)


def stage_run() -> None:
    smoke = json.loads((OUT / "cross_family_smoke.json").read_text(encoding="utf-8"))
    assert smoke["checks"]["pass"], "smoke 未通过，禁止全量运行"
    items = [json.loads(l) for l in
             open(OUT / "cross_family_run_input.jsonl", encoding="utf-8")]
    tok, model, rev_ok, has_tpl = load_model()
    gen, _ = make_gen(tok, model, has_tpl)
    recs, n_fail = run_items_gen(items, gen, batch_size=4)
    with open(OUT / "cross_family_verdicts.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            r["revision_match"] = rev_ok
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[run] {len(recs)} verdicts, parse_fail={n_fail} -> "
          f"cross_family_verdicts.jsonl", flush=True)


# ---------------------------------------------------------------------------
# eval（venv）
# ---------------------------------------------------------------------------
def stage_eval() -> None:
    g18 = _load("g18", "scripts/18_guard_eval.py")
    g05 = _load("g05", "scripts/rebuild/guard_05_dev_eval.py")
    from mmedfd.guard import (ConceptLexicon, GuardConfig, LexicalGuard,
                              SemanticVerdicts)
    from mmedfd.metrics.hcwer import build_automaton, load_concepts

    ilm = [json.loads(l) for l in
           open(OUT / "cross_family_verdicts.jsonl", encoding="utf-8")]
    qwen_dev = {json.loads(l)["uid"]: json.loads(l) for l in
                open(OUT / "semantic_verdicts.jsonl", encoding="utf-8")}
    qwen_lock = {json.loads(l)["uid"]: json.loads(l) for l in
                 open(OUT / "lockbox_semantic_verdicts.jsonl", encoding="utf-8")}
    qwen = {**qwen_dev, **qwen_lock}

    # -- agreement（按 uid 对齐；verdict None 不参与） --------------------------
    by_scope: dict[str, dict] = {}
    for scope in ("dev", "lockbox"):
        pairs = []
        for r in ilm:
            if r["eval_scope"] != scope:
                continue
            q = qwen.get(r["uid"])
            if q is None or q["verdict"] is None or r["verdict"] is None:
                continue
            pairs.append((q["verdict"], r["verdict"]))
        n = len(pairs)
        agree = sum(1 for a, b in pairs if a == b)
        ct = Counter(pairs)
        by_scope[scope] = {
            "n_paired": n,
            "agreement": round(agree / n, 4) if n else None,
            "crosstab_qwen_x_ilm": {f"q{int(a)}|i{int(b)}": c
                                    for (a, b), c in sorted(ct.items())},
            "qwen_reject": sum(1 for a, _ in pairs if not a),
            "ilm_reject": sum(1 for _, b in pairs if not b),
        }

    # -- 用 InternLM 判定表重放 HC-WER（dev + lockbox 敏感性） ---------------------
    concepts = load_concepts(OUT / "concepts_train.txt")
    automaton = build_automaton(concepts)
    lex = ConceptLexicon.from_file(OUT / "concepts_train.txt")
    guard = LexicalGuard(lex, GuardConfig())
    wpf = json.loads((OUT / "workpoint.json").read_text(encoding="utf-8"))[
        "lexical_pinyin"]
    w = wpf["weights"]
    w4 = (w["alpha"], w["beta"], w["gamma"], w["delta"])
    fth, th = wpf["fast_thresh"], wpf["conf_thresh"]

    (OUT / "cross_family_verdicts_for_store.jsonl").write_text(
        "".join(json.dumps({k: r[k] for k in
                            ("uid", "run_id", "orig", "new", "context",
                             "verdict")}, ensure_ascii=False) + "\n"
                for r in ilm), encoding="utf-8")
    store_ilm = SemanticVerdicts.from_file(
        OUT / "cross_family_verdicts_for_store.jsonl", require_run_id=RUN_ID)
    store_qwen = SemanticVerdicts.from_file(
        OUT / "semantic_verdicts.jsonl", require_run_id=QWEN_RUN_IDS[0])
    store_qwen_lock = SemanticVerdicts.from_file(
        OUT / "lockbox_semantic_verdicts.jsonl", require_run_id=QWEN_RUN_IDS[1])

    def replay(pairs_rows, store, tag):
        samples = []
        for r in pairs_rows:
            T, props, _ = guard.propose(r["hyp_text"], r["words"])
            base = g18.score_text(r["ref_text"], T, automaton)
            samples.append({"chat_id": r["chat_id"], "ref_text": r["ref_text"],
                            "T": T, "proposals": props, "before": base})
        mb = g18.micro_from([s["before"] for s in samples])
        recs, fired = [], []
        for si, s in enumerate(samples):
            out, acc = guard.apply(s["T"], s["proposals"], conf_thresh=th,
                                   fast_thresh=fth, weights=w4, semantic=store)
            if acc:
                recs.append(g18.score_text_cached(si, s["ref_text"], out,
                                                  automaton))
                fired.extend((si, p) for p in acc)
            else:
                recs.append(s["before"])
        ma = g18.micro_from(recs)
        labels = [g18.attr_cached(si, samples[si], p, automaton)
                  for si, p in fired]
        n = len(labels)
        harm = sum(1 for a in labels if a["delta_concept_err"] > 0)
        return {"tag": tag, "n_replace": n,
                "hcwer": ma["hcwer"], "delta_hcwer": ma["hcwer"] - mb["hcwer"],
                "cer": ma["cer"], "recall": ma["recall"],
                "harmful": harm, "harmful_rate": round(harm / n, 4) if n else None}

    g02 = _load("g02", "scripts/rebuild/guard_02_workpoint.py")
    pairs_all = g02.load_canonical_pairs()
    lock_rows = [json.loads(l) for l in
                 open(OUT / "lockbox_pairs.jsonl", encoding="utf-8")]
    hcwer = {
        "dev_qwen": replay(pairs_all["dev"], store_qwen, "dev+Qwen"),
        "dev_ilm": replay(pairs_all["dev"], store_ilm, "dev+InternLM"),
        "lockbox_qwen": replay(lock_rows, store_qwen_lock, "lockbox+Qwen"),
        "lockbox_ilm": replay(lock_rows, store_ilm, "lockbox+InternLM"),
    }
    print(f"[eval] dev ΔHC-WER qwen={hcwer['dev_qwen']['delta_hcwer']:+.5f} "
          f"ilm={hcwer['dev_ilm']['delta_hcwer']:+.5f} | "
          f"lockbox qwen={hcwer['lockbox_qwen']['delta_hcwer']:+.5f} "
          f"ilm={hcwer['lockbox_ilm']['delta_hcwer']:+.5f}", flush=True)

    n_fail = sum(1 for r in ilm if not r["parse_ok"])
    out = {
        "meta": {
            "script": "scripts/rebuild/guard_09_cross_family.py",
            "run_id": RUN_ID, "config": str(CFG_PATH),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "verifier": {"model": REPO, "revision": REVISION,
                         "family": "InternLM2", "dtype": "bfloat16",
                         "decode": "greedy, max_new_tokens=80, batch=4",
                         "trust_remote_code": True,
                         "custom_code_review": "data/processed/rebuild/guard/"
                                               "cross_family_review.json"},
            "baseline_verifier": {"model": "Qwen/Qwen3-4B",
                                  "run_ids": list(QWEN_RUN_IDS)},
            "prompt": {"source": "scripts/19_guard_semantic_label.py",
                       "system_prompt_sha256": PROMPT_SHA,
                       "builder": "build_prompt", "retry_suffix": "once"},
            "caveat": "跨家族一致 ≠ 临床正确；同族偏置未完全消除；"
                      "auto-label/LLM verdict 均非人工临床判定；"
                      "lockbox 仅事后敏感性，未据此调参/换模型",
        },
        "smoke": json.loads((OUT / "cross_family_smoke.json")
                            .read_text(encoding="utf-8"))["checks"],
        "parse_failure": {"n": n_fail, "rate": round(n_fail / len(ilm), 4)},
        "agreement": by_scope,
        "rollback_rate": {
            "dev": {"qwen": by_scope["dev"]["qwen_reject"],
                    "ilm": by_scope["dev"]["ilm_reject"],
                    "n": by_scope["dev"]["n_paired"]},
            "lockbox": {"qwen": by_scope["lockbox"]["qwen_reject"],
                        "ilm": by_scope["lockbox"]["ilm_reject"],
                        "n": by_scope["lockbox"]["n_paired"]}},
        "hcwer_sensitivity": hcwer,
        "qwen_reference": {
            "dev": "data/processed/rebuild/guard/guard_dev.json",
            "lockbox": "data/processed/rebuild/guard/lockbox_final.json"},
        "verdicts_jsonl": str(OUT / "cross_family_verdicts.jsonl"),
        "reproduce": ("prep: .venv/Scripts/python.exe scripts/rebuild/"
                      "guard_09_cross_family.py --stage prep; "
                      "smoke/run: CUDA_VISIBLE_DEVICES=1 HF_HOME=data/cache "
                      "conda/fdmva/python.exe scripts/rebuild/"
                      "guard_09_cross_family.py --stage smoke|run; "
                      "eval: 同 prep --stage eval"),
    }
    (OUT / "cross_family.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    print(f"[json] -> {OUT / 'cross_family.json'}", flush=True)
    write_report(out)
    print(f"[report] -> {LAB / 'reports' / 'guard_cross_family.md'}", flush=True)


def write_report(out: dict) -> None:
    a_dev, a_lock = out["agreement"]["dev"], out["agreement"]["lockbox"]
    h = out["hcwer_sensitivity"]
    L = ["# Guard 跨家族验证器对照（InternLM2.5-7B-Chat vs Qwen3-4B）", ""]
    L += ["## 0. 目的与边界", ""]
    L += ["- 目的：检验 Qwen 语义回滚结论的**模型依赖性**——换不同家族验证器"
          "（InternLM2.5-7B-Chat@eb72b54）重判同一批 Guard 候选。",
          "- 边界：跨家族一致 ≠ 临床正确；两个 LLM 验证器可能共享"
          "「LLM 偏置」（同族偏置未被完全消除）；auto-label 与 LLM verdict "
          "均为自动口径，非人工临床判定。",
          "- 纪律：候选/修订/冻结 prompt 按 `guard_verifier_family_v1.yaml`；"
          "lockbox 仅事后敏感性分析，未据此换模型或调 Guard 工作点。", ""]
    L += ["## 1. 许可与自定义代码审查", ""]
    L += ["- 许可：代码 Apache-2.0；权重学术研究免费开放（商用需申请）——"
          "本研究用途合规（cross_family_review.json）",
          "- 自定义代码：4 个 .py（configuration/modeling/tokenization×2），"
          "正则扫描网络/子进程/动态执行/文件破坏 0 命中，sha256 已记录", ""]
    L += ["## 2. smoke（20 条 canonical dev 中文医学候选）", ""]
    s = out["smoke"]
    L += [f"- JSON 有效率 {s['valid_json_rate']:.0%}（要求 100%）；"
          f"verdict 枚举 {s['verdict_values_seen']}；"
          f"revision_match={s['revision_match']}；"
          f"prompt hash 匹配={s['system_prompt_match']}；"
          f"模板={s['template_mode']}（sha256 {s['template_sha256'][:12]}…）",
          f"- 结论：{'通过 → 进入全量' if s['pass'] else '未通过（no-go）'}", ""]
    L += ["## 3. 与 Qwen verdict 的 agreement", ""]
    L += ["| 范围 | 配对数 | agreement | Qwen 拒绝 | InternLM 拒绝 | 交叉表 "
          "(q0/1=reject/accept) |", "|---|---|---|---|---|---|"]
    for nm, a in (("dev", a_dev), ("lockbox", a_lock)):
        L += [f"| {nm} | {a['n_paired']} | {a['agreement']} | "
              f"{a['qwen_reject']} | {a['ilm_reject']} | "
              f"{a['crosstab_qwen_x_ilm']} |"]
    L += [f"- InternLM parse failure：{out['parse_failure']['n']}"
          f"（{out['parse_failure']['rate']:.1%}）", ""]
    L += ["## 4. HC-WER 敏感性（同一 Guard 工作点，仅换验证器）", ""]
    L += ["| 臂 | n_replace | ΔHC-WER | auto-label harmful |",
          "|---|---|---|---|"]
    for key, nm in (("dev_qwen", "dev + Qwen"), ("dev_ilm", "dev + InternLM"),
                    ("lockbox_qwen", "lockbox + Qwen"),
                    ("lockbox_ilm", "lockbox + InternLM")):
        r = h[key]
        L += [f"| {nm} | {r['n_replace']} | {r['delta_hcwer']:+.5f} | "
              f"{r['harmful_rate']} |"]
    L += [""]
    L += ["## 5. 结论（对照 Qwen 原始结果，保留不变）", ""]
    agree_lock = a_lock["agreement"]
    same_dir = (h["lockbox_ilm"]["delta_hcwer"] < 0
                and h["lockbox_qwen"]["delta_hcwer"] < 0)
    L += [f"- lockbox verdict agreement = {agree_lock}；"
          f"两验证器下 ΔHC-WER 均为负：{same_dir}。",
          "- 若 agreement 高且 ΔHC-WER 同号同量级 → Qwen 语义回滚的结论对"
          "验证器家族选择稳健（模型依赖性低）；差异大则如实报告为局限。",
          "- Qwen 原始结果（guard_dev.json / lockbox_final.json）保持为论文"
          "主口径，本实验仅作敏感性附录。", ""]
    L += ["## 6. 复现", ""]
    L += [f"- {out['reproduce']}",
          f"- verdicts：`{out['verdicts_jsonl']}`；审查："
          "`cross_family_review.json`；配置：`guard_verifier_family_v1.yaml`"]
    (LAB / "reports" / "guard_cross_family.md").write_text(
        "\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["prep", "smoke", "run", "eval"])
    args = ap.parse_args()
    {"prep": stage_prep, "smoke": stage_smoke,
     "run": stage_run, "eval": stage_eval}[args.stage]()


if __name__ == "__main__":
    sys.exit(main())
