# -*- coding: utf-8 -*-
"""guard_07_lockbox_llm.py — lockbox 终评第 2 步：GPU 推理（conda fdmva, GPU 0/1）。

一次模型加载完成两件事（冻结 prompt 与 guard_03/04 完全一致）：
  A. 语义判定：lockbox_semantic_input.jsonl → lockbox_semantic_verdicts.jsonl
     （run_id=guard-lockbox-final-2026-12-01）
  B. LLM 全文纠错：lockbox_llm_input.jsonl → lockbox_llm_corrected.jsonl

用法：
    CUDA_VISIBLE_DEVICES=1 HF_HOME=...\\data\\cache \
    conda\\fdmva\\python.exe scripts\\rebuild\\guard_07_lockbox_llm.py [--smoke]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, LAB / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

g19 = _load("g19", "scripts/19_guard_semantic_label.py")
g04 = _load("g04", "scripts/rebuild/guard_04_llm_correct.py")

OUT = LAB / "data" / "processed" / "rebuild" / "guard"
FINAL_RUN_ID = "guard-lockbox-final-2026-12-01"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--smoke", action="store_true",
                    help="读 *_smoke.jsonl（dev 走通），少量样本")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    sfx = "_smoke" if args.smoke else ""
    sem_items = [json.loads(l) for l in
                 open(OUT / f"lockbox_semantic_input{sfx}.jsonl", encoding="utf-8")]
    llm_items = [json.loads(l) for l in
                 open(OUT / f"lockbox_llm_input{sfx}.jsonl", encoding="utf-8")]
    if args.limit:
        sem_items, llm_items = sem_items[: args.limit], llm_items[: args.limit]
    print(f"[data] semantic={len(sem_items)} llm_correct={len(llm_items)}",
          flush=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"[model] loaded in {time.time()-t0:.1f}s", flush=True)

    def gen(system, prompts, max_new, retry_suffix):
        texts = []
        for up in prompts:
            if retry_suffix:
                up += retry_suffix
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": up}]
            texts.append(tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=False))
        enc = tok(texts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=max_new,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                skip_special_tokens=True)

    # A. 语义判定
    op_v = OUT / f"lockbox_semantic_verdicts{sfx}.jsonl"
    n_fail = 0
    t_start = time.time()
    with open(op_v, "w", encoding="utf-8") as fout:
        for b0 in range(0, len(sem_items), args.batch_size):
            batch = sem_items[b0:b0 + args.batch_size]
            prompts = [g19.build_prompt(it) for it in batch]
            raws = gen(g19.SYSTEM_PROMPT, prompts, 80, None)
            parsed = [g19.parse_out(r) for r in raws]
            fi = [i for i, p in enumerate(parsed) if p is None]
            if fi:
                raws2 = gen(g19.SYSTEM_PROMPT, [prompts[i] for i in fi], 80,
                            g19.RETRY_SUFFIX)
                for k, i in enumerate(fi):
                    parsed[i] = g19.parse_out(raws2[k])
            for it, pz in zip(batch, parsed):
                fout.write(json.dumps({
                    "uid": it["uid"], "run_id": FINAL_RUN_ID,
                    "source": "audit", "split": "lockbox",
                    "orig": it["orig"], "new": it["new"],
                    "context": it["context"],
                    "verdict": (pz["verdict"] == "accept") if pz else None,
                    "verdict_str": pz["verdict"] if pz else None,
                    "reason": pz["reason"] if pz else None,
                    "parse_ok": pz is not None, "model": args.model},
                    ensure_ascii=False) + "\n")
                n_fail += pz is None
            fout.flush()
            print(f"[semantic] {b0 + len(batch)}/{len(sem_items)} "
                  f"({time.time()-t_start:.0f}s)", flush=True)
    print(f"[semantic] done parse_fail={n_fail} -> {op_v}", flush=True)

    # B. LLM 全文纠错
    op_c = OUT / f"lockbox_llm_corrected{sfx}.jsonl"
    n_fb = 0
    t_start = time.time()
    with open(op_c, "w", encoding="utf-8") as fout:
        for b0 in range(0, len(llm_items), args.batch_size):
            batch = llm_items[b0:b0 + args.batch_size]
            prompts = [f"ASR 转写文本：{r['hyp_in']}\n请输出纠错后的 JSON。"
                       for r in batch]
            tb = time.time()
            raws = gen(g04.SYSTEM_PROMPT, prompts, 256, None)
            parsed = [g04.parse_out(r) for r in raws]
            fi = [i for i, p in enumerate(parsed) if p is None]
            if fi:
                raws2 = gen(g04.SYSTEM_PROMPT, [prompts[i] for i in fi], 256,
                            g04.RETRY_SUFFIX)
                for k, i in enumerate(fi):
                    parsed[i] = g04.parse_out(raws2[k])
            lat = (time.time() - tb) * 1000 / len(batch)
            for r, pz in zip(batch, parsed):
                ok = pz is not None
                fout.write(json.dumps({
                    "chat_id": r["chat_id"], "file_id": r["file_id"],
                    "hyp_in": r["hyp_in"], "hyp_out": pz if ok else r["hyp_in"],
                    "parse_ok": ok, "fallback": not ok,
                    "latency_ms": round(lat, 1), "model": args.model},
                    ensure_ascii=False) + "\n")
                n_fb += not ok
            fout.flush()
            print(f"[correct] {b0 + len(batch)}/{len(llm_items)} "
                  f"({time.time()-t_start:.0f}s, fallback={n_fb})", flush=True)
    print(f"[correct] done fallback={n_fb} -> {op_c}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
