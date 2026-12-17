# -*- coding: utf-8 -*-
"""guard_03_semantic_label.py — rebuild 语义确认标注（conda fdmva，GPU 0/1）。

与 19_guard_semantic_label.py 同 prompt/解析，差异：
  - 输入/输出在 data/processed/rebuild/guard/ 下；
  - 每条 verdict 带 run_id=guard-rebuild-2026-12（旧全集判定表无 run_id，
    SemanticVerdicts.from_file(require_run_id=...) 会拒收，防跨实验复用）。

用法：
    CUDA_VISIBLE_DEVICES=1 HF_HOME=...\\data\\cache \
    conda\\fdmva\\python.exe scripts\\rebuild\\guard_03_semantic_label.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "scripts"))

import importlib.util
spec = importlib.util.spec_from_file_location(
    "g19", LAB / "scripts" / "19_guard_semantic_label.py")
g19 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g19)

OUT = LAB / "data" / "processed" / "rebuild" / "guard"
RUN_ID = "guard-rebuild-2026-12"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    inp = OUT / "semantic_input.jsonl"
    op = OUT / "semantic_verdicts.jsonl"
    items = [json.loads(l) for l in open(inp, encoding="utf-8")]
    done = set()
    if op.exists():
        for l in open(op, encoding="utf-8"):
            try:
                done.add(json.loads(l)["uid"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [it for it in items if it["uid"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[data] input={len(items)}, done={len(done)}, todo={len(todo)}",
          flush=True)
    if not todo:
        print("[done] nothing to label", flush=True)
        return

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
    print(f"[model] loaded in {time.time()-t0:.1f}s -> {args.model}", flush=True)

    def gen(prompts, retry):
        texts = []
        for up in prompts:
            if retry:
                up += g19.RETRY_SUFFIX
            msgs = [{"role": "system", "content": g19.SYSTEM_PROMPT},
                    {"role": "user", "content": up}]
            texts.append(tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=False))
        enc = tok(texts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                skip_special_tokens=True)

    n_ok = n_fail = 0
    t_start = time.time()
    with open(op, "a", encoding="utf-8") as fout:
        for b0 in range(0, len(todo), args.batch_size):
            batch = todo[b0:b0 + args.batch_size]
            prompts = [g19.build_prompt(it) for it in batch]
            raws = gen(prompts, retry=False)
            parsed = [g19.parse_out(r) for r in raws]
            fail_idx = [i for i, p in enumerate(parsed) if p is None]
            if fail_idx:
                raws2 = gen([prompts[i] for i in fail_idx], retry=True)
                for k, i in enumerate(fail_idx):
                    parsed[i] = g19.parse_out(raws2[k])
            for it, pz in zip(batch, parsed):
                rec = {"uid": it["uid"], "run_id": RUN_ID,
                       "source": it["source"],
                       "split": it.get("split"),
                       "orig": it["orig"], "new": it["new"],
                       "context": it["context"],
                       "verdict": (pz["verdict"] == "accept") if pz else None,
                       "verdict_str": pz["verdict"] if pz else None,
                       "reason": pz["reason"] if pz else None,
                       "parse_ok": pz is not None, "model": args.model}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += pz is not None
                n_fail += pz is None
            fout.flush()
            print(f"[label] {b0 + len(batch)}/{len(todo)} "
                  f"({time.time()-t_start:.0f}s, parse_fail={n_fail})",
                  flush=True)
    print(f"[done] labeled={n_ok}, parse_fail={n_fail} -> {op}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
