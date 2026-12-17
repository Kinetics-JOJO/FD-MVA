# -*- coding: utf-8 -*-
"""noise_05_label.py — 噪声条件语义判定（conda fdmva，GPU1，一次加载双模型）。

对 noise_semantic_input.jsonl 的触发替换，用冻结 prompt 分别跑：
  A. Qwen/Qwen3-4B（主验证器，与 lockbox 终评同口径）
  B. internlm/internlm2_5-7b-chat@eb72b54（可选跨家族敏感性）

输出：
  noise_semantic_verdicts.jsonl       （Qwen，run_id=guard-noise-stress-2026-12）
  noise_ilm_verdicts.jsonl            （InternLM，run_id=cross-family-noise-v1）

用法： CUDA_VISIBLE_DEVICES=1 HF_HOME=... conda\\fdmva\\python.exe
       scripts\\rebuild\\noise_05_label.py [--limit N]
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
g09 = _load("g09", "scripts/rebuild/guard_09_cross_family.py")

OUT = LAB / "data" / "processed" / "rebuild" / "guard"
RUN_QWEN = "guard-noise-stress-2026-12"
RUN_ILM = "cross-family-noise-v1"


def load_model(repo, revision=None, use_fast=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw_tok: dict = {}
    kw_model: dict = {}
    if "internlm" in repo:
        kw_tok["trust_remote_code"] = True
        kw_model["trust_remote_code"] = True
    if not use_fast:
        kw_tok["use_fast"] = False
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, **kw_tok)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, torch_dtype=torch.bfloat16,
        device_map="cuda", **kw_model)
    model.eval()
    return tok, model


def make_gen(tok, model, enable_thinking=False):
    import torch

    def render(system, user):
        if getattr(tok, "chat_template", None) is not None:
            kwargs = {"tokenize": False, "add_generation_prompt": True}
            if enable_thinking is not None:   # Qwen3 专用：关闭思维链，否则吃掉输出预算
                kwargs["enable_thinking"] = enable_thinking
            try:
                return tok.apply_chat_template(
                    [{"role": "system", "content": system},
                     {"role": "user", "content": user}], **kwargs)
            except TypeError:                  # InternLM 模板不接受 enable_thinking
                kwargs.pop("enable_thinking", None)
                return tok.apply_chat_template(
                    [{"role": "system", "content": system},
                     {"role": "user", "content": user}], **kwargs)
        return g09.IM_TEMPLATE.format(system=system, user=user)

    def gen(system, users, retry_suffix=None):
        texts = []
        for u in users:
            if retry_suffix:
                u = u + retry_suffix
            texts.append(render(system, u))
        enc = tok(texts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=80, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                skip_special_tokens=True)

    return gen


def label(items, gen, run_id, model_id, op, batch=8):
    n_fail = 0
    t0 = time.time()
    with open(op, "w", encoding="utf-8") as fout:
        for b0 in range(0, len(items), batch):
            part = items[b0:b0 + batch]
            prompts = [g19.build_prompt(it) for it in part]
            raws = gen(g19.SYSTEM_PROMPT, prompts)
            parsed = [g19.parse_out(r) for r in raws]
            fi = [i for i, p in enumerate(parsed) if p is None]
            if fi:
                raws2 = gen(g19.SYSTEM_PROMPT, [prompts[i] for i in fi],
                            g19.RETRY_SUFFIX)
                for k, i in enumerate(fi):
                    parsed[i] = g19.parse_out(raws2[k])
            for it, pz in zip(part, parsed):
                fout.write(json.dumps({
                    "uid": it["uid"], "run_id": run_id, "condition": it["condition"],
                    "orig": it["orig"], "new": it["new"], "context": it["context"],
                    "verdict": (pz["verdict"] == "accept") if pz else None,
                    "verdict_str": pz["verdict"] if pz else None,
                    "reason": pz["reason"] if pz else None,
                    "parse_ok": pz is not None, "model": model_id},
                    ensure_ascii=False) + "\n")
                n_fail += pz is None
            fout.flush()
            print(f"  [{model_id}] {b0 + len(part)}/{len(items)} "
                  f"({time.time()-t0:.0f}s, fail={n_fail})", flush=True)
    print(f"[{model_id}] done, parse_fail={n_fail} -> {op}", flush=True)
    if items and n_fail / len(items) > 0.1:
        print(f"[FATAL] parse failure {n_fail}/{len(items)} >10%，中止防静默污染",
              flush=True)
        sys.exit(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-ilm", action="store_true")
    args = ap.parse_args()
    items = [json.loads(l) for l in
             open(OUT / "noise_semantic_input.jsonl", encoding="utf-8")]
    if args.limit:
        items = items[: args.limit]
    print(f"[data] {len(items)} candidates", flush=True)

    tok, model = load_model("Qwen/Qwen3-4B")
    gen = make_gen(tok, model)
    label(items, gen, RUN_QWEN, "Qwen/Qwen3-4B",
          OUT / "noise_semantic_verdicts.jsonl")
    del model
    import torch, gc
    gc.collect(); torch.cuda.empty_cache()

    if not args.skip_ilm:
        tok2, model2 = load_model(g09.REPO, g09.REVISION, use_fast=False)
        gen2 = make_gen(tok2, model2, internlm=True)
        label(items, gen2, RUN_ILM, f"{g09.REPO}@{g09.REVISION[:8]}",
              OUT / "noise_ilm_verdicts.jsonl")


if __name__ == "__main__":
    sys.exit(main())
