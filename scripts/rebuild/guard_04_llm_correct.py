# -*- coding: utf-8 -*-
"""guard_04_llm_correct.py — 通用 LLM 全文纠错对照臂（conda fdmva，GPU 0/1）。

Qwen3-4B 直接对 ASR 转写全文做纠错后编辑（无词典约束、无置信度引导），
作为 Guard 结构化通道的对照臂。只跑 dev（128 条；train 不跑——该臂不参与
工作点选择，省预算）。解析失败/空输出回退原文并计数。

输出：data/processed/rebuild/guard/llm_corrected.jsonl
  {chat_id, file_id, hyp_in, hyp_out, parse_ok, latency_ms}

用法：
    CUDA_VISIBLE_DEVICES=1 HF_HOME=...\\data\\cache \
    conda\\fdmva\\python.exe scripts\\rebuild\\guard_04_llm_correct.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
OUT = LAB / "data" / "processed" / "rebuild" / "guard"
REB = LAB / "data" / "processed" / "rebuild"

SYSTEM_PROMPT = """\
你是一名医疗语音转写（ASR）校对员。给定一段患者提问的 ASR 转写文本，其中可能含有同音字或近音字错误（尤其是医学术语，如"搔痒"应为"瘙痒"、"转安眉"应为"转氨酶"）。请纠正这些错别字，使其成为说话者真正想表达的正确文本。

规则：
1. 只纠正错别字/同音误写，不改写句子结构、不增删信息、不改变语气。
2. 严格保留原意：否定句仍是否定句（"不胸痛"不能改成"胸痛"），比喻仍是比喻；不确定的不要改。
3. 保留原有标点和阿拉伯数字。
4. 严格只输出一个 JSON 对象：{"corrected": "纠正后的完整文本"}"""

RETRY_SUFFIX = "\n\n（上次输出不是合法 JSON。请严格只输出一个 JSON 对象：{\"corrected\": \"...\"}）"
_JSON_RE = re.compile(r"\{[^{}]*\}", re.S)


def parse_out(raw: str) -> str | None:
    m = _JSON_RE.search(raw.strip())
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    c = obj.get("corrected")
    return c if isinstance(c, str) and c.strip() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    align_dir = LAB / "data" / "processed" / "align" / "query"
    rows = []
    with open(REB / "canonical_sessions.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            s = json.loads(line)
            if s.get("split") != "dev":
                continue
            fid = Path((s.get("query") or {}).get("wav_path", "")).stem
            jp = align_dir / f"{fid}.json"
            if not jp.exists():
                continue
            j = json.loads(jp.read_text(encoding="utf-8"))
            rows.append({"chat_id": s["chat_id"], "file_id": fid,
                         "hyp_in": j["text"]})
    op = OUT / "llm_corrected.jsonl"
    done = set()
    if op.exists():
        for l in open(op, encoding="utf-8"):
            try:
                done.add(json.loads(l)["chat_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [r for r in rows if r["chat_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[data] dev rows={len(rows)}, done={len(done)}, todo={len(todo)}",
          flush=True)
    if not todo:
        print("[done] nothing to correct", flush=True)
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
    print(f"[model] loaded in {time.time()-t0:.1f}s", flush=True)

    def gen(prompts, retry):
        texts = []
        for up in prompts:
            if retry:
                up += RETRY_SUFFIX
            msgs = [{"role": "system", "content": SYSTEM_PROMPT},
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

    n_ok = n_fb = 0
    t_start = time.time()
    with open(op, "a", encoding="utf-8") as fout:
        for b0 in range(0, len(todo), args.batch_size):
            batch = todo[b0:b0 + args.batch_size]
            prompts = [f"ASR 转写文本：{r['hyp_in']}\n请输出纠错后的 JSON。"
                       for r in batch]
            t_batch = time.time()
            raws = gen(prompts, retry=False)
            parsed = [parse_out(r) for r in raws]
            fail_idx = [i for i, p in enumerate(parsed) if p is None]
            if fail_idx:
                raws2 = gen([prompts[i] for i in fail_idx], retry=True)
                for k, i in enumerate(fail_idx):
                    parsed[i] = parse_out(raws2[k])
            lat = (time.time() - t_batch) * 1000 / len(batch)
            for r, pz in zip(batch, parsed):
                ok = pz is not None
                fout.write(json.dumps({
                    "chat_id": r["chat_id"], "file_id": r["file_id"],
                    "hyp_in": r["hyp_in"],
                    "hyp_out": pz if ok else r["hyp_in"],
                    "parse_ok": ok, "fallback": not ok,
                    "latency_ms": round(lat, 1),
                    "model": args.model}, ensure_ascii=False) + "\n")
                n_ok += ok
                n_fb += not ok
            fout.flush()
            print(f"[correct] {b0 + len(batch)}/{len(todo)} "
                  f"({time.time()-t_start:.0f}s, fallback={n_fb}, "
                  f"~{lat:.0f}ms/条)", flush=True)
    print(f"[done] corrected={n_ok}, fallback={n_fb} -> {op}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
