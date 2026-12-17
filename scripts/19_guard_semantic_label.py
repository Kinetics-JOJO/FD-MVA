# -*- coding: utf-8 -*-
"""19_guard_semantic_label.py — Qwen3-4B 语义确认标注（conda fdmva，GPU 1）。

对 guard_semantic_input.jsonl 的每条替换提案判定 accept/reject（greedy，
严格 JSON，失败重试一次），产出 guard_semantic_verdicts.jsonl
（追加写 + uid 去重 → 断点续跑）。

用法：
    set CUDA_VISIBLE_DEVICES=1
    set HF_HOME=D:\\Hongzhao chen\\MMedFD\\fdmva_lab\\data\\cache
    conda\\fdmva\\python.exe scripts\\19_guard_semantic_label.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]

SYSTEM_PROMPT = """\
你是一名医疗语音转写（ASR）校对结果的语义确认员。ASR 纠错模块打算把转写文本中的一个片段替换为医学词典中的概念，你的任务是判断该替换是否恢复了说话者真正想表达的意思。

判定规则：
1. 若原片段是目标医学概念的同音或近音误写（如"搔痒"应为"瘙痒"、"转安眉"应为"转氨酶"、"优门罗杆菌"应为"幽门螺杆菌"），判 accept——即使出现在否定句中也一样（"不搔痒"改为"不瘙痒"仍正确表达"没有瘙痒"的意思）。
2. 若原片段本身在上下文中语义通顺、并非医学概念的误写（如"适用症状"被改成"食用症状"、"同时"被改成"痛时"、"进食"被改成普通词），判 reject。
3. 若替换会改变句子原意（否定变肯定、肯定变否定、比喻当作真实症状、普通词语强行改成医学概念），判 reject。
4. 拿不准时判 reject（宁缺毋滥）。

严格只输出一个 JSON 对象，禁止任何其他文字、解释或 Markdown 标记：
{"verdict": "accept 或 reject", "reason": "不超过20字的理由"}"""

RETRY_SUFFIX = (
    "\n\n（你上一次的输出无法被解析为合法 JSON。请严格只输出一个 JSON 对象，"
    "不要任何额外文字、解释或 Markdown 标记。）"
)

CAT_ZH = {"ngram": "通用医学词组", "sym_ngram": "症状词组",
          "drug_regex": "药品", "exam_lexicon": "检查项目",
          "unknown": "医学概念"}


def build_prompt(item: dict) -> str:
    ctx = item["context"]
    orig, new = item["orig"], item["new"]
    k = ctx.find(orig)
    if k >= 0:  # 用【】标出替换位置，同时给出替换后版本
        marked = ctx[:k] + "【" + orig + "】" + ctx[k + len(orig):]
        after = ctx[:k] + "【" + new + "】" + ctx[k + len(orig):]
    else:
        marked, after = ctx, ctx
    cat = CAT_ZH.get(item.get("category", "unknown"), "医学概念")
    return (
        f"转写上下文（替换前）：{marked}\n"
        f"替换后：{after}\n"
        f"ASR 原片段：{orig}\n"
        f"拟替换为：{new}（{cat}）\n"
        f"该替换是否恢复了说话者原意？输出 JSON。"
    )


_JSON_RE = re.compile(r"\{[^{}]*\}", re.S)


def parse_out(raw: str) -> dict | None:
    m = _JSON_RE.search(raw.strip())
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    v = str(obj.get("verdict", "")).strip().lower()
    if v not in ("accept", "reject"):
        return None
    reason = str(obj.get("reason", "")).strip()[:40]
    return {"verdict": v, "reason": reason}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--inp", default=str(LAB / "data" / "processed"
                                         / "guard_semantic_input.jsonl"))
    ap.add_argument("--out", default=str(LAB / "data" / "processed"
                                         / "guard_semantic_verdicts.jsonl"))
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.inp, encoding="utf-8")]
    done = set()
    op = Path(args.out)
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

    def gen(prompts: list[str], retry: bool) -> list[str]:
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
            out = model.generate(
                **enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return tok.batch_decode(gen, skip_special_tokens=True)

    n_ok = n_fail = 0
    t_start = time.time()
    with open(op, "a", encoding="utf-8") as fout:
        for b0 in range(0, len(todo), args.batch_size):
            batch = todo[b0:b0 + args.batch_size]
            prompts = [build_prompt(it) for it in batch]
            raws = gen(prompts, retry=False)
            parsed = [parse_out(r) for r in raws]
            fail_idx = [i for i, p in enumerate(parsed) if p is None]
            if fail_idx:
                raws2 = gen([prompts[i] for i in fail_idx], retry=True)
                for k, i in enumerate(fail_idx):
                    parsed[i] = parse_out(raws2[k])
            for it, pz, raw in zip(batch, parsed, raws):
                rec = {"uid": it["uid"], "source": it["source"],
                       "orig": it["orig"], "new": it["new"],
                       "context": it["context"],
                       "verdict": (pz["verdict"] == "accept") if pz else None,
                       "verdict_str": pz["verdict"] if pz else None,
                       "reason": pz["reason"] if pz else None,
                       "parse_ok": pz is not None,
                       "model": args.model}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if pz:
                    n_ok += 1
                else:
                    n_fail += 1
            fout.flush()
            print(f"[label] {b0 + len(batch)}/{len(todo)} "
                  f"({time.time()-t_start:.0f}s, parse_fail={n_fail})",
                  flush=True)
    print(f"[done] labeled={n_ok}, parse_fail={n_fail} -> {op}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
