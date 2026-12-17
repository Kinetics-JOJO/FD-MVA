# -*- coding: utf-8 -*-
"""HC-WER 单元测试（合成例）。

无 pytest 依赖，直接运行： .venv\\Scripts\\python.exe tests\\test_hcwer.py

覆盖论文指标定义的四个关键行为（对应 EXPERIMENT_PLAN 单测清单）：
  (a) ref/hyp 完全一致            → HC-WER == 0
  (b) 同音/近形错                  → 严格版 >0；宽松版在长概念近形对上 ==0
  (c) 概念整体丢失                 → 召回率下降、HC-WER 上升
  (d) 非概念词错误                 → CER 动而 HC-WER 不动
另加：与 jiwer.process_words 的严格口径一致性校验（随机序列）。

关于 (b) 的口径说明（实测值，rapidfuzz 3.14.6）：
  fuzz.ratio("布洛芬","不落芬") = 33.3（替换按 2 个 indel 计），
  单字错误只有在概念长度 ≥10 字时 ratio 才能 ≥90（如 10 字概念错 1 字 = 90.0）。
  因此 (b) 分两条断言：
    b1 字面例（3 字概念同音错）：严格版 >0；宽松版不低于严格版口径下保持 >0
       —— 这是 ratio≥90 阈值的数学性质，如实记录；
    b2 机制例（10 字概念单字错，ratio=90）：严格版 >0 且宽松版 ==0，
       证明宽松机制按定义生效。
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mmedfd.metrics.hcwer import (build_automaton, extract_concepts,
                                  hcwer_pair, norm_text)

# 合成词表：含 3 字药名、7 字剂型、10 字长药名及其近形变体
# （注意：不把"建议"放入词表——它是测试 (d) 用的非概念词）
VOCAB = [
    "布洛芬", "缓释胶囊", "头痛", "发烧",
    "阿莫西林克拉维酸钾片",   # 10 字长概念（正确形）
    "阿莫西林克拉维酸甲片",   # 10 字近形变体（ratio=90.0）
]
A = build_automaton(VOCAB)

PASS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    PASS.append(cond)
    mark = "PASS" if cond else "FAIL"
    print(f"[{mark}] {name}  {detail}")


# ---------------------------------------------------------------- (a) 全同 → 0
r = hcwer_pair("建议服用布洛芬缓释胶囊", "建议服用布洛芬缓释胶囊", A)
check("a.extract", r.ref_concepts == ["布洛芬", "缓释胶囊"],
      f"ref_concepts={r.ref_concepts}")
check("a.hcwer_strict==0", r.hcwer == 0.0, f"hcwer={r.hcwer}")
check("a.hcwer_loose==0", r.hcwer_loose == 0.0)
check("a.recall==1", r.recall == 1.0 and r.recall_loose == 1.0)

# ------------------------------------------------- (b) 同音/近形错：严格>0，宽松≈0
# b1 字面例：布洛芬→不落芬（3 字概念，ratio=33.3 < 90）
r_b1 = hcwer_pair("建议服用布洛芬缓释胶囊", "建议服用不落芬缓释胶囊", A)
check("b1.strict>0", r_b1.hcwer > 0,
      f"strict={r_b1.hcwer} (不落芬 不在词表→删除，D=1,N=2→0.5)")
check("b1.loose_le_strict", r_b1.hcwer_loose <= r_b1.hcwer,
      f"loose={r_b1.hcwer_loose}  —— ratio≥90 对 3 字概念单字错不可达，如实记录")

# b2 机制例：10 字概念单字近形错（ratio=90.0 ≥ 90）→ 宽松版必须归零
r_b2 = hcwer_pair("医生开了阿莫西林克拉维酸钾片每天吃",
                  "医生开了阿莫西林克拉维酸甲片每天吃", A)
check("b2.extract", r_b2.ref_concepts == ["阿莫西林克拉维酸钾片"]
      and r_b2.hyp_concepts == ["阿莫西林克拉维酸甲片"],
      f"ref={r_b2.ref_concepts} hyp={r_b2.hyp_concepts}")
check("b2.strict>0", r_b2.hcwer > 0, f"strict={r_b2.hcwer} (S=1,N=1→1.0)")
check("b2.loose==0", r_b2.hcwer_loose == 0.0, f"loose={r_b2.hcwer_loose}")
check("b2.recall_loose==1", r_b2.recall_loose == 1.0 and r_b2.recall == 0.0)

# ------------------------------------------------------- (c) 概念丢失 → 召回下降
r_c = hcwer_pair("建议服用布洛芬缓释胶囊", "建议吃药", A)
check("c.recall_drop", r_c.recall < 1.0,
      f"recall={r_c.recall} (布洛芬/缓释胶囊 全丢 → 0/2=0)")
check("c.hcwer>0", r_c.hcwer > 0, f"hcwer={r_c.hcwer} (D=2,N=2→1.0)")

# --------------------------------------- (d) 非概念词错误：CER 动、HC-WER 不动
ref_d, hyp_d = "建议服用布洛芬缓释胶囊", "建义服用布洛芬缓释胶囊"
r_d = hcwer_pair(ref_d, hyp_d, A)
from jiwer import cer as _cer
cer_same = _cer(norm_text(ref_d), norm_text(ref_d))
cer_diff = _cer(norm_text(ref_d), norm_text(hyp_d))
check("d.cer_moves", cer_diff > cer_same, f"CER {cer_same} -> {cer_diff}")
check("d.hcwer_frozen", r_d.hcwer == 0.0,
      f"hcwer={r_d.hcwer}（概念序列未变：{r_d.ref_concepts}）")

# ------------------------------------------------- N_ref=0：单独标记、不计入
r_e = hcwer_pair("今天天气怎么样", "今天天气如何", A)
check("e.n_ref_zero", r_e.n_ref_concepts == 0 and r_e.hcwer is None,
      f"n_ref={r_e.n_ref_concepts} hcwer={r_e.hcwer}")

# --------------------------------- 与 jiwer.process_words 严格口径一致性（随机序列）
rng = random.Random(42)
ok = True
for _ in range(200):
    pool = ["布洛芬", "缓释胶囊", "头痛", "发烧", "建议", "阿司匹林", "血常规"]
    ref_seq = [rng.choice(pool) for _ in range(rng.randint(0, 6))]
    hyp_seq = [rng.choice(pool) for _ in range(rng.randint(0, 6))]
    mine = hcwer_pair  # 不用；直接调内部对齐
    from mmedfd.metrics.hcwer import _align_counts
    a = _align_counts(ref_seq, hyp_seq, loose_ratio=None)
    import jiwer
    j = jiwer.process_words(" ".join(ref_seq), " ".join(hyp_seq))
    # 总错误数必须一致（S/D/I 分解在并列对齐下可能不同，WER 必须一致）
    if (a["S"] + a["D"] + a["I"]) != (j.substitutions + j.deletions + j.insertions):
        ok = False
        print("  mismatch:", ref_seq, hyp_seq, a, j.substitutions, j.deletions, j.insertions)
        break
    if ref_seq and abs(a["wer"] - j.wer) > 1e-9:
        ok = False
        break
check("f.jiwer_consistent", ok, "200 组随机序列 WER 与 jiwer.process_words 完全一致")

# ----------------------------------------------------------------- 汇总
print("=" * 64)
n_pass = sum(PASS)
print(f"RESULT: {n_pass}/{len(PASS)} checks passed")
if n_pass != len(PASS):
    sys.exit(1)
print("ALL TESTS PASSED")


def test_hcwer_protocol_checks() -> None:
    assert len(PASS) > 0 and all(PASS)
