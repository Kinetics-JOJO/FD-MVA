# -*- coding: utf-8 -*-
"""HC-WER: Healthcare Concept WER（FD-MVA 论文指标定义与参考实现）。

动机：旧稿只给了 "Healthcare Concept WER" 的名字而无定义（审稿最大拒稿点）。
本模块给出可复现的严格定义：

1. 概念抽取（concept extraction）
   - 词表：data/processed/concepts.txt（6041 条，含 freq/standalone/source 列）。
   - 匹配：Aho-Corasick 自动机上的 **leftmost-longest**（最长匹配、去重叠）：
     所有命中按 (start asc, length desc) 排序，贪心选取互不重叠的 span，
     按文本顺序返回概念序列。
2. HC-WER 定义
   - 对 ref / hyp 分别抽概念序列（词表 token 序列）。
   - 对两个序列做词级编辑距离对齐（自实现 Levenshtein + 回溯，
     与 jiwer.process_words 的 S/D/I 口径一致，单测中做一致性校验）。
   - HC-WER = (S + D + I) / N_ref_concepts。
   - N_ref = 0 的样本单独标记（n_ref_zero），不计入任何聚合分母。
3. 宽松匹配（lenient variant）
   - 严格版：替换对 (a, b) 仅当 a == b 算命中。
   - 宽松版：替换对当 rapidfuzz.ratio(a, b) >= LOOSE_RATIO(=90) 时视为
     「同音/近形保留」，不计 S；D / I 两版相同。
4. 概念召回率（concept recall）
   - strict recall = 对齐命中数 H / N_ref；
   - loose  recall = (H + 近形替换数) / N_ref。
5. 文本归一化：NFKC → zhconv 繁转简 → 小写 → 仅保留 [0-9a-z CJK]
   （与 scripts/05_align_probe.py 的 norm_text 逐字符一致）。

纯函数，无文件 I/O（load_concepts 除外）；原始数据只读。
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ahocorasick

LOOSE_RATIO = 90.0  # rapidfuzz.ratio 阈值（百分制）

# 与 scripts/05_align_probe.py 保持一致：NFKC 后保留 数字/小写字母/CJK
KEEP_RE = re.compile(r"[0-9a-z㐀-䶿一-鿿]")


# ---------------------------------------------------------------------------
# 文本归一化
# ---------------------------------------------------------------------------
def norm_text(s: str, trad2simp: bool = True) -> str:
    """中文字符级归一化：NFKC → (繁→简) → 小写 → 去标点/空白。

    与 scripts/05_align_probe.py::norm_text 完全相同，保证 HC-WER 与 CER
    使用同一归一化口径。
    """
    s = unicodedata.normalize("NFKC", str(s))
    if trad2simp:
        import zhconv
        s = zhconv.convert(s, "zh-hans")
    s = s.lower()
    return "".join(KEEP_RE.findall(s))


# ---------------------------------------------------------------------------
# 概念词表与自动机
# ---------------------------------------------------------------------------
def load_concepts(path: str | Path) -> list[str]:
    """读取 concepts.txt（首行 '# concept\tfreq\tstandalone\tsource' 注释头），
    对概念做与文本一致的归一化并去重，保持原文件顺序。"""
    concepts: list[str] = []
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            c = norm_text(parts[0])
            if c and c not in seen:
                seen.add(c)
                concepts.append(c)
    return concepts


def build_automaton(concepts: list[str]) -> ahocorasick.Automaton:
    A = ahocorasick.Automaton()
    for c in concepts:
        A.add_word(c, c)
    A.make_automaton()
    return A


# ---------------------------------------------------------------------------
# 概念抽取：leftmost-longest，去重叠
# ---------------------------------------------------------------------------
def extract_concepts(text: str, automaton: ahocorasick.Automaton,
                     normalized: bool = False) -> list[str]:
    """返回 text 中的概念 span 序列（按文本顺序）。

    normalized=False 时先对 text 做 norm_text；自动机词表已归一化，
    两侧口径必须一致。
    """
    s = text if normalized else norm_text(text)
    if not s:
        return []
    spans = [(end - len(w) + 1, end + 1, w) for end, w in automaton.iter(s)]
    # leftmost-longest：起点升序、同起点长者优先，贪心去重叠
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out: list[str] = []
    cur_end = 0
    for start, end, w in spans:
        if start >= cur_end:
            out.append(w)
            cur_end = end
    return out


# ---------------------------------------------------------------------------
# 词级 Levenshtein 对齐（S/D/I/H 回溯）
# ---------------------------------------------------------------------------
def _align_counts(ref: list[str], hyp: list[str],
                  loose_ratio: float | None = None) -> dict[str, Any]:
    """对两个 token 序列做编辑距离对齐。

    loose_ratio is None  → 严格口径（替换即 S）。
    loose_ratio = 90     → 宽松口径：ratio(a,b)>=90 的替换对视为「近形命中」，
                           记 near（不计 S）；真正的 S 只算 ratio<90 的替换。
    返回 {S, D, I, H, near, wer, wer_loose}；wer 为严格口径。
    """
    n, m = len(ref), len(hyp)
    # dp[i][j] = ref[:i] → hyp[:j] 的最小编辑距离
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost,  # match / substitute
                           dp[i - 1][j] + 1,          # delete
                           dp[i][j - 1] + 1)          # insert
    # 回溯：优先 match/sub（对角线），再 delete，最后 insert（确定性 tie-break）
    S = D = I = H = near = 0
    pairs: list[tuple[str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost == 0:
                    H += 1
                    pairs.append((ref[i - 1], hyp[j - 1]))
                else:
                    if (loose_ratio is not None
                            and _ratio(ref[i - 1], hyp[j - 1]) >= loose_ratio):
                        near += 1
                    else:
                        S += 1
                    pairs.append((ref[i - 1], hyp[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            pairs.append((ref[i - 1], None))
            i -= 1
            continue
        I += 1
        pairs.append((None, hyp[j - 1]))
        j -= 1
    pairs.reverse()
    denom = max(n, 1)
    return {
        "S": S, "D": D, "I": I, "H": H, "near": near,
        "N_ref": n,
        # 严格口径：近形替换也算错误（S_strict = S + near）
        "wer": (S + near + D + I) / denom,
        # 宽松口径：near 视为保留，不计错误
        "wer_loose": (S + D + I) / denom,
        "recall": H / denom,                       # 严格召回
        "recall_loose": (H + near) / denom,        # 宽松召回
        "pairs": pairs,
    }


def _ratio(a: str, b: str) -> float:
    from rapidfuzz import fuzz
    return fuzz.ratio(a, b)


# ---------------------------------------------------------------------------
# 单样本评估
# ---------------------------------------------------------------------------
@dataclass
class HCWERResult:
    n_ref_concepts: int
    n_hyp_concepts: int
    hcwer: float | None            # 严格；N_ref=0 → None
    hcwer_loose: float | None      # 宽松；N_ref=0 → None
    recall: float | None           # 严格召回
    recall_loose: float | None     # 宽松召回
    S: int = 0
    D: int = 0
    I: int = 0
    H: int = 0
    near: int = 0
    ref_concepts: list[str] = field(default_factory=list)
    hyp_concepts: list[str] = field(default_factory=list)


def hcwer_pair(ref: str, hyp: str, automaton: ahocorasick.Automaton,
               loose_ratio: float = LOOSE_RATIO) -> HCWERResult:
    """对单个 (ref, hyp) 文本对计算 HC-WER（严格+宽松）与概念召回率。

    HCWERResult.S 为宽松口径的「真替换」数（near 另列）；
    严格口径错误数 = S + near + D + I。
    """
    ref_c = extract_concepts(ref, automaton)
    hyp_c = extract_concepts(hyp, automaton)
    a = _align_counts(ref_c, hyp_c, loose_ratio=loose_ratio)
    n0 = a["N_ref"] == 0
    return HCWERResult(
        n_ref_concepts=a["N_ref"],
        n_hyp_concepts=len(hyp_c),
        hcwer=None if n0 else round(a["wer"], 6),
        hcwer_loose=None if n0 else round(a["wer_loose"], 6),
        recall=None if n0 else round(a["recall"], 6),
        recall_loose=None if n0 else round(a["recall_loose"], 6),
        S=a["S"], D=a["D"], I=a["I"], H=a["H"], near=a["near"],
        ref_concepts=ref_c, hyp_concepts=hyp_c,
    )


# ---------------------------------------------------------------------------
# 聚合（micro：误差总数 / 概念总数；macro：样本均值）
# ---------------------------------------------------------------------------
def aggregate(results: list[HCWERResult]) -> dict[str, Any]:
    """micro 与 macro 两套聚合；N_ref=0 样本仅计入 n_ref_zero 占比。"""
    n = len(results)
    valid = [r for r in results if r.n_ref_concepts > 0]
    tot_S = sum(r.S for r in valid)          # 宽松口径真替换
    tot_D = sum(r.D for r in valid)
    tot_I = sum(r.I for r in valid)
    tot_H = sum(r.H for r in valid)
    tot_near = sum(r.near for r in valid)
    tot_N = sum(r.n_ref_concepts for r in valid)
    err_strict = tot_S + tot_near + tot_D + tot_I
    err_loose = tot_S + tot_D + tot_I
    micro = {
        "hcwer": err_strict / tot_N if tot_N else None,
        "hcwer_loose": err_loose / tot_N if tot_N else None,
        "recall": tot_H / tot_N if tot_N else None,
        "recall_loose": (tot_H + tot_near) / tot_N if tot_N else None,
    }

    def _mean(key: str) -> float | None:
        vals = [getattr(r, key) for r in valid]
        return float(sum(vals) / len(vals)) if vals else None

    macro = {k: _mean(k) for k in
             ("hcwer", "hcwer_loose", "recall", "recall_loose")}
    return {
        "n_samples": n,
        "n_valid": len(valid),
        "n_ref_zero": n - len(valid),
        "ref_zero_frac": (n - len(valid)) / n if n else None,
        "total_ref_concepts": tot_N,
        "total_S": tot_S, "total_D": tot_D, "total_I": tot_I,
        "total_H": tot_H, "total_near": tot_near,
        "micro": micro,
        "macro": macro,
    }
