# -*- coding: utf-8 -*-
"""HC-WER Guard —— FD-MVA 论文 M3 模块的词法快通道（lexical channel）。

职责：在 ASR 输出落盘前，对「低置信 / 概念易混区」片段做词典约束的快速纠错；
语义确认（LLM 慢通道）由 ``semantic_verify`` 接口预留，本模块不依赖任何 LLM。

论文 §5 M3 实现段的三条 trie 工程约束（EXPERIMENT_PLAN §1.6，回应 R2 中文碎片化
断句的假阳性爆炸）：

1. **最短实体长度 ≥2 字** —— 单字命中一律不触发，杜绝前缀泛滥；
2. **完整词边界匹配** —— 候选窗口必须对齐 ASR 词级时间戳的词边界，
   不允许从某个词中间切开；
3. **ASR 置信度加权** —— 候选得分 = 编辑相似度 × 概念频率权重 − ASR 置信度，
   高置信片段即使落在易混区也只标记（MARK），不替换（不 veto）。

替换决策（v2 拼音/音似通道版）::

    score(candidate) = α·pinyin_sim(t, c) + β·edit_sim(t, c) + γ·freq_w(c)
                       − δ·asr_conf(window)
    REPLACE  ⟺  (fast_path 且 score ≥ fast_thresh)          # 快速通道
             或 (trigger=low_conf 且 score ≥ conf_thresh)   # 正常通道

其中 pinyin_sim 为无声调拼音序列相似度（同音=1.0；声母/韵母其一相同记
半分的加权编辑距离归一）；edit_sim = rapidfuzz.fuzz.ratio / 100 ∈ [0,1]；
freq_w 为 log 频率权重 log1p(freq)/log1p(max_freq) ∈ (0,1]；asr_conf 为
窗口内词 prob 均值。fast_path = 最优候选与窗口逐字同音（pinyin_sim=1.0）
且字形编辑距离 ≤ dist_max —— 对应 ASR 同音单字错（瘙痒→搔痒类），
用更低阈值 fast_thresh 放行；窗口均值 prob ≥ mark_only_conf 时约束③
优先，仍只 MARK 不替换。v1 词法单通道得分 = edit_sim×freq_w − asr_conf
（α=0, β=γ：等价 β=1,γ 并入 sim×freq_w 形式不可直接对应，见
scripts/18_guard_eval.py v1 快照 data/processed/guard_eval_v1.json）。

两级 YIELD 状态（``YieldState``）：替换先置 PROVISIONAL（临时让步/临时改写），
待 LLM 慢通道 ``semantic_verify`` 返回 True 后升 CONFIRMED；本模块内
semantic_verify 恒返回 None（未启用），因此所有替换保持 PROVISIONAL。

无文件 I/O（ConceptLexicon.from_file 除外）；原始数据只读。
"""
from __future__ import annotations

import difflib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from pypinyin import Style
from pypinyin import lazy_pinyin

from .metrics.hcwer import norm_text

# ---------------------------------------------------------------------------
# 默认超参（论文 §5 表注口径；conf_thresh 可调）
# ---------------------------------------------------------------------------
CONF_LOW = 0.7          # 词 prob 低于此值 → 窗口触发候选生成（T1 低置信）
DIST_MAX = 2            # 候选编辑距离上限
MIN_CHARS = 2           # 约束①：最短实体长度（字）
CONF_THRESH = 0.6       # 替换得分阈值（可调；正常通道）
MARK_ONLY_CONF = 0.95   # 窗口均值 prob ≥ 此值的易混区命中只标记不替换
MAX_MARKS_PER_SAMPLE = 5  # 每条样本最多落盘的 MARK 数（防爆 audit log）
# v2 拼音/音似通道：得分权重（α 拼音 + β 字形 + γ 频率 − δ 置信）与快速通道阈值
W_ALPHA = 0.5           # 拼音序列相似度权重（无声调；同音=1.0）
W_BETA = 0.3            # 字形编辑相似度权重
W_GAMMA = 0.2           # 概念频率权重
W_DELTA = 1.0           # ASR 置信度惩罚
FAST_THRESH = 0.4       # 快速通道（同音+dist≤2）得分阈值，保守默认；扫描下探


# ---------------------------------------------------------------------------
# 拼音/音似工具（无声调归一；多音字取 pypinyin 首选读音）
# ---------------------------------------------------------------------------
_py_cache: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}


def pinyin_decomp(text: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """逐字拼音分解：(音节(无声调), 声母, 韵母)。非汉字原样保留为音节。

    多音字策略：取 pypinyin 首选读音（heteronym=False），声调归一化
    （Style.NORMAL 不带调号），因此「瘙痒/搔痒」(sao yang) 等同音。
    """
    hit = _py_cache.get(text)
    if hit is not None:
        return hit
    syl = tuple(lazy_pinyin(text, style=Style.NORMAL, errors=lambda x: list(x)))
    ini = tuple(lazy_pinyin(text, style=Style.INITIALS, errors=lambda x: list(x)))
    fin = tuple(lazy_pinyin(text, style=Style.FINALS, strict=False,
                            errors=lambda x: list(x)))
    out = (syl, ini, fin)
    _py_cache[text] = out
    return out


def pinyin_syllables(text: str) -> tuple[str, ...]:
    """无声调拼音音节序列（同音判定与测试用）。"""
    return pinyin_decomp(text)[0]


def _weighted_syl_dist(a: tuple[str, ...], b: tuple[str, ...],
                       a_ini: tuple[str, ...], a_fin: tuple[str, ...],
                       b_ini: tuple[str, ...], b_fin: tuple[str, ...]) -> float:
    """音节序列加权编辑距离：替换代价 0（同音）/ 0.5（声母或韵母其一相同）
    / 1.0（全不同）；插入删除 1.0。序列 ≤12 词，DP 代价可忽略。"""
    n, m = len(a), len(b)
    prev = [float(j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [float(i)] + [0.0] * m
        ai, af = a_ini[i - 1], a_fin[i - 1]
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                sub = 0.0
            elif ai == b_ini[j - 1] or af == b_fin[j - 1]:
                sub = 0.5                    # 近音：声母或韵母其一相同
            else:
                sub = 1.0
            cur[j] = min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + sub)
        prev = cur
    return prev[m]


def pinyin_sim(a: str, b: str) -> float:
    """两段文本的拼音序列相似度 ∈ [0,1]；逐字同音（无声调）= 1.0。"""
    if a == b:
        return 1.0
    sa, ia, fa = pinyin_decomp(a)
    sb, ib, fb = pinyin_decomp(b)
    if sa == sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    d = _weighted_syl_dist(sa, sb, ia, fa, ib, fb)
    return max(0.0, 1.0 - d / max(len(sa), len(sb)))


# ---------------------------------------------------------------------------
# 两级 YIELD 状态枚举（论文 M3：provisional → confirmed）
# ---------------------------------------------------------------------------
class YieldState(str, Enum):
    """替换/标记的确认状态。词法通道只产出 PROVISIONAL；CONFIRMED 需 LLM 慢通道。"""

    NONE = "none"               # 未触发 Guard
    PROVISIONAL = "provisional" # 词法通道临时改写/标记，待语义确认
    CONFIRMED = "confirmed"     # 慢通道语义确认通过（本模块不产生）


class GuardAction(str, Enum):
    """Guard 对窗口的动作。"""

    REPLACE = "replace"  # 通过阈值，执行替换
    MARK = "mark"        # 易混区命中但不替换（只标记，交慢通道/人工）
    KEEP = "keep"        # 有候选但未过阈值，保持原文


# ---------------------------------------------------------------------------
# 配置与数据结构
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GuardConfig:
    conf_low: float = CONF_LOW
    dist_max: int = DIST_MAX
    min_chars: int = MIN_CHARS
    conf_thresh: float = CONF_THRESH
    mark_only_conf: float = MARK_ONLY_CONF
    max_marks_per_sample: int = MAX_MARKS_PER_SAMPLE
    max_window_chars: int | None = None  # None → 自动 = 最长概念 + dist_max
    # v2 拼音/音似通道
    w_alpha: float = W_ALPHA             # 拼音相似度权重
    w_beta: float = W_BETA               # 字形相似度权重
    w_gamma: float = W_GAMMA             # 频率权重
    w_delta: float = W_DELTA             # ASR 置信度惩罚
    fast_thresh: float = FAST_THRESH     # 快速通道（同音+dist≤2）阈值
    enable_fast_path: bool = True        # 同音快速通道开关
    legacy_v1_scoring: bool = False      # v1 词法单通道：score=sim×freq_w−conf，
                                         # 无拼音项、无快速通道（对照臂用）


@dataclass(frozen=True)
class Candidate:
    concept: str   # 词典概念（已归一化）
    dist: int      # 与窗口片段的 Levenshtein 距离
    sim: float     # rapidfuzz.fuzz.ratio / 100 ∈ [0,1]
    freq: int      # 概念原始 freq
    freq_w: float  # log 频率权重 ∈ (0,1]
    py_sim: float = 0.0     # v2: 无声调拼音序列相似度 ∈ [0,1]
    homophone: bool = False # v2: py_sim==1.0（逐字同音）


@dataclass
class Proposal:
    """一个触发窗口 + 最优候选（未应用阈值）。"""

    c0: int                 # 窗口在归一化工作文本中的 char 起点
    c1: int                 # char 终点（右开）
    word_i: int             # 词边界下标（含）
    word_j: int             # 词边界下标（含）
    orig: str               # 原片段
    best: Candidate         # 最优候选
    score: float            # α·py_sim + β·sim + γ·freq_w − δ·asr_conf
    asr_conf_mean: float
    asr_conf_min: float
    t_start: float | None   # 窗口首词 start（秒）
    t_end: float | None     # 窗口尾词 end（秒）
    trigger: str            # "low_conf" | "confusable"
    action: GuardAction = GuardAction.KEEP
    state: YieldState = YieldState.PROVISIONAL
    fast_path: bool = False          # v2: best 同音且 dist≤dist_max
    channel: str = "none"            # v2: 判定来源 "fast" | "normal" | "none"
    cands: list[Candidate] = field(default_factory=list)  # v2: 候选快照（权重重扫用）

    def combined(self, cd: Candidate, w_alpha: float, w_beta: float,
                 w_gamma: float) -> float:
        """候选综合分（不含 ASR 置信惩罚；置信是窗口属性）。"""
        return w_alpha * cd.py_sim + w_beta * cd.sim + w_gamma * cd.freq_w

    def rescore(self, w_alpha: float, w_beta: float, w_gamma: float,
                w_delta: float, dist_max: int = DIST_MAX,
                legacy_v1: bool = False) -> None:
        """按给定权重重算 best/score/fast_path（阈值/权重网格扫描用）。
        legacy_v1=True 时使用 v1 词法单通道打分 sim×freq_w−conf（对照臂）。"""
        pool = self.cands or [self.best]
        if legacy_v1:
            self.best = max(pool, key=lambda cd: (cd.sim * cd.freq_w,
                                                  -cd.dist, cd.freq))
            self.score = self.best.sim * self.best.freq_w \
                - w_delta * self.asr_conf_mean
            self.fast_path = False
            return
        self.best = max(pool, key=lambda cd: (
            self.combined(cd, w_alpha, w_beta, w_gamma), -cd.dist, cd.freq))
        self.score = self.combined(self.best, w_alpha, w_beta, w_gamma) \
            - w_delta * self.asr_conf_mean
        self.fast_path = bool(self.best.homophone and self.best.dist <= dist_max)

    def to_audit(self, **extra) -> dict[str, Any]:
        d: dict[str, Any] = {
            "span": [self.c0, self.c1],
            "word_span": [self.word_i, self.word_j],
            "orig": self.orig,
            "new": self.best.concept,
            "dist": self.best.dist,
            "sim": round(self.best.sim, 6),
            "py_sim": round(self.best.py_sim, 6),
            "homophone": self.best.homophone,
            "freq": self.best.freq,
            "freq_w": round(self.best.freq_w, 6),
            "asr_conf_mean": round(self.asr_conf_mean, 6),
            "asr_conf_min": round(self.asr_conf_min, 6),
            "score": round(self.score, 6),
            "t_start": self.t_start,
            "t_end": self.t_end,
            "trigger": self.trigger,
            "fast_path": self.fast_path,
            "channel": self.channel,
            "action": self.action.value,
            "state": self.state.value,
            "semantic": None,   # 慢通道未启用
        }
        d.update(extra)
        return d


@dataclass
class GuardResult:
    """process() 的返回：改后文本 + 全部提案（含动作判定）。"""

    text_in: str            # 归一化工作文本
    text_out: str           # Guard 后的文本
    proposals: list[Proposal]
    n_replace: int
    n_mark: int
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# LLM 慢通道接口（预留）+ 离线判定表实现
# ---------------------------------------------------------------------------
class SemanticVerdicts:
    """semantic_verify 的离线实现：LLM 判定表（scripts/19_guard_semantic_label.py
    产出 guard_semantic_verdicts.jsonl）。

    查询优先级：(orig, concept, context) 精确命中 > (orig, concept) 多数票
    > None（未知 → 调用方按「未启用」处理，不改判）。verdict=True 表示 LLM
    接受替换（升 CONFIRMED），False 表示否决（回滚）。
    """

    def __init__(self, rows: Sequence[Mapping[str, Any]]):
        self.rows = list(rows)
        self._exact: dict[tuple[str, str, str], bool] = {}
        self._pair: dict[tuple[str, str], list[bool]] = {}
        for r in self.rows:
            v = r.get("verdict")
            if v is None:
                continue
            vb = bool(v)
            key = (str(r.get("orig", "")), str(r.get("new", "")))
            self._pair.setdefault(key, []).append(vb)
            ctx = r.get("context")
            if ctx is not None:
                self._exact[(key[0], key[1], str(ctx))] = vb

    @classmethod
    def from_file(cls, path: str | Path,
                  require_run_id: str | None = None) -> "SemanticVerdicts":
        """加载判定表。require_run_id 非空时，只接受 run_id 匹配的行
        （防止跨实验复用旧判定，如旧全集 guard_semantic_verdicts.jsonl
        无 run_id 字段 → 全部丢弃）。"""
        rows = []
        n_dropped = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if require_run_id is not None \
                        and r.get("run_id") != require_run_id:
                    n_dropped += 1
                    continue
                rows.append(r)
        st = cls(rows)
        st.run_id = require_run_id
        st.n_dropped_run_id = n_dropped
        return st

    def lookup(self, orig: str, concept: str,
               context: str | None = None) -> bool | None:
        if context is not None:
            hit = self._exact.get((orig, concept, context))
            if hit is not None:
                return hit
        votes = self._pair.get((orig, concept))
        if not votes:
            return None
        # 多数票；平票取保守（否决，回滚）
        return sum(votes) > len(votes) / 2

    def __len__(self) -> int:
        return len(self.rows)


def semantic_verify(candidate: "Candidate | str", context: str,
                    orig: str | None = None,
                    store: SemanticVerdicts | None = None) -> bool | None:
    """语义确认慢通道（LLM），论文 M3 的第二级。

    词法快通道把所有 REPLACE/MARK 置为 YieldState.PROVISIONAL；部署时由
    LLM 以 (candidate, 上下文) 判定是否升为 CONFIRMED，未通过则回滚替换。

    两种用法：
      - store=None（默认）：留空实现，恒返回 None 表示「未启用」——调用方
        必须把 None 视为“保持 provisional，不改判”，而不是 False（否决）。
      - store=SemanticVerdicts.from_file(...)：离线判定表（Qwen3-4B 批量
        预标注），按 (orig, concept, context) 查 accept/reject。
    """
    if store is None:
        return None
    concept = candidate.concept if hasattr(candidate, "concept") else str(candidate)
    if orig is None:
        return None
    return store.lookup(orig, concept, context)


# ---------------------------------------------------------------------------
# 概念词典：加载、trie 校验、SymSpell 式近邻索引
# ---------------------------------------------------------------------------
class ConceptLexicon:
    """概念词典（concepts.txt：concept\\tfreq\\tstandalone\\tsource）。

    - ``is_concept`` 用集合做 trie 等价校验（精确命中）；
    - ``candidates`` 用 SymSpell 删除索引召回 + Levenshtein 精确验证，
      返回编辑距离 ≤ dist_max 的全部概念，避免全词典扫描。
    """

    def __init__(self, concepts: Sequence[str], freqs: Mapping[str, int]):
        self.concepts = list(concepts)
        self.concept_set = frozenset(concepts)
        self.freq = {c: int(freqs.get(c, 1)) for c in self.concepts}
        maxf = max(self.freq.values(), default=1)
        self.freq_w = {
            c: math.log1p(self.freq[c]) / math.log1p(maxf) for c in self.concepts
        }
        self.max_len = max((len(c) for c in self.concepts), default=0)
        # SymSpell 式删除索引：variant(≤dist_max 次删除) -> concept 列表
        self._del_index: dict[str, list[str]] = {}
        self._index_dist = DIST_MAX
        for c in self.concepts:
            for v in self._delete_variants(c, self._index_dist):
                self._del_index.setdefault(v, []).append(c)
        self._cand_cache: dict[str, list[Candidate]] = {}

    # -- 加载 ----------------------------------------------------------
    @classmethod
    def from_file(cls, path: str | Path) -> "ConceptLexicon":
        concepts: list[str] = []
        freqs: dict[str, int] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                c = norm_text(parts[0])
                if not c:
                    continue
                fr = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
                if c not in freqs:          # 去重，保持首见顺序/频次
                    concepts.append(c)
                    freqs[c] = fr
        return cls(concepts, freqs)

    # -- trie 校验 ------------------------------------------------------
    def is_concept(self, text: str) -> bool:
        """精确命中校验（trie 等价：概念必须完整匹配，而非前缀）。"""
        return text in self.concept_set

    # -- 候选生成 -------------------------------------------------------
    @staticmethod
    def _delete_variants(s: str, n_del: int) -> set[str]:
        """s 的 0..n_del 次删除变体（去重）。概念 ≤8 字，规模可控。"""
        variants = {s}
        frontier = {s}
        for _ in range(n_del):
            nxt = set()
            for v in frontier:
                if len(v) <= 1:
                    continue
                for i in range(len(v)):
                    nxt.add(v[:i] + v[i + 1:])
            variants |= nxt
            frontier = nxt
        return variants

    def candidates(self, text: str, dist_max: int | None = None) -> list[Candidate]:
        """返回与 text 编辑距离 ≤ dist_max 的全部概念（验证后精确）。

        召回：text 的 ≤dist_max 删除变体 ∩ 概念删除索引（SymSpell 引理保证
        d≤dist_max 的概念必然被召回）；精确：逐个 Levenshtein 验证。
        """
        dm = self._index_dist if dist_max is None else min(dist_max, self._index_dist)
        key = f"{text}{dm}"
        hit = self._cand_cache.get(key)
        if hit is not None:
            return hit
        pool: set[str] = set()
        for v in self._delete_variants(text, dm):
            for c in self._del_index.get(v, ()):  # 召回
                if abs(len(c) - len(text)) <= dm:
                    pool.add(c)
        out: list[Candidate] = []
        for c in pool:
            d = Levenshtein.distance(text, c, score_cutoff=dm)
            if d <= dm:
                ps = pinyin_sim(text, c)
                out.append(Candidate(
                    concept=c, dist=d,
                    sim=fuzz.ratio(text, c) / 100.0,
                    freq=self.freq.get(c, 1),
                    freq_w=self.freq_w.get(c, 0.0),
                    py_sim=ps,
                    homophone=ps >= 1.0,
                ))
        out.sort(key=lambda x: (x.dist, -x.freq))
        self._cand_cache[key] = out
        return out


# ---------------------------------------------------------------------------
# Guard 本体
# ---------------------------------------------------------------------------
class LexicalGuard:
    """词法快通道 Guard。用法::

        lex = ConceptLexicon.from_file("data/processed/concepts.txt")
        guard = LexicalGuard(lex)
        res = guard.process(hyp_text, words)          # 默认阈值
        res2 = guard.apply(result_text, proposals, conf_thresh=0.0)  # 扫描
    """

    def __init__(self, lexicon: ConceptLexicon, config: GuardConfig | None = None):
        self.lex = lexicon
        self.cfg = config or GuardConfig()
        self._max_win = (self.cfg.max_window_chars
                         or self.lex.max_len + self.cfg.dist_max)

    # -- 词边界映射 ------------------------------------------------------
    def _word_spans(self, text: str, words: Sequence[Mapping[str, Any]]
                    ) -> tuple[str, list[tuple[int, int]], list[Mapping[str, Any]], bool]:
        """归一化 text 与词表，把词边界映射到归一化文本坐标。

        返回 (T, spans, kept_words, exact)：T 为归一化工作文本；
        spans[i] = (c0, c1) 为第 i 个保留词的 char 区间；exact=False 表示
        词拼接 ≠ norm_text(text)，已用 difflib 投影（个别词可能错位退化为
        最近等块边界，调用方自行计数）。
        """
        kept = []
        for w in words:
            nw = norm_text(str(w.get("w", "")))
            if nw:
                kept.append({"w": nw, "prob": float(w.get("prob", 1.0)),
                             "start": w.get("start"), "end": w.get("end")})
        S = "".join(w["w"] for w in kept)
        T = norm_text(text)
        if S == T:
            spans: list[tuple[int, int]] = []
            o = 0
            for w in kept:
                spans.append((o, o + len(w["w"])))
                o += len(w["w"])
            return T, spans, kept, True
        # 投影路径：S 坐标 → T 坐标
        sm = difflib.SequenceMatcher(a=S, b=T, autojunk=False)
        smap: dict[int, int] = {}
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    smap[i1 + k] = j1 + k
        spans = []
        o = 0
        for w in kept:
            a, b = o, o + len(w["w"])
            o = b
            mapped = [smap[k] for k in range(a, b) if k in smap]
            if mapped:
                spans.append((mapped[0], mapped[-1] + 1))
            else:  # 词无法映射 → 退化为空跨度（窗口将跳过该词）
                spans.append((a if a <= len(T) else len(T),
                              a if a <= len(T) else len(T)))
        return T, spans, kept, False

    # -- 提案生成（与阈值无关，可复用于阈值扫描） -------------------------
    def propose(self, text: str, words: Sequence[Mapping[str, Any]]
                ) -> tuple[str, list[Proposal], dict[str, Any]]:
        """枚举词边界对齐窗口，返回 (工作文本, 提案列表, meta)。

        触发规则：
          T1 low_conf   —— 窗口内最小词 prob < conf_low；
          T2 confusable —— 窗口不是概念、但词典内存在 dist≤dist_max 的近邻
                           （易混区）。T2-only 且窗口均值 prob ≥ mark_only_conf
                           的提案直接定 MARK（约束③：高置信命中只标记不 veto）。
          v2 快速通道   —— 最优候选与窗口逐字同音（py_sim=1.0）且 dist≤dist_max
                           的提案置 fast_path=True，apply 中以更低阈值
                           fast_thresh 放行（同音单字错，瘙痒→搔痒类）；
                           约束③优先：≥mark_only_conf 的高置信窗口仍只 MARK。
        """
        cfg = self.cfg
        T, spans, kept, exact = self._word_spans(text, words)
        proposals: list[Proposal] = []
        n = len(kept)
        for i in range(n):
            for j in range(i, n):
                c0, c1 = spans[i][0], spans[j][1]
                if c1 <= c0:
                    continue
                t = T[c0:c1]
                if len(t) < cfg.min_chars:
                    continue
                if len(t) > self._max_win:
                    break
                if self.lex.is_concept(t):
                    continue                       # 已是合法概念 → 不动
                probs = [kept[k]["prob"] for k in range(i, j + 1)]
                minp = min(probs)
                meanp = sum(probs) / len(probs)
                trig1 = minp < cfg.conf_low
                # T2/同音检测需要候选索引；v1 对 len<3 的非低置信窗口跳过省时，
                # v2 快速通道需要发现 2 字同音错，启用 fast_path 时不再跳过
                if not trig1 and len(t) < 3 and not cfg.enable_fast_path:
                    continue
                cands = self.lex.candidates(t, cfg.dist_max)
                if not cands:
                    continue
                trigger = "low_conf" if trig1 else "confusable"
                prop = Proposal(
                    c0=c0, c1=c1, word_i=i, word_j=j, orig=t, best=cands[0],
                    score=0.0, asr_conf_mean=meanp, asr_conf_min=minp,
                    t_start=kept[i]["start"], t_end=kept[j]["end"],
                    trigger=trigger, cands=list(cands),
                )
                prop.rescore(cfg.w_alpha, cfg.w_beta, cfg.w_gamma,
                             cfg.w_delta, cfg.dist_max,
                             legacy_v1=cfg.legacy_v1_scoring)
                if not trig1 and meanp >= cfg.mark_only_conf:
                    prop.action = GuardAction.MARK   # 高置信易混区：只标记
                proposals.append(prop)
        # MARK 数量封顶（按得分取 top-k），防止碎片化断句的标记爆炸
        marks = [p for p in proposals if p.action == GuardAction.MARK]
        if len(marks) > cfg.max_marks_per_sample:
            marks.sort(key=lambda p: -p.score)
            keep = set(id(p) for p in marks[:cfg.max_marks_per_sample])
            proposals = [p for p in proposals
                         if p.action != GuardAction.MARK or id(p) in keep]
        meta = {"n_words": n, "text_word_exact": exact, "n_proposals": len(proposals)}
        return T, proposals, meta

    # -- 替换决策与文本改写 ------------------------------------------------
    def apply(self, T: str, proposals: Sequence[Proposal],
              conf_thresh: float | None = None,
              fast_thresh: float | None = None,
              weights: tuple[float, float, float, float] | None = None,
              enable_fast_path: bool | None = None,
              semantic: "SemanticVerdicts | None" = None,
              ) -> tuple[str, list[Proposal]]:
        """双通道阈值判定 + 贪心去重叠地应用到文本。

        通道：
          fast   —— fast_path（best 同音且 dist≤dist_max）且 score≥fast_thresh；
          normal —— trigger=low_conf 且 score≥conf_thresh。
        MARK 提案永不改文本（约束③优先，同音高置信窗口也只标记）；
        REPLACE 提案置 PROVISIONAL（待慢通道确认）。
        weights=(α,β,γ,δ) 非空时先对全部提案 rescore（阈值/权重网格扫描用）。
        semantic 非空时启用慢通道：判定表否决（False）的替换回滚
        （action 还原 KEEP，channel 记 "semantic_reject"）；None（未判定）
        保持 PROVISIONAL 不改判。
        返回 (改写后文本, 被判定为 REPLACE 的提案列表)。
        """
        cfg = self.cfg
        th = cfg.conf_thresh if conf_thresh is None else conf_thresh
        fth = cfg.fast_thresh if fast_thresh is None else fast_thresh
        fast_on = cfg.enable_fast_path if enable_fast_path is None else enable_fast_path
        if weights is not None:
            wa, wb, wg, wd = weights
            for p in proposals:
                p.rescore(wa, wb, wg, wd, cfg.dist_max,
                          legacy_v1=cfg.legacy_v1_scoring)
        # 重置非 MARK 提案的判定，保证同一批提案可重复用于阈值扫描
        for p in proposals:
            p.channel = "none"
            if p.action != GuardAction.MARK:
                p.action = GuardAction.KEEP
                p.state = YieldState.PROVISIONAL
        fires: list[Proposal] = []
        for p in proposals:
            if p.action == GuardAction.MARK:
                continue
            if fast_on and p.fast_path and p.score >= fth:
                p.channel = "fast"             # 同音快速通道（低阈值）
                fires.append(p)
            elif p.trigger == "low_conf" and p.score >= th:
                p.channel = "normal"           # 正常通道（低置信 + 高阈值）
                fires.append(p)
        fires.sort(key=lambda p: (-p.score, p.c0))
        used: list[tuple[int, int]] = []
        accepted: list[Proposal] = []
        for p in fires:
            if any(not (p.c1 <= a or p.c0 >= b) for a, b in used):
                p.channel = "none"
                continue                       # 与已接受替换重叠 → 跳过
            used.append((p.c0, p.c1))
            p.action = GuardAction.REPLACE
            p.state = YieldState.PROVISIONAL   # 词法通道只产出 provisional
            accepted.append(p)
        # 慢通道语义确认：否决的替换回滚（不改成 CONFIRMED——那是部署态语义，
        # 离线评测里 accept=True 仅表示"保留替换"）
        if semantic is not None:
            kept: list[Proposal] = []
            for p in accepted:
                ctx = T[max(0, p.c0 - 100):p.c1 + 100]
                v = semantic_verify(p.best, ctx, orig=p.orig, store=semantic)
                if v is False:
                    p.action = GuardAction.KEEP
                    p.channel = "semantic_reject"
                    continue
                kept.append(p)
            accepted = kept
        out = T
        for p in sorted(accepted, key=lambda p: -p.c0):   # 从右往左替换
            out = out[:p.c0] + p.best.concept + out[p.c1:]
        return out, accepted

    def process(self, text: str, words: Sequence[Mapping[str, Any]],
                conf_thresh: float | None = None,
                fast_thresh: float | None = None) -> GuardResult:
        """propose + apply 的便捷封装（单阈值）。"""
        T, proposals, meta = self.propose(text, words)
        out, accepted = self.apply(T, proposals, conf_thresh,
                                   fast_thresh=fast_thresh)
        n_mark = sum(1 for p in proposals if p.action == GuardAction.MARK)
        meta["n_fast"] = sum(1 for p in accepted if p.channel == "fast")
        meta["n_normal"] = sum(1 for p in accepted if p.channel == "normal")
        return GuardResult(text_in=T, text_out=out, proposals=list(proposals),
                           n_replace=len(accepted), n_mark=n_mark, meta=meta)


# ---------------------------------------------------------------------------
# 便捷入口
# ---------------------------------------------------------------------------
def load_guard(concepts_path: str | Path,
               config: GuardConfig | None = None) -> LexicalGuard:
    """从 concepts.txt 直接构建 Guard。"""
    return LexicalGuard(ConceptLexicon.from_file(concepts_path), config)
