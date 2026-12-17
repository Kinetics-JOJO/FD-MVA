# -*- coding: utf-8 -*-
"""HC-WER Guard（M3 词法快通道）单元测试（合成例，无 pytest 依赖）。

直接运行： .venv\\Scripts\\python.exe tests\\test_guard.py

覆盖 EXPERIMENT_PLAN §1.6 / §5.3 要求的关键行为：
  1  test_correct_replacement        低置信近形片段被正确替换（负胀→腹胀）
  2  test_spec_default_threshold     论文默认 conf_thresh=0.6 下不误动
  3  test_high_conf_mark_only        高置信易混区只 MARK 不替换（约束③）
  4  test_word_boundary_constraint   窗口必须对齐词边界（约束②）
  5  test_min_length_constraint      单字片段不触发（约束①）
  6  test_trie_validation            候选必为合法概念；前缀不算命中
  7  test_confidence_weighting       同片段低置信 → 得分更高（约束③加权）
  8  test_freq_weighting             等距候选中高频概念优先
  9  test_empty_concepts             空词典不崩、不改文本
 10  test_empty_words                空词表不崩、不改文本
 11  test_semantic_verify_stub       慢通道接口返回 None（未启用）
 12  test_audit_fields               audit 记录字段齐全、provisional 状态
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mmedfd.guard import (CONF_THRESH, ConceptLexicon, GuardAction,
                          GuardConfig, LexicalGuard, YieldState,
                          semantic_verify)

PASS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    PASS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail if not cond else ''}")
    assert cond, f"{name}: {detail}"


def mk_lexicon() -> ConceptLexicon:
    table = {"心绞痛": 100, "心律失常": 80, "腹胀": 50, "腹泻": 60,
             "布洛芬": 200, "睡前": 10, "检查": 500, "症状": 400,
             "甲状腺": 90, "伴有疼痛": 70, "心率": 100, "心律": 50,
             "腹痛": 300, "腹诊": 20}
    return ConceptLexicon(list(table), table)


def mk_words(specs: list[tuple[str, float]]) -> list[dict]:
    """(token, prob) → faster-whisper 风格 words，时间戳顺序 0.1s/词。"""
    return [{"w": w, "start": round(0.1 * i, 2), "end": round(0.1 * (i + 1), 2),
             "prob": p} for i, (w, p) in enumerate(specs)]


# ---------------------------------------------------------------------------
def test_correct_replacement() -> None:
    guard = LexicalGuard(mk_lexicon())
    words = mk_words([("我", 0.99), ("负", 0.40), ("胀", 0.42),
                      ("怎", 0.9), ("么", 0.9), ("办", 0.9)])
    res = guard.process("我负胀怎么办", words, conf_thresh=-0.2)
    repl = [p for p in res.proposals if p.action == GuardAction.REPLACE]
    check("correct_replacement.fired", res.n_replace == 1)
    check("correct_replacement.fixed", "腹胀" in res.text_out
          and "负胀" not in res.text_out, res.text_out)
    check("correct_replacement.target", bool(repl)
          and repl[0].best.concept == "腹胀"
          and repl[0].state == YieldState.PROVISIONAL)


def test_spec_default_threshold() -> None:
    guard = LexicalGuard(mk_lexicon())
    assert guard.cfg.conf_thresh == CONF_THRESH == 0.6
    words = mk_words([("我", 0.99), ("负", 0.40), ("胀", 0.42)])
    res = guard.process("我负胀", words)   # 默认 0.6
    check("spec_default.no_fire", res.n_replace == 0
          and res.text_out == res.text_in)


def test_high_conf_mark_only() -> None:
    guard = LexicalGuard(mk_lexicon())
    # 高置信非概念片段，存在近邻概念（败有疼痛→伴有疼痛 d=1）
    words = mk_words([("败有疼痛", 0.99), ("怎么办", 0.99)])
    res = guard.process("败有疼痛怎么办", words, conf_thresh=-10.0)  # 阈值极宽
    check("high_conf.no_replace", res.n_replace == 0
          and res.text_out == res.text_in, res.text_out)
    marks = [p for p in res.proposals if p.action == GuardAction.MARK]
    check("high_conf.marked", any(p.orig == "败有疼痛" for p in marks))
    check("high_conf.mark_state", all(p.state == YieldState.PROVISIONAL
                                      for p in marks))


def test_word_boundary_constraint() -> None:
    guard = LexicalGuard(mk_lexicon())
    # 「x甲状腺」是一个词：子串「甲状腺」不是词边界 → 不得作为 orig
    words = mk_words([("x甲状腺", 0.30)])
    _, props, _ = guard.propose("x甲状腺", words)
    spans = {(p.c0, p.c1) for p in props}
    check("boundary.only_full_word", all(c0 == 0 and c1 == 4 for c0, c1 in spans),
          str(spans))
    check("boundary.no_mid_word_orig", all(p.orig != "甲状腺" for p in props))
    # 对照：拆成两个词后「甲状腺」是合法边界，但它本身是概念 → 仍不动
    words2 = mk_words([("x", 0.3), ("甲状腺", 0.3)])
    _, props2, _ = guard.propose("x甲状腺", words2)
    check("boundary.exact_concept_untouched",
          all(p.orig != "甲状腺" for p in props2))


def test_min_length_constraint() -> None:
    guard = LexicalGuard(mk_lexicon())
    words = mk_words([("腹", 0.2), ("疼", 0.2), ("怎么办", 0.9)])
    _, props, _ = guard.propose("腹疼怎么办", words)
    check("minlen.no_single_char", all(len(p.orig) >= 2 for p in props))
    res = guard.process("腹疼怎么办", words, conf_thresh=-0.5)
    check("minlen.two_char_ok", res.n_replace >= 1 and "腹痛" in res.text_out,
          res.text_out)


def test_trie_validation() -> None:
    lex = mk_lexicon()
    check("trie.exact", lex.is_concept("甲状腺"))
    check("trie.prefix_not_hit", not lex.is_concept("甲状"))     # 前缀≠命中
    check("trie.superstring_not_hit", not lex.is_concept("甲状腺右"))
    cands = lex.candidates("腹疼", 2)
    check("trie.candidates_legal", bool(cands)
          and all(c.concept in lex.concept_set for c in cands))
    check("trie.dist_cutoff", all(c.dist <= 2 for c in cands)
          and any(c.concept == "腹痛" for c in cands))


def test_confidence_weighting() -> None:
    guard = LexicalGuard(mk_lexicon())
    w_low = mk_words([("败有疼痛", 0.40)])
    w_mid = mk_words([("败有疼痛", 0.65)])
    _, p_low, _ = guard.propose("败有疼痛怎么办", w_low + mk_words([("怎么办", 0.9)]))
    _, p_mid, _ = guard.propose("败有疼痛怎么办", w_mid + mk_words([("怎么办", 0.9)]))
    s_low = next(p.score for p in p_low if p.orig == "败有疼痛")
    s_mid = next(p.score for p in p_mid if p.orig == "败有疼痛")
    check("conf_weight.lower_conf_higher_score", s_low > s_mid,
          f"{s_low} vs {s_mid}")
    # 得分公式复核（v2）：score = α·py_sim + β·sim + γ·freq_w − δ·mean_prob
    p = next(p for p in p_low if p.orig == "败有疼痛")
    cfg = guard.cfg
    expect = (cfg.w_alpha * p.best.py_sim + cfg.w_beta * p.best.sim
              + cfg.w_gamma * p.best.freq_w - cfg.w_delta * p.asr_conf_mean)
    check("conf_weight.formula", abs(p.score - expect) < 1e-9)


def test_freq_weighting() -> None:
    guard = LexicalGuard(mk_lexicon())
    # 心绿 与 心率(freq 100)/心律(freq 50) 均 d=1、sim 相同 → 高频优先
    words = mk_words([("心绿", 0.3)])
    _, props, _ = guard.propose("心绿", words)
    p = next(p for p in props if p.orig == "心绿")
    check("freq_weight.prefer_common", p.best.concept == "心率",
          p.best.concept)
    check("freq_weight.freq_w_monotone",
          guard.lex.freq_w["心率"] > guard.lex.freq_w["心律"])


def test_empty_concepts() -> None:
    guard = LexicalGuard(ConceptLexicon([], {}))
    words = mk_words([("什", 0.1), ("么", 0.1)])
    res = guard.process("什么", words, conf_thresh=-99.0)
    check("empty_concepts.no_crash", res.n_replace == 0
          and res.text_out == res.text_in and not res.proposals)


def test_empty_words() -> None:
    guard = LexicalGuard(mk_lexicon())
    res = guard.process("", [], conf_thresh=-99.0)
    check("empty_words.passthrough", res.text_in == "" and res.text_out == ""
          and res.n_replace == 0)


def test_semantic_verify_stub() -> None:
    check("semantic.none_means_disabled",
          semantic_verify("腹胀", "我腹胀怎么办") is None)


def test_audit_fields() -> None:
    guard = LexicalGuard(mk_lexicon())
    words = mk_words([("我", 0.99), ("负", 0.40), ("胀", 0.42)])
    res = guard.process("我负胀", words, conf_thresh=-0.2)
    repl = [p for p in res.proposals if p.action == GuardAction.REPLACE]
    check("audit.has_replace", len(repl) == 1)
    if repl:
        a = repl[0].to_audit(chat_id="c1", file_id="f1")
        need = {"orig", "new", "span", "word_span", "score", "sim", "freq_w",
                "asr_conf_mean", "t_start", "t_end", "trigger", "action",
                "state", "semantic"}
        check("audit.fields", need <= set(a), str(need - set(a)))
        check("audit.values", a["orig"] == "负胀" and a["new"] == "腹胀"
              and a["action"] == "replace" and a["state"] == "provisional"
              and a["semantic"] is None
              and a["t_start"] == 0.1 and a["t_end"] == 0.3)


ALL = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    print(f"run {len(ALL)} guard unit tests")
    for fn in ALL:
        print(fn.__name__)
        fn()
    n_ok = sum(1 for _, ok in PASS if ok)
    print(f"\n{n_ok}/{len(PASS)} checks passed")
    if n_ok != len(PASS):
        sys.exit(1)
    print("ALL PASS")
