# -*- coding: utf-8 -*-
"""HC-WER Guard v2 拼音/音似通道单元测试（合成例，无 pytest 依赖）。

直接运行： .venv\\Scripts\\python.exe tests\\test_guard_pinyin.py

覆盖拼音通道的关键行为（同音单字错是 v1 诊断中唯一可修复错误类型）：
  1  test_homophone_capture_fast_channel  同音单字错（搔痒→瘙痒）被快速通道捕获
  2  test_tone_normalization              声调归一：无声调序列下同音=1.0
  3  test_polyphone_strategy              多音字取首选读音（率→lv，非 shuai）
  4  test_near_homophone_partial_credit   声母/韵母其一相同记半分（近音次级分）
  5  test_fast_path_threshold_gating      fast 提案由 fast_thresh 而非 conf_thresh 判定
  6  test_fast_path_respects_mark_only    约束③优先：高置信同音窗口仍只 MARK
  7  test_rescore_weights                 apply(weights=...) 重算得分并改变判定
  8  test_homophone_non_lowconf_trigger   非低置信窗口的同音候选经快速通道放行
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mmedfd.guard import (ConceptLexicon, GuardAction, GuardConfig,
                          LexicalGuard, YieldState, pinyin_sim,
                          pinyin_syllables)

PASS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    PASS.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail if not cond else ''}")
    assert cond, f"{name}: {detail}"


def mk_lexicon() -> ConceptLexicon:
    table = {"瘙痒": 187, "皮肤": 550, "大便": 89, "腹泻": 60,
             "腹痛": 300, "心率": 100, "心律": 50, "检查": 500}
    return ConceptLexicon(list(table), table)


def mk_words(specs: list[tuple[str, float]]) -> list[dict]:
    return [{"w": w, "start": round(0.1 * i, 2), "end": round(0.1 * (i + 1), 2),
             "prob": p} for i, (w, p) in enumerate(specs)]


# ---------------------------------------------------------------------------
def test_homophone_capture_fast_channel() -> None:
    """同音单字错（搔痒→瘙痒，sao yang 全同音，dist=1）：v1 字形通道得分
    上限低，v2 快速通道应高分捕获。"""
    guard = LexicalGuard(mk_lexicon())
    words = mk_words([("腿上", 0.9), ("搔痒", 0.45)])
    _, props, _ = guard.propose("腿上搔痒", words)
    p = next(p for p in props if p.orig == "搔痒")
    check("homophone.rank1", p.best.concept == "瘙痒", p.best.concept)
    check("homophone.py_sim_1", p.best.py_sim == 1.0 and p.best.homophone)
    check("homophone.fast_flag", p.fast_path and p.best.dist == 1)
    res = guard.process("腿上搔痒", words, conf_thresh=0.6, fast_thresh=0.3)
    check("homophone.replaced", res.text_out == "腿上瘙痒" and res.n_replace == 1,
          res.text_out)
    fast = [p for p in res.proposals if p.action == GuardAction.REPLACE]
    check("homophone.channel_fast", bool(fast) and fast[0].channel == "fast"
          and fast[0].state == YieldState.PROVISIONAL)
    check("homophone.meta_counts", res.meta.get("n_fast") == 1)


def test_tone_normalization() -> None:
    """无声调归一：妈(mā)/马(mǎ)、瘙(sào)/搔(sāo) 声调不同但序列相同。"""
    check("tone.ma", pinyin_syllables("妈") == pinyin_syllables("马") == ("ma",))
    check("tone.sao", pinyin_syllables("瘙痒") == pinyin_syllables("搔痒"))
    check("tone.sim_1", pinyin_sim("瘙痒", "搔痒") == 1.0)
    check("tone.sim_1_four", pinyin_sim("妈麻马骂", "骂马麻妈") == 1.0)


def test_polyphone_strategy() -> None:
    """多音字策略：取 pypinyin 首选读音（heteronym=False）。率 首选 lǜ
    （非 shuài），故心率/心律/心绿无声调下同音。"""
    check("polyphone.lv_first", pinyin_syllables("率") == ("lv",))
    check("polyphone.xinlv_homophone",
          pinyin_syllables("心率") == pinyin_syllables("心律") == ("xin", "lv"))
    # 端到端：心绿 的两个同音候选由频率定胜负（心率 100 > 心律 50）
    guard = LexicalGuard(mk_lexicon())
    words = mk_words([("心绿", 0.3)])
    _, props, _ = guard.propose("心绿", words)
    p = next(p for p in props if p.orig == "心绿")
    check("polyphone.freq_tiebreak", p.best.concept == "心率", p.best.concept)


def test_near_homophone_partial_credit() -> None:
    """近音次级分：声母或韵母其一相同 → 替换代价 0.5；全不同 → 1.0。"""
    check("near.same_final", abs(pinyin_sim("东", "通") - 0.5) < 1e-9)   # ong 同
    check("near.disjoint", pinyin_sim("东", "西") == 0.0)
    # 抬便(tai bian)/排便(pai bian)：韵母 ai 同 → 1 − 0.5/2 = 0.75
    check("near.tai_pai", abs(pinyin_sim("抬便", "排便") - 0.75) < 1e-9)
    # 拉似状(la shi zhuang)/拉丝状(la si zhuang)：shi/si 韵母 i 同 → 1−0.5/3
    check("near.lasi", abs(pinyin_sim("拉似状", "拉丝状") - (1 - 0.5 / 3)) < 1e-9)


def test_fast_path_threshold_gating() -> None:
    """fast 提案的放行由 fast_thresh 控制，与 conf_thresh 相互独立。"""
    guard = LexicalGuard(mk_lexicon())
    words = mk_words([("腿上", 0.9), ("搔痒", 0.45)])   # score ≈ 0.366
    # fast_thresh 高于得分 → 不动
    res_hi = guard.process("腿上搔痒", words, conf_thresh=0.6, fast_thresh=0.45)
    check("gating.above_fast", res_hi.n_replace == 0
          and res_hi.text_out == res_hi.text_in)
    # fast_thresh 低于得分 → 放行，即使 conf_thresh 高达 0.6（score<0.6）
    res_lo = guard.process("腿上搔痒", words, conf_thresh=0.6, fast_thresh=0.3)
    check("gating.below_fast", res_lo.n_replace == 1
          and "瘙痒" in res_lo.text_out)


def test_fast_path_respects_mark_only() -> None:
    """约束③优先于快速通道：窗口均值 prob ≥ mark_only_conf 的同音命中仍只
    MARK 不替换。"""
    guard = LexicalGuard(mk_lexicon())
    words = mk_words([("腿上", 0.99), ("搔痒", 0.99)])
    res = guard.process("腿上搔痒", words, conf_thresh=-99.0, fast_thresh=-99.0)
    check("mark.no_replace", res.n_replace == 0 and res.text_out == res.text_in,
          res.text_out)
    marks = [p for p in res.proposals if p.action == GuardAction.MARK]
    check("mark.marked_homophone", any(p.orig == "搔痒" and p.fast_path
                                       for p in marks))


def test_rescore_weights() -> None:
    """apply(weights=(α,β,γ,δ)) 重算得分：α=0 时同音优势消失，判定随之改变。"""
    guard = LexicalGuard(mk_lexicon())
    words = mk_words([("腿上", 0.9), ("搔痒", 0.45)])
    T, props, _ = guard.propose("腿上搔痒", words)
    p = next(p for p in props if p.orig == "搔痒")
    # 拼音权重归零（α=0,β=1,γ=0,δ=1）：score = 0.5 − 0.45 = 0.05 < 0.3
    out, acc = guard.apply(T, props, conf_thresh=0.6, fast_thresh=0.3,
                           weights=(0.0, 1.0, 0.0, 1.0))
    check("rescore.alpha0_no_fire", len(acc) == 0 and out == T,
          f"score={p.score:.3f}")
    # 拼音权重拉满（α=1,β=0,γ=0,δ=1）：score = 1.0 − 0.45 = 0.55 ≥ 0.3
    out2, acc2 = guard.apply(T, props, conf_thresh=0.6, fast_thresh=0.3,
                             weights=(1.0, 0.0, 0.0, 1.0))
    check("rescore.alpha1_fire", len(acc2) == 1 and "瘙痒" in out2,
          f"score={p.score:.3f}")


def test_homophone_non_lowconf_trigger() -> None:
    """非低置信（confusable-only）窗口的同音候选也可经快速通道放行——
    v1 此类窗口永不替换，v2 快速通道覆盖 ASR 自信型同音错。"""
    guard = LexicalGuard(mk_lexicon())
    words = mk_words([("腿上", 0.9), ("搔痒", 0.75)])   # prob 0.75 ≥ conf_low
    _, props, _ = guard.propose("腿上搔痒", words)
    p = next(p for p in props if p.orig == "搔痒")
    check("nonlow.trigger_confusable", p.trigger == "confusable"
          and p.fast_path)
    # score = 0.5+0.15+0.166−0.75 ≈ 0.066：conf_thresh=0.6 不可及，
    # 快速通道低阈值放行
    res = guard.process("腿上搔痒", words, conf_thresh=0.6, fast_thresh=0.0)
    check("nonlow.fast_replace", res.n_replace == 1
          and "瘙痒" in res.text_out, f"{res.text_out} score={p.score:.3f}")
    # 关闭快速通道后同一窗口不再替换（fast 是新增触发面）
    cfg = GuardConfig(enable_fast_path=False)
    guard_off = LexicalGuard(mk_lexicon(), cfg)
    res_off = guard_off.process("腿上搔痒", words, conf_thresh=0.6,
                                fast_thresh=0.0)
    check("nonlow.disabled_no_fire", res_off.n_replace == 0
          and res_off.text_out == res_off.text_in)


ALL = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    print(f"run {len(ALL)} guard-pinyin unit tests")
    for fn in ALL:
        print(fn.__name__)
        fn()
    n_ok = sum(1 for _, ok in PASS if ok)
    print(f"\n{n_ok}/{len(PASS)} checks passed")
    if n_ok != len(PASS):
        sys.exit(1)
    print("ALL PASS")
