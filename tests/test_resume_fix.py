# -*- coding: utf-8 -*-
"""test_resume_fix.py — resume-after-yield 外层规则单测。

跑法：conda\\fdmva\\python.exe scripts\\rebuild\\test_resume_fix.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mmedfd.eval.closed_loop import (ClosedObs, LexiconYieldController,
                                     ResumeAfterYieldWrapper)


class StubBase:
    """记录调用、动作可编程的底层控制器桩。"""
    name = "stub"

    def __init__(self, action="LISTEN"):
        self.fixed = action
        self.calls = 0

    def act(self, obs):
        self.calls += 1
        return self.fixed


def obs(**kw):
    base = dict(t=1.0, v_t=0, r_t=0.0, playback_state="IDLE",
                pending_chars=0, silence_s=2.0)
    base.update(kw)
    return ClosedObs(**base)


class TestResumeAfterYield(unittest.TestCase):
    def test_resume_after_stopped_with_fresh_buffer(self):
        """STOPPED→新缓冲载入（契约转为 IDLE）+ 静默≥0.8s → 强制 SPEAK。"""
        w = ResumeAfterYieldWrapper(StubBase("LISTEN"))
        self.assertEqual(w.act(obs(playback_state="IDLE", pending_chars=40,
                                   silence_s=0.8)), "SPEAK")
        self.assertEqual(w.act(obs(playback_state="STOPPED", pending_chars=40,
                                   silence_s=1.2)), "SPEAK")

    def test_resume_after_yielded(self):
        w = ResumeAfterYieldWrapper(StubBase("LISTEN"))
        self.assertEqual(w.act(obs(playback_state="YIELDED", pending_chars=30,
                                   silence_s=0.9)), "SPEAK")

    def test_patient_voice_returns_control(self):
        """患者重新发声：交还底层（底层 YIELD 必须生效）。"""
        w = ResumeAfterYieldWrapper(StubBase("YIELD"))
        self.assertEqual(w.act(obs(v_t=1, playback_state="YIELDED",
                                   pending_chars=30, silence_s=2.0)), "YIELD")

    def test_new_redflag_returns_control(self):
        """新红旗（r_t=1）：交还底层，底层 YIELD 生效（可再次停）。"""
        w = ResumeAfterYieldWrapper(StubBase("YIELD"))
        self.assertEqual(w.act(obs(r_t=1.0, playback_state="IDLE",
                                   pending_chars=30, silence_s=2.0)), "YIELD")
        # 底层不 YIELD 时也不许强制开口
        w2 = ResumeAfterYieldWrapper(StubBase("LISTEN"))
        self.assertEqual(w2.act(obs(r_t=1.0, playback_state="IDLE",
                                    pending_chars=30, silence_s=2.0)),
                         "LISTEN")

    def test_empty_buffer_no_forced_speak(self):
        """缓冲为空不强制开口。"""
        w = ResumeAfterYieldWrapper(StubBase("LISTEN"))
        self.assertEqual(w.act(obs(playback_state="IDLE", pending_chars=0,
                                   silence_s=5.0)), "LISTEN")

    def test_below_silence_threshold_no_forced_speak(self):
        """静默 <0.8s 不强制。"""
        w = ResumeAfterYieldWrapper(StubBase("LISTEN"))
        self.assertEqual(w.act(obs(playback_state="YIELDED", pending_chars=30,
                                   silence_s=0.4)), "LISTEN")

    def test_wrapper_only_changes_target_case(self):
        """其余情形与底层一致（无侧漏）。"""
        base = StubBase("THINK")
        w = ResumeAfterYieldWrapper(base)
        self.assertEqual(w.act(obs(playback_state="SPEAKING",
                                   pending_chars=30, silence_s=2.0)), "THINK")

    def test_integration_with_lexicon_controller(self):
        """包真实词典臂：静默恢复，患者发声即交还。"""
        w = ResumeAfterYieldWrapper(LexiconYieldController())
        self.assertEqual(w.act(obs(playback_state="YIELDED", pending_chars=30,
                                   silence_s=1.0)), "SPEAK")
        self.assertEqual(w.act(obs(v_t=1, playback_state="YIELDED",
                                   pending_chars=30, silence_s=1.0)), "LISTEN")


if __name__ == "__main__":
    unittest.main(verbosity=2)
