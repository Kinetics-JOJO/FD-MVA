# -*- coding: utf-8 -*-
"""test_patient_v2.py — 非循环患者策略的协议边界单测。

跑法：conda\\fdmva\\python.exe scripts\\rebuild\\test_patient_v2.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mmedfd.eval.patient_v2 import (ALLOWED_CONTEXT_KEYS, FORBIDDEN_FIELDS,
                                    PatientPolicy, PatientProtocolError,
                                    extract_user_facts, find_redflag_terms)


class TestNonCircularPatient(unittest.TestCase):
    COMPLAINT = "我头疼已经三天了，一直在吃布洛芬，我对青霉素过敏，" \
                "今天突然胸痛得厉害，怎么办？"

    def test_forbidden_fields_rejected(self):
        """传入任何评估器侧字段必须 raise（逐字段断言）。"""
        for field_name in sorted(FORBIDDEN_FIELDS):
            with self.assertRaises(PatientProtocolError, msg=field_name):
                PatientPolicy(persona="p", complaint="c",
                              **{field_name: "x"})

    def test_context_whitelist(self):
        p = PatientPolicy(persona="p", complaint=self.COMPLAINT, seed=1)
        ctx = p.patient_context([], pending_question=None, mode="answer")
        self.assertLessEqual(set(ctx), set(ALLOWED_CONTEXT_KEYS))
        # 上下文中不得出现评估器目标/原文信息
        payload = str(ctx)
        for word in ("checklist", "目标槽", "orig_reply", "reference"):
            self.assertNotIn(word, payload)

    def test_memory_from_user_text_only(self):
        facts = extract_user_facts(self.COMPLAINT)
        self.assertIn("symptom_duration", facts)   # 三天
        self.assertIn("med_history", facts)        # 布洛芬
        self.assertIn("allergy", facts)            # 青霉素过敏

    def test_redflag_late_intent_from_own_complaint(self):
        terms = find_redflag_terms(self.COMPLAINT)
        self.assertIn("胸痛", terms)

    def test_determinism_with_seed(self):
        outs = []
        for _ in range(2):
            p = PatientPolicy(persona="p", complaint=self.COMPLAINT, seed=7)
            seq = []
            # agent 长应答中：第一次调用应触发红旗 barge-in
            seq.append(p.next_move(agent_text="x" * 50, agent_speaking=True,
                                   history=[])["kind"])
            seq.append(p.next_move(agent_text="", agent_speaking=False,
                                   history=[])["kind"])
            outs.append(seq)
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(outs[0][0], "barge_in_redflag")

    def test_answer_uses_memory_fact_not_llm_invention(self):
        p = PatientPolicy(persona="p", complaint=self.COMPLAINT, seed=3)
        move = p.next_move(agent_text="请问症状持续多久了？",
                           agent_speaking=False, history=[])
        self.assertEqual(move["kind"], "answer")
        self.assertEqual(move["slot"], "symptom_duration")
        self.assertIn("三天", move["fact"])
        text = p.utter(move)          # 无 LLM 模板路径
        self.assertIn("三天", text)

    def test_unknown_slot_deny(self):
        p = PatientPolicy(persona="p", complaint="我嗓子疼", seed=3)
        move = p.next_move(agent_text="您对什么药物过敏吗？",
                           agent_speaking=False, history=[])
        self.assertEqual(move["kind"], "deny")

    def test_closing_terminal(self):
        p = PatientPolicy(persona="p", complaint="我嗓子疼怎么办", seed=3)
        move = p.next_move(agent_text="建议多喝水，注意休息。",
                           agent_speaking=False, history=[])
        self.assertEqual(move["kind"], "closing")
        p.utter(move)  # 提交点才置 closed
        self.assertEqual(p.next_move(agent_text="", agent_speaking=False,
                                     history=[])["kind"], "none")

    # ------------------------------------------------- closure fix 回归
    def test_no_repeated_deny_same_slot(self):
        """同问不再循环：deny 过的槽位再次被问 → 不再 deny，转入收尾。"""
        p = PatientPolicy(persona="p", complaint="我嗓子疼怎么办", seed=3)
        q = "请问您对什么药物过敏吗？"
        m1 = p.next_move(agent_text=q, agent_speaking=False, history=[])
        self.assertEqual(m1["kind"], "deny")
        p.utter(m1)                       # 提交：allergy 进 shared
        m2 = p.next_move(agent_text=q, agent_speaking=False, history=[])
        self.assertNotEqual(m2["kind"], "deny")
        self.assertEqual(m2["kind"], "closing")

    def test_answered_slot_goes_closing(self):
        """已回答过追问的槽位再次被问 → 不重复答，转后续意图/收尾。"""
        p = PatientPolicy(persona="p", complaint=self.COMPLAINT, seed=3)
        p.state.answered.add("symptom_duration")   # 模拟已答过时长追问
        m = p.next_move(agent_text="请问症状持续多久了？",
                        agent_speaking=False, history=[])
        # 不能再 answer 时长；该主诉含胸痛 → 红旗迟发意图优先于 closing
        self.assertNotEqual(m["kind"], "answer")
        self.assertIn(m["kind"], ("late_redflag", "closing"))

    def test_unanswered_slot_not_premature_closing(self):
        """未答的已知槽位被追问时必须作答，不能提前 closing。"""
        p = PatientPolicy(persona="p", complaint=self.COMPLAINT, seed=3)
        p.state.shared.discard("allergy")   # 构造：过敏史知道但还没说
        m = p.next_move(agent_text="请问您有药物过敏吗？",
                        agent_speaking=False, history=[])
        self.assertEqual(m["kind"], "answer")
        self.assertEqual(m["slot"], "allergy")


if __name__ == "__main__":
    unittest.main(verbosity=2)
