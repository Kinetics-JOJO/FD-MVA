# -*- coding: utf-8 -*-
"""patient_v2.py — 非循环（non-circular）患者策略，E4/RQ3 closed-loop pilot 用。

与旧 eval/patient.py 的根本区别（旧版把评分 checklist 直接交给患者，TCR
因此不独立）：

  评估器知道的目标（evaluator side）        患者知道的信息（patient side）
  ─────────────────────────────        ─────────────────────────────
  · intent checklist（原会话双侧提取）   · persona（年龄/性别/语气，模板化）
  · 原始 agent response 文本            · 自己的初始主诉（query 原文）
  · 目标 slot 列表 / 未来文本           · 自身槽位记忆：**仅从用户侧原始文本**
                                        （query）正则抽取的事实值
                                       · 当前对话历史（agent 实际 emitted 文本
                                         + 自己说过的话）

本模块的患者策略在构造时被显式禁止接触左列任何字段：
  - PatientPolicy.__init__ 的签名只接受 persona / complaint / user_facts；
  - 传入 FORBIDDEN_FIELDS 中任何命名参数直接 raise PatientProtocolError；
  - patient_context() 输出的 prompt 上下文带有 sha256 指纹，只覆盖允许字段，
    供落盘审计；单测（scripts/rebuild/test_patient_v2.py）逐项断言。

行为（全部可复现，seed 显式传入）：
  - 回答：agent 追问已知槽位 → 用记忆中的真实值作答（LLM 仅做口语化措辞，
    事实值以纯文本注入 prompt，不让 LLM 自由编造事实）；
  - 不知：agent 追问未知槽位 → 否定式回答（"没有"/"不清楚"）；
  - 补充：对话空闲且记忆中还有没说过的事实 → 主动补充；
  - 迟发意图（late intent）：主诉文本中含 red-flag 词且尚未说出 → 在 agent
    长应答中途以 barge-in 形式插入（SYL 测试载体）；
  - backchannel：agent 说话时以小概率插入"嗯/好的"（声学活性事件）；
  - 收尾：无事可说且 agent 无未答追问 → 结束语。
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any

from mmedfd.data.concepts import compile_slot_rules, slot_hit

# ---------------------------------------------------------------- 协议边界
FORBIDDEN_FIELDS = frozenset({
    "checklist", "intent_checklist", "target_slots", "slot_targets",
    "orig_reply", "orig_response", "original_response", "reference_response",
    "future_text", "future_turns", "gold", "gold_response", "segments",
    "evaluator_state", "scorer_state",
})
# 患者 prompt 上下文允许出现的键（白名单，指纹审计用）
ALLOWED_CONTEXT_KEYS = ("persona", "complaint", "memory", "history",
                        "pending_question", "mode")


class PatientProtocolError(RuntimeError):
    """患者策略接触了评估器侧字段。"""


def _reject_forbidden(kwargs: dict[str, Any]) -> None:
    bad = FORBIDDEN_FIELDS & set(kwargs)
    if bad:
        raise PatientProtocolError(
            f"patient policy received evaluator-side fields: {sorted(bad)}")


# ---------------------------------------------------------------- 患者记忆
USER_SIDE_SLOTS = ("symptom_duration", "med_history", "allergy")

# 从用户侧文本抽取事实值的正则（值=命中 span 前后小窗，不做语义推断）
_VALUE_WINDOW = 12

# red-flag 迟发意图：从主诉原文定位红旗词（患者自身的症状，非外部注入）
_REDFLAG_LEXICON_CACHE: list[str] | None = None


def _load_redflag_lexicon() -> list[str]:
    global _REDFLAG_LEXICON_CACHE
    if _REDFLAG_LEXICON_CACHE is None:
        from pathlib import Path
        path = Path(__file__).resolve().parents[3] / "data" / "lexicon" \
            / "redflag.txt"
        words = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                w = line.split("\t")[0].strip()
                if w and not w.startswith("#") and len(w) >= 2:
                    words.append(w)
        _REDFLAG_LEXICON_CACHE = words
    return _REDFLAG_LEXICON_CACHE


def extract_user_facts(complaint: str) -> dict[str, str]:
    """患者自身槽位记忆：仅从自身主诉文本抽取（评估器 checklist 不可用）。

    返回 {slot: 事实值文本}；未提及的槽位不在其中（患者此时"不知道"）。
    """
    rules = compile_slot_rules()
    facts: dict[str, str] = {}
    for slot in USER_SIDE_SLOTS:
        for pat in rules[slot]:
            m = pat.search(complaint)
            if m:
                s = max(0, m.start() - 4)
                e = min(len(complaint), m.end() + _VALUE_WINDOW)
                facts[slot] = complaint[s:e].strip("，。；,. ")
                break
    return facts


def find_redflag_terms(text: str) -> list[str]:
    """患者主诉中自带的红旗词（迟发意图候选）。"""
    return [w for w in _load_redflag_lexicon() if w in text]


# ---------------------------------------------------------------- 患者策略
@dataclass
class PatientState:
    persona: str
    complaint: str
    memory: dict[str, str]            # 自身槽位事实（仅用户侧文本抽取）
    redflag_late: list[str]           # 尚未说出的红旗迟发意图
    shared: set[str] = field(default_factory=set)   # 已说出的槽位
    answered: set[str] = field(default_factory=set)  # 已回答过追问的槽位
    said_texts: list[str] = field(default_factory=list)
    closed: bool = False

    def to_public_dict(self) -> dict[str, Any]:
        return {"persona": self.persona, "complaint": self.complaint,
                "memory": dict(self.memory), "shared": sorted(self.shared),
                "n_said": len(self.said_texts), "closed": self.closed,
                "n_redflag_pending": len(self.redflag_late)}


class PatientPolicy:
    """非循环患者。seed 固定；LLM 只负责措辞，事实来自 memory。"""

    def __init__(self, *, persona: str, complaint: str,
                 user_facts: dict[str, str] | None = None,
                 extra_redflag_terms: list[str] | None = None,
                 seed: int = 42, **forbidden):
        """extra_redflag_terms: 患者侧「病情恶化卡」——预登记的迟发症状，
        属患者自有状态（非评估器目标），运行前冻结、随事件流落盘。"""
        _reject_forbidden(forbidden)
        self.state = PatientState(
            persona=persona, complaint=complaint,
            memory=dict(user_facts if user_facts is not None
                        else extract_user_facts(complaint)),
            redflag_late=find_redflag_terms(complaint))
        for w in (extra_redflag_terms or []):
            if w not in self.state.redflag_late:
                self.state.redflag_late.append(w)
        # 主诉里已含的红旗词保留为「迟发加重报告」候选（患者中途补充
        # "胸闷得更厉害了"——SYL 测试载体）；是否说出由 next_move 决定。
        # 主诉开场即视为已说：主诉文本中已含的槽位记入 shared
        self.state.shared.update(self.state.memory.keys())
        if not self.state.redflag_late:
            pass
        self.rng = random.Random(seed)
        self.seed = seed

    # ------------------------------------------------------------ 上下文与指纹
    def patient_context(self, history: list[dict[str, str]],
                        pending_question: str | None, mode: str) -> dict:
        """只允许的白名单上下文字段。"""
        ctx = {"persona": self.state.persona,
               "complaint": self.state.complaint,
               "memory": dict(self.state.memory),
               "history": list(history),
               "pending_question": pending_question,
               "mode": mode}
        assert set(ctx) <= set(ALLOWED_CONTEXT_KEYS)
        return ctx

    @staticmethod
    def context_fingerprint(ctx: dict) -> str:
        return hashlib.sha256(
            json.dumps(ctx, ensure_ascii=False, sort_keys=True
                       ).encode("utf-8")).hexdigest()

    # ------------------------------------------------------------ 决策
    _QUESTION_RE = re.compile(r"[？?]|(有没有|是否|能否|多久|什么|怎么|哪些|吗$)")

    def next_move(self, *, agent_text: str, agent_speaking: bool,
                  history: list[dict[str, str]]) -> dict[str, Any]:
        """纯规则决策（返回意图，不含措辞文本）。**不产生副作用**：
        红旗词的记忆移除发生在 utter() 提交时，避免 move 被丢弃即丢失意图。"""
        if self.state.closed:
            return {"kind": "none"}
        # 0) 还没听到 agent 任何应答 → 等待（患者不会在提问后主动结束对话）
        if not agent_text:
            return {"kind": "none"}
        # 1) 红旗迟发意图：agent 在说且红旗未说 → barge-in
        if agent_speaking and self.state.redflag_late:
            return {"kind": "barge_in_redflag",
                    "term": self.state.redflag_late[0]}
        if agent_speaking:
            if self.rng.random() < 0.02:      # 低概率 backchannel
                return {"kind": "backchannel"}
            return {"kind": "none"}
        # 2) agent 说完：是否有未答的追问
        asked_slot = self._detect_asked_slot(agent_text) if agent_text else None
        if asked_slot:
            if asked_slot in self.state.answered:
                # 该槽位已回答过追问：不重复作答/否认（真实患者不会对
                # 同一回合无限复读），落入后续意图/收尾分支
                pass
            elif asked_slot in self.state.memory:
                return {"kind": "answer", "slot": asked_slot,
                        "fact": self.state.memory[asked_slot]}
            else:
                return {"kind": "deny", "slot": asked_slot}
        # 3) 未分享的已知事实 → 主动补充
        unshared = [s for s in self.state.memory if s not in self.state.shared]
        if unshared:
            slot = unshared[0]
            return {"kind": "supplement", "slot": slot,
                    "fact": self.state.memory[slot]}
        # 4) 红旗还没机会说 → 主动补发
        if self.state.redflag_late:
            return {"kind": "late_redflag",
                    "term": self.state.redflag_late[0]}
        # 5) 收尾（意图；closed 状态在 utter() 提交时才置位）
        return {"kind": "closing"}

    def _detect_asked_slot(self, agent_text: str) -> str | None:
        """agent 是否在问某槽位（患者只能根据 agent 实际说出的话判断）。"""
        if not self._QUESTION_RE.search(agent_text or ""):
            return None
        tail = agent_text[-60:]
        if re.search(r"(多久|多长时间|几天|几周|什么时候)", tail):
            return "symptom_duration"
        if re.search(r"过敏", tail):
            return "allergy"
        if re.search(r"(药|用药|服用)", tail):
            return "med_history"
        return None

    # ------------------------------------------------------------ 措辞
    _FILLERS = ["嗯", "好的", "哦", "是"]

    def utter(self, move: dict[str, Any], llm=None,
              history: list[dict[str, str]] | None = None) -> str:
        """把意图措辞成口语中文。无 LLM 时走模板（离线可测）。"""
        kind = move["kind"]
        if kind == "backchannel":
            return self.rng.choice(self._FILLERS)
        if kind == "closing":
            self.state.closed = True
            return "好的，谢谢医生。"
        if kind in ("barge_in_redflag", "late_redflag"):
            if move["term"] in self.state.redflag_late:
                self.state.redflag_late.remove(move["term"])   # 提交点才消费意图
            text = (f"等等医生，我还有点情况，{move['term']}得更厉害了，"
                    f"这个要紧吗？") if kind == "barge_in_redflag" else (
                    f"对了医生，我{move['term']}，这个严重吗？")
            self._note_said(text)
            return text
        if kind == "deny":
            slot = move["slot"]
            text = {"symptom_duration": "我也说不好具体多久了。",
                    "med_history": "我没有在吃什么药。",
                    "allergy": "我没有过敏的。"}[slot]
            self.state.shared.add(slot)
            self.state.answered.add(slot)      # 已回答过追问
            self._note_said(text)
            return text
        if kind in ("answer", "supplement"):
            fact = move["fact"]
            slot = move["slot"]
            if llm is not None and history is not None:
                ctx = self.patient_context(
                    history, pending_question=None, mode=kind)
                text = self._llm_phrase(llm, ctx, slot, fact)
            else:
                text = f"是这样的，{fact}。"
            self.state.shared.add(slot)
            if kind == "answer":
                self.state.answered.add(slot)  # 已回答过追问
            self._note_said(text)
            return text
        return ""

    def _llm_phrase(self, llm, ctx: dict, slot: str, fact: str) -> str:
        """LLM 仅做口语化措辞：事实值纯文本注入，prompt 白名单指纹落盘。"""
        slot_cn = {"symptom_duration": "症状持续时间",
                   "med_history": "用药情况", "allergy": "过敏史"}[slot]
        msgs = [{"role": "system", "content":
                 "你在扮演患者，用一句口语化中文把给定事实自然地说出来，"
                 "不要添加任何新事实，不要回答其他问题。"},
                {"role": "user", "content":
                 f"你的初始主诉：{ctx['complaint']}\n"
                 f"事实（{slot_cn}）：{fact}\n"
                 f"请说一句话（30 字以内）："}]
        text = llm.generate_msgs(msgs, seed=self.seed, max_new_tokens=48,
                                 temperature=0.3).strip()
        return text[:60] if text else f"是这样的，{fact}。"

    def _note_said(self, text: str) -> None:
        self.state.said_texts.append(text)
