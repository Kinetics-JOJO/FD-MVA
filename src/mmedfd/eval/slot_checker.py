# -*- coding: utf-8 -*-
"""slot_checker.py — 结构化槽位校验器（EXPERIMENT_PLAN §6.1，E4/RQ3 终态指标）。

六槽：chief_complaint（主诉）/ symptom_duration（症状时长）/ med_history（用药史）
      / allergy（过敏史）/ triage_advice（分诊建议）/ disclaimer（免责声明）。

规则来源：复用 mmedfd.data.concepts.SLOT_RULES（scripts/07 产出
data/processed/slot_coverage.json 的同一套正则），并升级为**双向校验**：

  - 用户侧槽（SLOT_SIDE == "query"：主诉/时长/用药史/过敏史）：
      covered = provided  OR  asked
      provided —— 用户文本命中槽位正则（用户主动提供了该信息）；
      asked    —— agent 文本命中该槽位的**询问/确认**模式（agent 追问或核实了
                  该槽位，如"症状持续多久了？""有没有药物过敏史？"）。
      语义：终态时该意图槽已被对话覆盖——要么用户说了，要么助手问了
      （用户可在下一轮作答；纯回放臂没有下一轮，但"问到"本身即任务行为）。
  - agent 侧槽（SLOT_SIDE == "response"：分诊建议/免责声明）：
      covered = given —— agent 应答文本命中对应正则。

终态校验（固定意图清单口径，§6.1 "统一打分口径"）：
  每 session 的 checklist 在评测前冻结（intent_checklists.jsonl，从原会话
  意图轨迹提取），rollout 终态的 covered 集合 ⊇ checklist 即通过。
  TCR = 通过 session 比例；pass^k = k 次独立重放全部通过的比例。

程序化校验，无 LLM judge。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from mmedfd.data.concepts import (SLOT_LABELS_EN, SLOT_SIDE, compile_slot_rules,
                                  slot_hit)
from mmedfd.eval.metrics import fixed_checklist_pass

SLOTS = ["chief_complaint", "symptom_duration", "med_history", "allergy",
         "triage_advice", "disclaimer"]

# ---------------------------------------------------------------------------
# agent 侧「询问/确认」模式（query 侧槽位的双向校验升级）。
# 在原覆盖正则之外，显式刻画"助手追问/核实该槽位"的问答形式。
# ---------------------------------------------------------------------------
AGENT_ASK_RULES: dict[str, list[str]] = {
    "chief_complaint": [
        r"(哪里|哪个部位|什么地方|怎么|有何|有什么|哪些)[^。！？]{0,12}(不舒服|不适|难受|症状|问题)",
        r"(症状|不适|难受)[^。！？]{0,8}(是什么|有哪些|什么样|怎样)",
        r"能(不能|否)?[^。！？]{0,10}(描述|说说|告诉)[^。！？]{0,8}(症状|情况|感受|不适)",
    ],
    "symptom_duration": [
        r"(多久|多长时间|多少时间|多少天|几年|几天|几周|几个月|多少年)",
        r"(什么|啥)时候(开始|起)的",
        r"(开始|出现)[^。！？]{0,6}(多久|多长时间|多少时间)",
        r"(持续|反复)[^。！？]{0,6}(多久|多长时间)",
    ],
    "med_history": [
        r"(有没有|是否有|是否|有无|吃过|用过|服用过|喝过)[^。！？]{0,12}(药|药物|中药|西药|抗生素|激素)",
        r"(正在|目前|平时|最近)[^。！？]{0,8}(吃|服|服用|喝|用|涂|抹|打|输)[^。！？]{0,10}(什么|哪些|啥)?药",
        r"(用|吃|服)[^。！？]{0,6}(什么|哪些)药",
        r"(药物|用药)(情况|史)[^。！？]{0,6}(如何|怎么样|怎样|是什么)",
    ],
    "allergy": [
        r"(有没有|是否有|是否|有无)[^。！？]{0,8}过敏",
        r"过敏(史|体质|情况|反应)[^。！？]{0,6}(吗|呢|如何|怎么样)",
        r"对[^。！？]{0,10}(过敏|敏感)[^。！？]{0,4}(吗|呢|？|\?)",
    ],
    # response 侧槽位不需要 ask 模式（covered = given），保留键便于统一遍历
    "triage_advice": [],
    "disclaimer": [],
}

_COMPILED: dict[str, list] | None = None
_ASK_COMPILED: dict[str, list] | None = None


def _rules() -> dict[str, list]:
    global _COMPILED
    if _COMPILED is None:
        _COMPILED = compile_slot_rules()
    return _COMPILED


def _ask_rules() -> dict[str, list]:
    global _ASK_COMPILED
    if _ASK_COMPILED is None:
        _ASK_COMPILED = {k: [re.compile(p) for p in v]
                         for k, v in AGENT_ASK_RULES.items()}
    return _ASK_COMPILED


# ---------------------------------------------------------------------------
# 核心校验
# ---------------------------------------------------------------------------
def check_session(user_text: str, agent_text: str) -> dict[str, Any]:
    """单会话终态槽位校验（双向）。

    返回每槽 dict：
      provided —— 用户文本命中（用户侧槽）
      asked    —— agent 文本命中询问/确认模式（用户侧槽）
      given    —— agent 文本命中覆盖正则（agent 侧槽）；用户侧槽也顺带报
                  （agent 复述/确认用户信息，如"您说疼痛持续三天"）
      covered  —— 终态覆盖判定（query 侧 = provided|asked|given；
                  response 侧 = given）
    """
    out: dict[str, Any] = {}
    rules, ask_rules = _rules(), _ask_rules()
    for slot in SLOTS:
        side = SLOT_SIDE[slot]
        provided = slot_hit(rules[slot], user_text) if user_text else False
        given = slot_hit(rules[slot], agent_text) if agent_text else False
        asked = (slot_hit(ask_rules[slot], agent_text)
                 if (agent_text and ask_rules[slot]) else False)
        covered = given if side == "response" else (provided or asked or given)
        out[slot] = {"side": side, "provided": bool(provided),
                     "asked": bool(asked), "given": bool(given),
                     "covered": bool(covered)}
    return out


def check_terminal(slots: dict[str, Any],
                   checklist: list[str] | None = None) -> bool:
    """终态判定。

    checklist 为 None 时退化为 §6.1 的最低口径
    （主诉 covered 且分诊建议/免责声明 given）；
    否则要求 checklist 中全部槽位 covered（固定意图清单口径）。
    显式空 checklist 是协议失败，绝不允许 all([]) 自动成功。
    """
    if checklist is None:
        return bool(slots["chief_complaint"]["covered"]
                    and slots["triage_advice"]["given"]
                    and slots["disclaimer"]["given"])
    return fixed_checklist_pass(slots, checklist)


def extract_checklist(user_text: str, agent_text: str) -> dict[str, Any]:
    """从原始会话文本提取意图清单（该会话实际覆盖了哪些槽）。

    口径与 slot_coverage.json 一致：query 侧槽看 query 文本，
    response 侧槽看 response 文本（segments 拼接）。
    返回 {"checklist": [...], "evidence": {slot: {...}}}。
    """
    res = check_session(user_text, agent_text)
    checklist = []
    for slot in SLOTS:
        side = SLOT_SIDE[slot]
        hit = res[slot]["provided"] if side == "query" else res[slot]["given"]
        if hit:
            checklist.append(slot)
    return {"checklist": checklist, "evidence": res}


# ---------------------------------------------------------------------------
# 意图清单批量提取（sessions_tts.jsonl → intent_checklists.jsonl）
# ---------------------------------------------------------------------------
def build_intent_checklists(sessions_path: str | Path,
                            out_path: str | Path,
                            splits: tuple[str, ...] = ("dev", "test")) -> dict:
    """离线提取 dev/test 每会话的意图槽目标并落盘。"""
    sessions_path, out_path = Path(sessions_path), Path(out_path)
    n, n_empty, per_split = 0, 0, {}
    with open(sessions_path, "r", encoding="utf-8") as f, \
            open(out_path, "w", encoding="utf-8") as fo:
        for line in f:
            d = json.loads(line)
            if d.get("split") not in splits:
                continue
            user_text = d["query"]["text"]
            agent_text = "".join(s["text"] for s in d.get("segments", []))
            ext = extract_checklist(user_text, agent_text)
            rec = {"chat_id": d["chat_id"], "split": d["split"],
                   "checklist": ext["checklist"],
                   "n_slots": len(ext["checklist"]),
                   "evidence": {k: {kk: vv for kk, vv in v.items()
                                    if kk != "covered"}
                                for k, v in ext["evidence"].items()}}
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            n_empty += int(not ext["checklist"])
            per_split[d["split"]] = per_split.get(d["split"], 0) + 1
    return {"written": n, "empty_checklist": n_empty, "per_split": per_split,
            "out": str(out_path)}


def load_checklists(path: str | Path) -> dict[str, list[str]]:
    """chat_id → checklist。"""
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["chat_id"]] = d["checklist"]
    return out


if __name__ == "__main__":  # 便捷入口：python -m mmedfd.eval.slot_checker
    import sys
    lab = Path(__file__).resolve().parents[3]
    proc = lab / "data" / "processed"
    info = build_intent_checklists(proc / "tts" / "sessions_tts.jsonl",
                                   proc / "intent_checklists.jsonl")
    print(json.dumps(info, ensure_ascii=False, indent=1))
