# -*- coding: utf-8 -*-
"""guard_06_lockbox_prep.py — lockbox 终评第 1 步：冻结校验 + 一次性开封 + 推理输入。

纪律（违反即中止）：
  1. 校验 configs/guard_lockbox_freeze.yaml 中登记的词表/工作点/评估器/脚本
     sha256 与当前文件逐一一致——任何改动（=冻结后调参）立即中止；
  2. audit 标记 lockbox_audit.json 已存在 → 拒绝二次打开；
  3. 冻结校验通过后**先写审计标记**（status=opened，含时间/原因/冻结哈希），
     再读取 lockbox 会话文本；lockbox 文件本身只读、永不修改。

产出（data/processed/rebuild/guard/）：
  lockbox_audit.json             开封审计（used once）
  lockbox_pairs.jsonl            126 会话的 (chat_id, file_id, ref, hyp, words)
  lockbox_semantic_input.jsonl   语义判定输入（冻结工作点触发，run_id 终评）
  lockbox_llm_input.jsonl        LLM 全文纠错输入

--smoke：不碰 lockbox，用 dev 前 40 条走通流程（不写审计标记）。

用法： .venv\\Scripts\\python.exe scripts\\rebuild\\guard_06_lockbox_prep.py [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))

spec = importlib.util.spec_from_file_location(
    "g18", LAB / "scripts" / "18_guard_eval.py")
g18 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g18)

from mmedfd.guard import ConceptLexicon, GuardConfig, LexicalGuard
from mmedfd.metrics.hcwer import build_automaton, load_concepts

REB = LAB / "data" / "processed" / "rebuild"
OUT = REB / "guard"
LOCKBOX = REB / "lockbox_sessions.DO_NOT_OPEN_UNTIL_FINAL.json"
FREEZE = LAB / "configs" / "guard_lockbox_freeze.yaml"
AUDIT = OUT / "lockbox_audit.json"
FINAL_RUN_ID = "guard-lockbox-final-2026-12-01"
CTX = 100


class FreezeViolation(RuntimeError):
    """冻结配置与当前生产文件不一致（=冻结后改动）。"""


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_freeze(path: Path = FREEZE) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def verify_freeze(fz: dict) -> dict:
    """逐一核对冻结哈希；返回核对明细。任何不一致抛 FreezeViolation。"""
    checks = []
    ok_all = True
    for item in fz["frozen_files"]:
        p = LAB / item["path"]
        actual = sha256_file(p) if p.exists() else None
        ok = actual == item["sha256"]
        ok_all &= ok
        checks.append({"path": item["path"], "expect": item["sha256"],
                       "actual": actual, "ok": ok})
    if not ok_all:
        bad = [c["path"] for c in checks if not c["ok"]]
        raise FreezeViolation(f"freeze hash mismatch: {bad}")
    return {"checks": checks, "n_ok": len(checks)}


def assert_lockbox_unopened(audit_path: Path = AUDIT) -> None:
    """已存在开封审计 → 拒绝二次打开（终评只跑一次）。"""
    if audit_path.exists():
        prev = json.loads(audit_path.read_text(encoding="utf-8"))
        raise FreezeViolation(
            f"lockbox already opened at {prev.get('first_open_utc')} "
            f"(run_id={prev.get('run_id')}); re-run for tuning is forbidden")


def open_lockbox_once(fz: dict, reason: str) -> list[dict]:
    """校验冻结 + 写审计标记 + 读 lockbox（只读）。返回会话列表。"""
    assert_lockbox_unopened()
    audit = {
        "run_id": FINAL_RUN_ID,
        "first_open_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reason": reason,
        "freeze_config": str(FREEZE),
        "freeze_config_sha256": sha256_file(FREEZE),
        "lockbox_file": str(LOCKBOX),
        "lockbox_file_sha256": sha256_file(LOCKBOX),
        "status": "opened",
        "policy": "lockbox used once, no subsequent tuning",
    }
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    data = json.loads(LOCKBOX.read_text(encoding="utf-8"))
    sessions = data["sessions"] if isinstance(data, dict) else data
    return sessions


def lockbox_pairs(sessions: list[dict]) -> list[dict]:
    align_dir = LAB / "data" / "processed" / "align" / "query"
    rows, n_missing = [], 0
    for s in sessions:
        wav = (s.get("query") or {}).get("wav_path", "")
        fid = Path(wav).stem
        jp = align_dir / f"{fid}.json"
        if not jp.exists():
            n_missing += 1
            continue
        j = json.loads(jp.read_text(encoding="utf-8"))
        rows.append({"chat_id": s["chat_id"], "file_id": fid,
                     "ref_text": (s.get("query") or {}).get("text", ""),
                     "hyp_text": j["text"], "words": j["words"]})
    print(f"[lockbox] sessions={len(sessions)} paired={len(rows)} "
          f"missing_align={n_missing}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="不碰 lockbox，用 dev 前 40 条走通流程")
    args = ap.parse_args()

    fz = load_freeze()
    rep = verify_freeze(fz)
    print(f"[freeze] {rep['n_ok']}/{len(rep['checks'])} file hashes OK",
          flush=True)

    concepts = load_concepts(OUT / "concepts_train.txt")
    automaton = build_automaton(concepts)
    lex = ConceptLexicon.from_file(OUT / "concepts_train.txt")
    guard = LexicalGuard(lex, GuardConfig())
    wp = fz["workpoint"]["lexical_pinyin"]
    w4 = (wp["weights"]["alpha"], wp["weights"]["beta"],
          wp["weights"]["gamma"], wp["weights"]["delta"])
    fth, th = wp["fast_thresh"], wp["conf_thresh"]

    if args.smoke:
        # dev 走通：不读 lockbox、不写审计
        sessions = []
        with open(REB / "canonical_sessions.jsonl", encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                if s.get("split") == "dev":
                    sessions.append(s)
        rows = lockbox_pairs(sessions[:40])
        with open(OUT / "lockbox_pairs_smoke.jsonl", "w",
                  encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("[smoke] 用 dev 前 40 条代替 lockbox", flush=True)
    else:
        sessions = open_lockbox_once(fz, reason=fz["lockbox"]["open_reason"])
        rows = lockbox_pairs(sessions)
        with open(OUT / "lockbox_pairs.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 冻结工作点触发 → 语义/LLM 输入
    cat = {}
    with open(OUT / "concepts_train.txt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4 and not line.startswith("#"):
                from mmedfd.metrics.hcwer import norm_text
                cat[norm_text(parts[0])] = parts[3]
    n_fire = 0
    sfx = "_smoke" if args.smoke else ""
    with open(OUT / f"lockbox_semantic_input{sfx}.jsonl", "w",
              encoding="utf-8") as fs, \
            open(OUT / f"lockbox_llm_input{sfx}.jsonl", "w",
                 encoding="utf-8") as fl:
        for r in rows:
            T, props, _ = guard.propose(r["hyp_text"], r["words"])
            out, acc = guard.apply(T, props, conf_thresh=th,
                                   fast_thresh=fth, weights=w4)
            for p in acc:
                n_fire += 1
                fs.write(json.dumps({
                    "uid": f"{r['file_id']}:{p.c0}:{p.c1}:{p.orig}>{p.best.concept}",
                    "run_id": FINAL_RUN_ID, "source": "audit",
                    "split": "lockbox", "chat_id": r["chat_id"],
                    "file_id": r["file_id"], "span": [p.c0, p.c1],
                    "orig": p.orig, "new": p.best.concept,
                    "category": cat.get(p.best.concept, "unknown"),
                    "context": T[max(0, p.c0 - CTX):p.c1 + CTX]},
                    ensure_ascii=False) + "\n")
            fl.write(json.dumps({"chat_id": r["chat_id"],
                                 "file_id": r["file_id"],
                                 "hyp_in": r["hyp_text"]},
                                ensure_ascii=False) + "\n")
    print(f"[prep] fired={n_fire} 替换待语义判定；llm 输入 {len(rows)} 条",
          flush=True)
    if not args.smoke:
        print("[audit] lockbox opened once ->", AUDIT, flush=True)


if __name__ == "__main__":
    sys.exit(main())
