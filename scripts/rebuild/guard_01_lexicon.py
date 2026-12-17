# -*- coding: utf-8 -*-
"""guard_01_lexicon.py — rebuild 证据链第 1 步：train-only 概念词表与频次。

词表与频次**仅**来自 canonical train 文本（1011 sessions 的 query.text +
segments[*].text）；dev/lockbox 文本一律不得进入（加载即校验 split 字段，
混入即抛 ContaminationError）。抽取口径与 07_feature_report.py 完全一致
（freq≥3 且 standalone≥3），便于与旧词表对比。

外部公开医学资源（记录来源，不含任何本数据集 dev/lockbox 文本）：
  - KNOWN_DRUG_STEMS：src/mmedfd/data/concepts.py 内置公开药品词干表
  - EXAM_SURGERY_TERMS：同文件内置公开检查/手术术语表
  - ngram/sym_ngram：train 语料统计挖掘（症状语素/医学提示字过滤）

输出（data/processed/rebuild/guard/）：
  concepts_train.txt        concept\\tfreq\\tstandalone\\tsource（同旧格式）
  concepts_train.sha256     词表文件 sha256
  concepts_train_meta.json  语料/来源/规模/隔离证据（输入 id 哈希）

用法： .venv\\Scripts\\python.exe scripts\\rebuild\\guard_01_lexicon.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))

from mmedfd.data.concepts import (build_automaton, drug_candidates,
                                  exam_candidates, filter_ngrams,
                                  ngram_counts, total_and_standalone_counts,
                                  trie_match_set)

CANONICAL = LAB / "data" / "processed" / "rebuild" / "canonical_sessions.jsonl"
OUT_DIR = LAB / "data" / "processed" / "rebuild" / "guard"
MIN_FREQ = 3
MIN_STANDALONE = 3


class ContaminationError(RuntimeError):
    """非 train 文本混入词表构建输入。"""


def load_train_sessions(path: Path = CANONICAL) -> list[dict]:
    """加载 canonical_sessions 并只保留 train（文件本身含 train+dev；
    dev/lockbox 文本不得进入词表——过滤后再经 require_train_only 复核）。"""
    sessions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                if s.get("split") == "train":
                    sessions.append(s)
    return require_train_only(sessions)


def require_train_only(sessions: list[dict]) -> list[dict]:
    """只保留 split==train；发现 dev/lockbox/未知 split 直接报错。"""
    bad = [s.get("chat_id") for s in sessions if s.get("split") != "train"]
    if bad:
        raise ContaminationError(
            f"lexicon builder received non-train sessions: {bad[:5]} "
            f"({len(bad)} total)")
    return sessions


def session_texts(sessions: list[dict]) -> list[str]:
    """train session → 文本列表（query + 各 segment）。"""
    texts = []
    for s in sessions:
        q = (s.get("query") or {}).get("text", "")
        if q:
            texts.append(q)
        for seg in s.get("segments", []):
            t = seg.get("text", "")
            if t:
                texts.append(t)
    return texts


def build_lexicon_rows(sessions: list[dict], min_freq: int = MIN_FREQ,
                       min_standalone: int = MIN_STANDALONE):
    """train-only 概念抽取。返回 (rows[(concept,freq,standalone,source)], stats)。"""
    require_train_only(sessions)
    texts = session_texts(sessions)
    drug_c = drug_candidates(texts)
    exam_c = exam_candidates(texts)
    ng = ngram_counts(texts)
    from mmedfd.data.concepts import SYMPTOM_MORPHEMES
    ng_sym = filter_ngrams(
        Counter({g: c for g, c in ng.items()
                 if any(ch in SYMPTOM_MORPHEMES for ch in g)}), min_freq=3)
    ng_all = filter_ngrams(ng, min_freq=5)

    cand_source: dict[str, str] = {}
    for g in drug_c:
        cand_source.setdefault(g, "drug_regex")
    for g in exam_c:
        cand_source.setdefault(g, "exam_lexicon")
    for g in ng_sym:
        if g not in cand_source:
            cand_source[g] = "sym_ngram"
    for g in ng_all:
        if g not in cand_source:
            cand_source[g] = "ngram"

    A_cand = build_automaton(cand_source.keys())
    total_c, stand_c = total_and_standalone_counts(A_cand, texts)
    final = {g: c for g, c in total_c.items()
             if c >= min_freq and stand_c.get(g, 0) >= min_standalone}
    rows = [(g, c, stand_c.get(g, 0), cand_source.get(g, "ngram"))
            for g, c in sorted(final.items(), key=lambda kv: (-kv[1], kv[0]))]
    stats = {
        "corpus": {"sessions": len(sessions), "texts": len(texts),
                   "total_chars": sum(len(t) for t in texts)},
        "candidates": {"drug_regex": len(drug_c), "exam_lexicon": len(exam_c),
                       "sym_ngram": len(ng_sym), "ngram": len(ng_all)},
        "final_concepts": len(final),
        "final_by_source": dict(Counter(src for _, _, _, src in rows)),
        "top20": [[g, c] for g, c, _, _ in rows[:20]],
    }
    return rows, stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sessions = load_train_sessions()
    print(f"[data] train sessions={len(sessions)}", flush=True)

    rows, stats = build_lexicon_rows(sessions)
    out_txt = OUT_DIR / "concepts_train.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("# concept\tfreq\tstandalone\tsource\n")
        for g, c, sc, src in rows:
            f.write(f"{g}\t{c}\t{sc}\t{src}\n")
    sha = hashlib.sha256(out_txt.read_bytes()).hexdigest()
    (OUT_DIR / "concepts_train.sha256").write_text(
        f"{sha}  {out_txt.name}\n", encoding="utf-8")

    id_hash = hashlib.sha256(
        "\n".join(sorted(s["chat_id"] for s in sessions)).encode()).hexdigest()
    meta = {
        "script": "scripts/rebuild/guard_01_lexicon.py",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "isolation": {
            "rule": "词表与频次仅使用 canonical train 文本；dev/lockbox 混入即抛错",
            "input": str(CANONICAL),
            "train_session_id_sha256": id_hash,
            "n_train_sessions": len(sessions),
            "dev_lockbox_text_used": False,
        },
        "external_sources": {
            "KNOWN_DRUG_STEMS": "src/mmedfd/data/concepts.py 内置公开药品词干表"
                                "（不含本数据集任何文本）",
            "EXAM_SURGERY_TERMS": "同文件内置公开检查/手术术语表",
            "ngram/sym_ngram": "canonical train 语料统计挖掘"
                               "（症状语素/医学提示字过滤，freq≥3 & standalone≥3）",
        },
        "concepts_txt_sha256": sha,
        "stats": stats,
    }
    (OUT_DIR / "concepts_train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[lexicon] {len(rows)} concepts, by_source={stats['final_by_source']}",
          flush=True)
    print(f"[lexicon] sha256={sha[:16]}… -> {out_txt}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
