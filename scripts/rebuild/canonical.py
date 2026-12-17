# -*- coding: utf-8 -*-
"""Canonical session construction with sealed, session-disjoint lockbox splits.

The public canonical JSONL contains train/dev only. Lockbox session content is
written once to a separate marked JSON file; metadata and byte hashes remain
available for auditing without parsing its session payload.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import unicodedata
import wave
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml

SPLITS = ("train", "dev", "lockbox")
VISIBLE_SPLITS = ("train", "dev")
LOCKBOX_MARKER = "DO_NOT_OPEN_UNTIL_FINAL"


class SourceDataContradiction(RuntimeError):
    """Raised when inputs disagree; source data are never silently repaired."""


class LockboxAccessError(PermissionError):
    """Raised on lockbox regeneration, training, selection, or repeated access."""


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json_bytes(value: Any, *, pretty: bool = False) -> bytes:
    text = json.dumps(
        value, ensure_ascii=False, indent=2 if pretty else None,
        sort_keys=pretty,
    )
    return (text + "\n").encode("utf-8")


def load_rebuild_config(path: str | Path) -> tuple[dict[str, Any], Path, str]:
    config_path = Path(path).resolve()
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes.decode("utf-8"))
    root = Path(os.path.expandvars(str(config.get("project_root") or config_path.parent.parent))).resolve()
    return config, root, sha256_bytes(config_bytes)


def resolve_input(root: Path, value: str | Path) -> Path:
    expanded = os.path.expandvars(str(value))
    if "${" in expanded:
        raise ValueError(f"unresolved environment variable in path: {value}")
    path = Path(expanded)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def resolve_output(root: Path, config: dict[str, Any], key: str) -> Path:
    output_root = resolve_input(root, config["outputs"]["root"])
    allowed = [resolve_input(root, p) for p in config["outputs"]["allowed_roots"]]
    path = (output_root / config["outputs"][key]).resolve()
    if not any(path == base or base in path.parents for base in allowed):
        raise ValueError(f"output {key} escapes allowed roots: {path}")
    return path


def normalize_duplicate_text(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def segment_bucket(n_segments: int) -> str:
    if n_segments <= 3:
        return str(n_segments)
    if n_segments <= 7:
        return "4-7"
    return "8+"


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SourceDataContradiction(f"{path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise SourceDataContradiction(f"{path}:{line_number}: expected object")
            rows.append(value)
    return rows


def load_anomaly_ids(quality: dict[str, Any], expected_count: int) -> set[str]:
    anomalies = quality.get("anomalies") or {}
    listed = set(anomalies.get("all_anomalous_seg_ids") or [])
    detail = anomalies.get("detail") or {}
    from_detail = {
        item["seg_id"] for items in detail.values() for item in items
    }
    if listed != from_detail:
        raise SourceDataContradiction(
            "tts_quality anomaly list differs from detail union: "
            f"list-only={sorted(listed - from_detail)}, "
            f"detail-only={sorted(from_detail - listed)}"
        )
    if anomalies.get("n_unique_segments") != len(listed) or len(listed) != expected_count:
        raise SourceDataContradiction(
            f"expected {expected_count} QC anomalies, found {len(listed)}"
        )
    return listed


def validate_wav(
    path: Path, declared_duration: float, qc: dict[str, Any], *, root: Path
) -> float:
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise SourceDataContradiction(f"WAV path escapes input root: {path}") from exc
    if path.suffix.lower() != ".wav" or not path.is_file():
        raise SourceDataContradiction(f"missing or non-WAV input: {path}")
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            rate = wav.getframerate()
            width = wav.getsampwidth()
            frames = wav.getnframes()
            duration = frames / rate
    except (wave.Error, EOFError, OSError, ZeroDivisionError) as exc:
        raise SourceDataContradiction(f"unreadable WAV {path}: {exc}") from exc
    expected = (
        qc["wav_channels"], qc["wav_sample_rate_hz"], qc["wav_sample_width_bytes"]
    )
    if (channels, rate, width) != expected:
        raise SourceDataContradiction(
            f"WAV format mismatch {path}: {(channels, rate, width)} != {expected}"
        )
    if not math.isfinite(duration) or duration <= 0:
        raise SourceDataContradiction(f"invalid WAV duration {path}: {duration}")
    if abs(duration - float(declared_duration)) > float(qc["duration_tolerance_s"]):
        raise SourceDataContradiction(
            f"duration mismatch {path}: declared={declared_duration}, actual={duration}"
        )
    return duration


def _release_counts(validation: dict[str, Any]) -> dict[str, int]:
    return {name: int(payload["rows"]) for name, payload in validation["files"].items()}


def prepare_canonical_sessions(
    sessions: list[dict[str, Any]],
    quality: dict[str, Any],
    release_validation: dict[str, Any],
    redflag_words: Iterable[str],
    config: dict[str, Any],
    query_audio_root: Path,
    tts_audio_root: Path,
    *,
    validate_audio: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate sources, apply the one QC rule, and reconcile with release.

    Segment order and original seg_idx are checked before QC. Kept segments retain
    their original seg_idx so the QC evidence identifiers remain traceable.
    """
    qc = config["qc"]
    anomaly_ids = load_anomaly_ids(quality, qc["expected_anomaly_segments"])
    if len(sessions) != qc["expected_source_rows"]:
        raise SourceDataContradiction(
            f"source rows={len(sessions)} != {qc['expected_source_rows']}"
        )
    seen_ids: set[str] = set()
    matched_anomalies: set[str] = set()
    canonical: list[dict[str, Any]] = []
    anomaly_by_legacy_split: Counter[str] = Counter()
    source_agent_by_legacy_split: Counter[str] = Counter()
    kept_agent_by_legacy_split: Counter[str] = Counter()
    orphan_count = 0
    words = [word for word in redflag_words if word]

    for source_row_number, source in enumerate(sessions, 1):
        cid = source.get("chat_id")
        if not isinstance(cid, str) or not cid or cid in seen_ids:
            raise SourceDataContradiction(
                f"invalid/duplicate chat_id at source row {source_row_number}: {cid!r}"
            )
        seen_ids.add(cid)
        legacy_split = source.get("split")
        is_orphan = bool((source.get("flags") or {}).get("response_only_orphan"))
        if not legacy_split:
            orphan_count += 1
            if not is_orphan:
                raise SourceDataContradiction(f"unmarked response-only orphan: {cid}")
            continue
        if is_orphan or legacy_split not in ("train", "dev", "test"):
            raise SourceDataContradiction(f"invalid eligible session marker: {cid}")
        query = source.get("query") or {}
        query_text = query.get("text")
        if not isinstance(query_text, str) or not query_text.strip():
            raise SourceDataContradiction(f"empty query text: {cid}")
        source_segments = source.get("segments")
        if not isinstance(source_segments, list) or not source_segments:
            raise SourceDataContradiction(f"eligible session has no source agent: {cid}")
        if source.get("n_segments") != len(source_segments):
            raise SourceDataContradiction(f"n_segments mismatch: {cid}")
        source_agent_by_legacy_split[legacy_split] += len(source_segments)

        kept_segments = []
        excluded = []
        all_texts = [query_text]
        for expected_idx, segment in enumerate(source_segments):
            seg_idx = segment.get("seg_idx")
            if seg_idx != expected_idx:
                raise SourceDataContradiction(
                    f"segment order mismatch {cid}: position={expected_idx}, seg_idx={seg_idx}"
                )
            text = segment.get("text")
            if not isinstance(text, str) or not text.strip():
                raise SourceDataContradiction(f"empty agent text: {cid}__{seg_idx}")
            all_texts.append(text)
            seg_id = f"{cid}__{seg_idx}"
            if seg_id in anomaly_ids:
                matched_anomalies.add(seg_id)
                anomaly_by_legacy_split[legacy_split] += 1
                excluded.append(seg_id)
                continue
            kept = dict(segment)
            if kept.get("duration_source") != "tts_measured":
                raise SourceDataContradiction(f"non-measured TTS duration: {seg_id}")
            if validate_audio:
                tts_path = resolve_input(tts_audio_root, kept["tts_wav"])
                kept["duration"] = round(validate_wav(
                    tts_path, kept["duration"], qc, root=tts_audio_root.resolve()
                ), 6)
            kept_segments.append(kept)
            kept_agent_by_legacy_split[legacy_split] += 1

        if validate_audio:
            query_path = resolve_input(query_audio_root, query["wav_path"])
            query_duration = round(validate_wav(
                query_path, query["duration"], qc, root=query_audio_root.resolve()
            ), 6)
        else:
            query_duration = float(query["duration"])
        joined_text = query_text + "\n" + "\n".join(all_texts)
        redflag_terms = sorted({word for word in words if word in joined_text})
        flags = dict(source.get("flags") or {})
        flags.update({
            "response_only_orphan": False,
            "has_redflag": bool(redflag_terms),
            "redflag_source": "source_text_lexicon_hit",
        })
        canonical.append({
            "canonical_schema_version": config["schema_version"],
            "chat_id": cid,
            "source_split": legacy_split,
            "split": None,
            "query": {
                "text": query_text,
                "wav_path": query["wav_path"],
                "duration": query_duration,
                "duration_source": "wav_header",
            },
            "segments": kept_segments,
            "n_segments": len(kept_segments),
            "n_segments_source": len(source_segments),
            "flags": flags,
            "redflag_terms": redflag_terms,
            "qc_excluded_seg_ids": excluded,
        })

    if orphan_count != qc["expected_orphan_sessions"]:
        raise SourceDataContradiction(f"orphan count={orphan_count}")
    if len(canonical) != qc["expected_eligible_sessions"]:
        raise SourceDataContradiction(f"eligible sessions={len(canonical)}")
    if matched_anomalies != anomaly_ids:
        raise SourceDataContradiction(
            f"QC IDs not found in eligible sources: {sorted(anomaly_ids - matched_anomalies)}"
        )
    if sum(source_agent_by_legacy_split.values()) != qc["expected_source_agent_segments"]:
        raise SourceDataContradiction("source agent-segment total mismatch")
    if sum(kept_agent_by_legacy_split.values()) != qc["expected_kept_agent_segments"]:
        raise SourceDataContradiction("kept agent-segment total mismatch")
    expected_anomalies = Counter(qc["expected_anomalies_by_legacy_split"])
    if anomaly_by_legacy_split != expected_anomalies:
        raise SourceDataContradiction(
            f"QC split distribution {dict(anomaly_by_legacy_split)} != {dict(expected_anomalies)}"
        )
    computed_release = {
        "User/train": sum(s["legacy_split"] == "train" for s in [
            {"legacy_split": row["source_split"]} for row in canonical
        ]),
        "User/eval": sum(row["source_split"] == "dev" for row in canonical),
        "User/test": sum(row["source_split"] == "test" for row in canonical),
        "Agent/train": kept_agent_by_legacy_split["train"],
        "Agent/eval": kept_agent_by_legacy_split["dev"],
        "Agent/test": kept_agent_by_legacy_split["test"],
    }
    observed_release = _release_counts(release_validation)
    expected_release = {k: int(v) for k, v in qc["expected_release"].items()}
    if computed_release != expected_release or observed_release != expected_release:
        raise SourceDataContradiction(
            f"release mismatch: computed={computed_release}, "
            f"validation={observed_release}, expected={expected_release}"
        )

    canonical.sort(key=lambda row: row["chat_id"])
    reconciliation = {
        "source_rows": len(sessions),
        "orphan_sessions_excluded": orphan_count,
        "eligible_sessions": len(canonical),
        "source_agent_segments": dict(sorted(source_agent_by_legacy_split.items())),
        "qc_excluded_agent_segments": dict(sorted(anomaly_by_legacy_split.items())),
        "kept_agent_segments": dict(sorted(kept_agent_by_legacy_split.items())),
        "release_rows": observed_release,
        "matches_release": True,
        "sessions_with_zero_kept_agent_segments": sum(
            row["n_segments"] == 0 for row in canonical
        ),
    }
    return canonical, reconciliation


class _UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def group_duplicate_text(sessions: list[dict[str, Any]]) -> list[list[str]]:
    """Connected components over normalized query and kept agent texts."""
    union = _UnionFind(row["chat_id"] for row in sessions)
    first_owner: dict[str, str] = {}
    for row in sessions:
        cid = row["chat_id"]
        texts = [row["query"]["text"]] + [seg["text"] for seg in row["segments"]]
        for text in texts:
            normalized = normalize_duplicate_text(text)
            if not normalized:
                raise SourceDataContradiction(f"empty normalized text in {cid}")
            if normalized in first_owner:
                union.union(first_owner[normalized], cid)
            else:
                first_owner[normalized] = cid
    groups: dict[str, list[str]] = defaultdict(list)
    for row in sessions:
        groups[union.find(row["chat_id"])].append(row["chat_id"])
    return sorted((sorted(ids) for ids in groups.values()), key=lambda ids: ids[0])


def _targets(n_sessions: int, ratios: dict[str, float]) -> dict[str, int]:
    raw = {sp: n_sessions * float(ratios[sp]) for sp in SPLITS}
    target = {sp: int(math.floor(raw[sp])) for sp in SPLITS}
    remainder = n_sessions - sum(target.values())
    order = sorted(SPLITS, key=lambda sp: (-(raw[sp] - target[sp]), SPLITS.index(sp)))
    for sp in order[:remainder]:
        target[sp] += 1
    return target


def assign_stratified_splits(
    sessions: list[dict[str, Any]], seed: int, ratios: dict[str, float]
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Stratify by post-QC segment bucket and red-flag, keeping text groups atomic."""
    if set(ratios) != set(SPLITS) or not math.isclose(sum(ratios.values()), 1.0):
        raise ValueError(f"invalid split ratios: {ratios}")
    by_id = {row["chat_id"]: row for row in sessions}
    groups = group_duplicate_text(sessions)
    duplicate_groups = [ids for ids in groups if len(ids) > 1]
    for group_index, ids in enumerate(groups):
        group_hash = sha256_bytes("\n".join(ids).encode("utf-8"))[:16]
        for cid in ids:
            by_id[cid]["flags"]["duplicate_text_group_id"] = group_hash
            by_id[cid]["flags"]["duplicate_text_group_size"] = len(ids)

    strata: dict[str, list[list[str]]] = defaultdict(list)
    for ids in groups:
        rows = [by_id[cid] for cid in ids]
        bucket = segment_bucket(max(row["n_segments"] for row in rows))
        redflag = int(any(row["flags"]["has_redflag"] for row in rows))
        strata[f"{bucket}|redflag={redflag}"].append(ids)

    assignment: dict[str, str] = {}
    stratum_meta: dict[str, Any] = {}
    for stratum in sorted(strata):
        members = strata[stratum]
        for ids in members:
            ids.sort()
        members.sort(key=lambda ids: sha256_bytes(
            f"{seed}:{stratum}:{'|'.join(ids)}".encode("utf-8")
        ))
        n_sessions = sum(len(ids) for ids in members)
        target = _targets(n_sessions, ratios)
        current = Counter()
        for ids in members:
            size = len(ids)
            best_split = None
            best_key = None
            for sp in SPLITS:
                trial = {name: current[name] for name in SPLITS}
                trial[sp] += size
                deviation = sum(abs(trial[name] - target[name]) for name in SPLITS)
                # Stable random tie-break, independent of Python hash randomization.
                tie = sha256_bytes(f"{seed}:{stratum}:{ids[0]}:{sp}".encode("utf-8"))
                key = (deviation, abs(trial[sp] - target[sp]), tie)
                if best_key is None or key < best_key:
                    best_split, best_key = sp, key
            assert best_split is not None
            for cid in ids:
                assignment[cid] = best_split
            current[best_split] += size
        stratum_meta[stratum] = {
            "sessions": n_sessions,
            "groups": len(members),
            "target": target,
            "actual": {sp: current[sp] for sp in SPLITS},
        }

    splits = {
        sp: sorted(cid for cid, assigned in assignment.items() if assigned == sp)
        for sp in SPLITS
    }
    all_ids = [cid for sp in SPLITS for cid in splits[sp]]
    if len(all_ids) != len(sessions) or len(set(all_ids)) != len(sessions):
        raise SourceDataContradiction("split assignment lost or duplicated sessions")
    for ids in duplicate_groups:
        assigned = {assignment[cid] for cid in ids}
        if len(assigned) != 1:
            raise SourceDataContradiction(f"duplicate-text group crossed splits: {ids}")
    for row in sessions:
        row["split"] = assignment[row["chat_id"]]
    meta = {
        "seed": seed,
        "ratios": ratios,
        "unit": "session; duplicate-text connected components atomic",
        "stratify": "max post-QC segment bucket per group x any red-flag text hit",
        "per_stratum": stratum_meta,
        "duplicate_text_groups": duplicate_groups,
        "duplicate_text_group_count": len(duplicate_groups),
        "duplicate_text_sessions": sum(len(ids) for ids in duplicate_groups),
    }
    return splits, meta


def split_metadata(
    sessions: list[dict[str, Any]], splits: dict[str, list[str]], split_meta: dict[str, Any],
    lockbox_config: dict[str, Any],
) -> dict[str, Any]:
    by_id = {row["chat_id"]: row for row in sessions}
    per_split = {}
    for sp in SPLITS:
        rows = [by_id[cid] for cid in splits[sp]]
        per_split[sp] = {
            "sessions": len(rows),
            "user_segments": len(rows),
            "agent_segments": sum(row["n_segments"] for row in rows),
            "source_agent_segments": sum(row["n_segments_source"] for row in rows),
            "qc_excluded_agent_segments": sum(len(row["qc_excluded_seg_ids"]) for row in rows),
            "redflag_sessions": sum(row["flags"]["has_redflag"] for row in rows),
            "segment_bucket_sessions": dict(sorted(Counter(
                segment_bucket(row["n_segments"]) for row in rows
            ).items())),
            "zero_agent_sessions": sum(row["n_segments"] == 0 for row in rows),
        }
    return {
        "schema_version": "rebuild-splits-v1",
        **splits,
        "_meta": {
            **split_meta,
            "counts": {sp: len(splits[sp]) for sp in SPLITS},
            "per_split": per_split,
            "lockbox": {
                "marker": lockbox_config["marker"],
                "create_once": lockbox_config["create_once"],
                "permitted_purpose": lockbox_config["permitted_purpose"],
                "requires_frozen_protocol": lockbox_config["requires_frozen_protocol"],
                "allow_reopen": lockbox_config["allow_reopen"],
                "audit_read_rule": lockbox_config["audit_read_rule"],
            },
            "legacy_test_role": lockbox_config["legacy_test_role"],
            "lockbox_text_included": False,
        },
    }


def assert_lockbox_use_permitted(
    purpose: str, *, protocol_frozen: bool, previously_opened: bool,
    config: dict[str, Any] | None = None,
) -> None:
    """Single guard for any future lockbox evaluation entry point."""
    permitted = (config or {}).get("lockbox", {}).get("permitted_purpose", "final_evaluation")
    if purpose != permitted:
        raise LockboxAccessError(f"lockbox cannot be used for {purpose!r}")
    if not protocol_frozen:
        raise LockboxAccessError("lockbox requires a frozen protocol/model/threshold bundle")
    if previously_opened:
        raise LockboxAccessError("lockbox was already opened; a new independent set is required")


def write_lockbox_once(
    path: str | Path, sessions: list[dict[str, Any]], manifest_metadata: dict[str, Any],
    marker: str = LOCKBOX_MARKER,
) -> str:
    """Exclusive-create the sealed payload; never overwrite an existing lockbox."""
    path = Path(path)
    payload = {
        "marker": marker,
        "schema_version": "rebuild-lockbox-v1",
        "metadata": manifest_metadata,
        "sessions": sessions,
    }
    encoded = canonical_json_bytes(payload, pretty=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    descriptor = os.open(str(path), flags, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
    except Exception:
        # Do not delete or replace a sealed file after an uncertain partial write.
        raise
    return sha256_bytes(encoded)


def verify_lockbox_marker(path: str | Path, marker: str = LOCKBOX_MARKER) -> bool:
    """Read through the marker line only, never into the session payload."""
    # The marker is the first JSON field by construction. Reading line-by-line and
    # stopping here avoids even pulling the first sealed session into memory.
    with Path(path).open("r", encoding="utf-8") as handle:
        for _ in range(8):
            line = handle.readline()
            if not line:
                return False
            if line.strip().startswith('"marker"'):
                return f'"marker": "{marker}"' in line
    return False


def _git_metadata(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, encoding="utf-8"
        ).strip()
    try:
        return {
            "git_commit": run("rev-parse", "HEAD"),
            "git_branch": run("branch", "--show-current"),
            "code_dirty": bool(run("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "UNKNOWN", "git_branch": "UNKNOWN", "code_dirty": True}


def verify_existing_outputs(
    config: dict[str, Any], root: Path, config_hash: str, input_paths: dict[str, Path],
    output_paths: dict[str, Path],
) -> dict[str, Any]:
    manifest_path = output_paths["manifest"]
    if not manifest_path.is_file():
        existing = [str(path) for path in output_paths.values() if path.exists()]
        if existing:
            raise SourceDataContradiction(
                f"partial rebuild exists without manifest; refusing to regenerate lockbox: {existing}"
            )
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["config_hash"] != config_hash:
        raise SourceDataContradiction("config changed; existing lockbox cannot be regenerated")
    for name, path in input_paths.items():
        if sha256_file(path) != manifest["input_sha256"][name]:
            raise SourceDataContradiction(f"input changed after lockbox creation: {name}")
    for key in ("canonical_sessions", "lockbox_sessions", "splits"):
        path = output_paths[key]
        if sha256_file(path) != manifest["output_sha256"][path.name]:
            raise SourceDataContradiction(f"output hash mismatch: {path}")
    if not verify_lockbox_marker(
        output_paths["lockbox_sessions"], config["lockbox"]["marker"]
    ):
        raise SourceDataContradiction("lockbox marker missing")
    return manifest
