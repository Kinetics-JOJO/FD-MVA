# -*- coding: utf-8 -*-
"""Build the unique FD-MVA canonical train/dev manifest and sealed lockbox.

Usage (project environment):
  conda/fdmva/python.exe scripts/rebuild/build_canonical.py \
      --config configs/rebuild_2026_11.yaml

A second run verifies input/config/output hashes and does not rewrite lockbox.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from scripts.rebuild.canonical import (  # noqa: E402
    SPLITS, SourceDataContradiction, assign_stratified_splits,
    canonical_json_bytes, load_jsonl, load_rebuild_config,
    prepare_canonical_sessions, resolve_input, resolve_output, sha256_file,
    split_metadata, verify_existing_outputs, write_lockbox_once,
)

GENERATED_COMMAND = (
    "conda/fdmva/python.exe scripts/rebuild/build_canonical.py "
    "--config configs/rebuild_2026_11.yaml"
)


def build(config_path: Path) -> dict:
    config, root, config_hash = load_rebuild_config(config_path)
    input_paths = {
        name: resolve_input(root, value)
        for name, value in config["inputs"].items()
        if not name.endswith("_audio_root")
    }
    output_paths = {
        key: resolve_output(root, config, key)
        for key in ("canonical_sessions", "lockbox_sessions", "splits", "manifest")
    }
    output_root = resolve_input(root, config["outputs"]["root"])
    if output_paths["manifest"].exists() or any(path.exists() for path in output_paths.values()):
        manifest = verify_existing_outputs(
            config, root, config_hash, input_paths, output_paths
        )
        print(json.dumps({
            "status": "VERIFIED_EXISTING_NO_REWRITE",
            "split_counts": manifest["split_counts"],
            "agent_segment_counts": manifest["agent_segment_counts"],
            "manifest": str(output_paths["manifest"]),
        }, ensure_ascii=False, indent=2))
        return manifest

    # Validate every source and WAV before creating any lockbox artifact.
    sessions = load_jsonl(input_paths["sessions_tts"])
    quality = json.loads(input_paths["tts_quality"].read_text(encoding="utf-8"))
    release_validation = json.loads(input_paths["release_validation"].read_text(encoding="utf-8"))
    redflag_words = [
        line.strip() for line in input_paths["redflag_lexicon"].read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    canonical, reconciliation = prepare_canonical_sessions(
        sessions, quality, release_validation, redflag_words, config,
        resolve_input(root, config["inputs"]["query_audio_root"]),
        resolve_input(root, config["inputs"]["tts_audio_root"]),
    )
    splits, split_meta = assign_stratified_splits(
        canonical, int(config["split"]["seed"]), config["split"]["ratios"]
    )
    n_lockbox = len(splits["lockbox"])
    if not int(config["split"]["min_lockbox_sessions"]) <= n_lockbox <= int(
        config["split"]["max_lockbox_sessions"]
    ):
        raise SourceDataContradiction(f"lockbox size outside configured bounds: {n_lockbox}")
    splits_payload = split_metadata(canonical, splits, split_meta, config["lockbox"])
    visible = [row for row in canonical if row["split"] in ("train", "dev")]
    lockbox = [row for row in canonical if row["split"] == "lockbox"]
    for row in lockbox:
        row["lockbox_marker"] = config["lockbox"]["marker"]

    output_root.mkdir(parents=True, exist_ok=True)
    lockbox_metadata = {
        "seed": config["split"]["seed"],
        "sessions": len(lockbox),
        "agent_segments": sum(row["n_segments"] for row in lockbox),
        "note": "No sample content may be opened until the single final frozen evaluation.",
    }
    lockbox_hash = write_lockbox_once(
        output_paths["lockbox_sessions"], lockbox, lockbox_metadata,
        config["lockbox"]["marker"],
    )
    canonical_encoded = b"".join(canonical_json_bytes(row) for row in visible)
    output_paths["canonical_sessions"].write_bytes(canonical_encoded)
    output_paths["splits"].write_bytes(canonical_json_bytes(splits_payload, pretty=True))

    from scripts.rebuild.canonical import _git_metadata, sha256_bytes
    output_hashes = {
        output_paths["canonical_sessions"].name: sha256_bytes(canonical_encoded),
        output_paths["lockbox_sessions"].name: lockbox_hash,
        output_paths["splits"].name: sha256_file(output_paths["splits"]),
    }
    split_counts = {sp: len(splits[sp]) for sp in SPLITS}
    agent_counts = {
        sp: splits_payload["_meta"]["per_split"][sp]["agent_segments"] for sp in SPLITS
    }
    agent_counts["total"] = sum(agent_counts.values())
    code_version = _git_metadata(root)
    code_version.update({
        "builder_sha256": sha256_file(Path(__file__)),
        "canonical_module_sha256": sha256_file(Path(__file__).with_name("canonical.py")),
    })
    manifest = {
        "schema_version": "rebuild-manifest-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generated_command": GENERATED_COMMAND,
        "config_path": str(config_path.resolve()),
        "config_hash": config_hash,
        "code_version": code_version,
        "input_files": {name: str(path) for name, path in sorted(input_paths.items())},
        "input_sha256": {name: sha256_file(path) for name, path in sorted(input_paths.items())},
        "output_sha256": output_hashes,
        "canonical_sessions_scope": "train+dev only; lockbox content is separately sealed",
        "row_counts": {
            "canonical_sessions": len(visible),
            "lockbox_sessions": len(lockbox),
            "total_sessions": len(canonical),
        },
        "user_segment_counts": {
            **split_counts, "total": len(canonical),
        },
        "agent_segment_counts": agent_counts,
        "split_counts": split_counts,
        "split_metadata": splits_payload["_meta"]["per_split"],
        "qc": reconciliation,
        "lockbox": {
            "file": output_paths["lockbox_sessions"].name,
            "marker": config["lockbox"]["marker"],
            "created_once": True,
            "content_read_after_write": False,
            "sha256": lockbox_hash,
            "access": config["lockbox"],
        },
        "legacy_test_role": config["lockbox"]["legacy_test_role"],
    }
    if manifest["row_counts"]["total_sessions"] != config["qc"]["expected_eligible_sessions"]:
        raise SourceDataContradiction("manifest session total mismatch")
    if agent_counts["total"] != config["qc"]["expected_kept_agent_segments"]:
        raise SourceDataContradiction("manifest agent total mismatch")
    output_paths["manifest"].write_bytes(canonical_json_bytes(manifest, pretty=True))
    print(json.dumps({
        "status": "BUILT",
        "rows": manifest["row_counts"],
        "agent_segments": agent_counts,
        "split_counts": split_counts,
        "redflag_sessions": {
            sp: splits_payload["_meta"]["per_split"][sp]["redflag_sessions"] for sp in SPLITS
        },
        "duplicate_text_groups": splits_payload["_meta"]["duplicate_text_group_count"],
        "output_root": str(output_root),
    }, ensure_ascii=False, indent=2))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=LAB / "configs/rebuild_2026_11.yaml")
    args = parser.parse_args()
    try:
        build(args.config)
    except (SourceDataContradiction, FileNotFoundError, ValueError) as exc:
        print(f"BUILD STOPPED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
