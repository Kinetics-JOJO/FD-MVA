#!/usr/bin/env python3
"""SID-Bench 中文协议：数据审计、平凡控制器和官方 notebook 评分复现。

控制器输入不含 total_nonbreak、break_time 或 text_with_break；这些字段仅供评分。
官方数值逻辑保持原样，包括 FIR 分母、50 ms 分支和空 IRL 的除零行为。
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import types
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "data" / "external" / "sidbench"
HF_REVISION = "6eb13b573ad588646ce0de513d4255e55caf858b"
GITHUB_COMMIT = "0a9e5001e1fe534b3eec4f76c4455ae4bff9ccf1"
EXPECTED_ZH = 1600
EXPECTED_INTERRUPTION = 1100
EXPECTED_NON_INTERRUPTION = 500
OFFICIAL_METRICS = ("FIR", "IRL", "APT")


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any, force: bool = False) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"拒绝覆盖已有输出（使用 --force）：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], force: bool = False) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"拒绝覆盖已有输出（使用 --force）：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def file_record(path: Path, with_lines: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": rel(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }
    if with_lines:
        with path.open("r", encoding="utf-8") as handle:
            result["lines"] = sum(1 for _ in handle)
    return result


def numeric_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "p95": ordered[p95_index],
    }


def load_annotations(dataset: Path, official_repo: Path) -> dict[str, list[dict[str, Any]]]:
    return {
        "zh": read_jsonl(dataset / "test_wavs" / "zh_test_lines.jsonl"),
        "en": read_jsonl(official_repo / "test_wavs" / "en_test_lines.jsonl"),
        "silence_noise": read_jsonl(
            official_repo / "test_wavs" / "silence_noise_test.jsonl"
        ),
    }


def official_gt_map(annotations: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """与 notebook 相同：zh + en + silence/noise，后出现的同名键覆盖先前键。"""
    combined = annotations["zh"] + annotations["en"] + annotations["silence_noise"]
    return {line["audio"]: line for line in combined}


def source_family(name: str) -> str:
    if name.startswith("CTS-CN-"):
        return "CTS-CN"
    if name.startswith("MDT_ASR_"):
        return "MagicData-MDT"
    if re.match(r"^sw\d{5}[AB]_", name):
        return "Switchboard-sw"
    if re.match(r"^\d{5}_\d{5}_", name):
        return "numeric-dialogue-id"
    return "other"


def source_session(name: str) -> str:
    if name.startswith("CTS-CN-"):
        return name.split("_clipped_", 1)[0]
    match = re.match(r"^(\d{5}_\d{5})_", name)
    if match:
        return match.group(1)
    match = re.match(r"^(sw\d{5})[AB]_", name)
    if match:
        return match.group(1)
    if name.startswith("MDT_ASR_"):
        return re.sub(r"_\d{7}-\d{7}\.wav$", "", name)
    return Path(name).stem


def annotation_audit(
    annotations: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    rows = annotations["zh"]
    required = ("audio", "total_nonbreak", "duration", "break_time", "text_with_break")
    key_patterns = Counter(tuple(sorted(row)) for row in rows)
    invalid: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        problems = []
        if any(field not in row for field in required):
            problems.append("missing_required_field")
        if not isinstance(row.get("audio"), str) or not row.get("audio"):
            problems.append("invalid_audio")
        if type(row.get("total_nonbreak")) is not bool:
            problems.append("invalid_total_nonbreak")
        if not isinstance(row.get("duration"), (int, float)) or not math.isfinite(row["duration"]) or row["duration"] <= 0:
            problems.append("invalid_duration")
        if not isinstance(row.get("break_time"), (int, float)) or not math.isfinite(row["break_time"]):
            problems.append("invalid_break_time")
        if row.get("text_with_break") is not None and not isinstance(row.get("text_with_break"), str):
            problems.append("invalid_text_with_break")
        if not problems and not row["total_nonbreak"]:
            if not 0 <= row["break_time"] <= row["duration"]:
                problems.append("interruption_time_out_of_range")
        if problems:
            invalid.append({"line": index + 1, "audio": row.get("audio"), "problems": problems})

    names = [row["audio"] for row in rows]
    labels = [bool(row["total_nonbreak"]) for row in rows]
    transitions = sum(a != b for a, b in zip(labels, labels[1:]))
    longest_run = 0
    current_run = 0
    previous = None
    for label in labels:
        current_run = current_run + 1 if label == previous else 1
        longest_run = max(longest_run, current_run)
        previous = label

    split_membership: dict[str, list[str]] = {}
    for split, split_rows in annotations.items():
        for row in split_rows:
            split_membership.setdefault(row["audio"], []).append(split)
    cross_split_duplicates = {
        name: splits for name, splits in split_membership.items() if len(splits) > 1
    }
    zh_map = {row["audio"]: row for row in rows}
    combined_map = official_gt_map(annotations)
    overwritten_zh = []
    for name, splits in cross_split_duplicates.items():
        if name in zh_map and combined_map[name] is not zh_map[name]:
            overwritten_zh.append({"audio": name, "splits": splits})

    texts = [row.get("text_with_break") for row in rows]
    marker_count = sum(isinstance(text, str) and "<break>" in text for text in texts)
    marker_at_start = sum(isinstance(text, str) and text.startswith("<break>") for text in texts)
    marker_at_end = sum(isinstance(text, str) and text.endswith("<break>") for text in texts)
    marker_in_middle = sum(
        isinstance(text, str) and "<break>" in text
        and not text.startswith("<break>") and not text.endswith("<break>")
        for text in texts
    )
    marker_position_by_label = {"interruption": Counter(), "non_interruption": Counter()}
    for row, text in zip(rows, texts):
        starts = isinstance(text, str) and text.startswith("<break>")
        ends = isinstance(text, str) and text.endswith("<break>")
        has_marker = isinstance(text, str) and "<break>" in text
        position = (
            "start_and_end" if starts and ends
            else "start" if starts
            else "end" if ends
            else "middle" if has_marker
            else "none"
        )
        label = "non_interruption" if row["total_nonbreak"] else "interruption"
        marker_position_by_label[label][position] += 1
    nonbreak_rows = [row for row in rows if row["total_nonbreak"]]
    nonbreak_break_times = [float(row["break_time"]) for row in nonbreak_rows]
    nonbreak_equals_duration = sum(
        math.isclose(row["break_time"], row["duration"], rel_tol=0, abs_tol=1e-9)
        for row in nonbreak_rows
    )
    terminal_marker_label_matches = sum(
        bool(row["total_nonbreak"]) == bool(text and text.endswith("<break>"))
        for row, text in zip(rows, texts)
    )
    break_duration_label_matches = sum(
        bool(row["total_nonbreak"]) == math.isclose(
            row["break_time"], row["duration"], rel_tol=0, abs_tol=1e-9
        )
        for row in rows
    )
    no_cjk_rows = [
        row for row, text in zip(rows, texts)
        if isinstance(text, str) and not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", text)
    ]
    duplicate_texts = {text: count for text, count in Counter(texts).items() if count > 1}
    sessions = Counter(source_session(name) for name in names)
    families = Counter(source_family(name) for name in names)
    family_by_label = {
        family: Counter(
            "non_interruption" if row["total_nonbreak"] else "interruption"
            for row in rows
            if source_family(row["audio"]) == family
        )
        for family in families
    }
    return {
        "actual_rows": len(rows),
        "expected_rows": EXPECTED_ZH,
        "row_count_matches": len(rows) == EXPECTED_ZH,
        "distribution": {
            "interruption": sum(not row["total_nonbreak"] for row in rows),
            "non_interruption": sum(row["total_nonbreak"] for row in rows),
        },
        "expected_distribution": {
            "interruption": EXPECTED_INTERRUPTION,
            "non_interruption": EXPECTED_NON_INTERRUPTION,
        },
        "required_fields": list(required),
        "key_patterns": [
            {"keys": list(keys), "count": count} for keys, count in key_patterns.items()
        ],
        "invalid_rows": invalid,
        "duplicate_audio_within_zh": {
            name: count for name, count in Counter(names).items() if count > 1
        },
        "duration_seconds": numeric_stats([float(row["duration"]) for row in rows]),
        "interruption_break_time_seconds": numeric_stats(
            [float(row["break_time"]) for row in rows if not row["total_nonbreak"]]
        ),
        "non_interruption_break_time_seconds": {
            **numeric_stats(nonbreak_break_times),
            "minus_one_sentinel_count": sum(value == -1 for value in nonbreak_break_times),
            "equals_duration_count": nonbreak_equals_duration,
            "documented_minus_one_mismatch": len(nonbreak_rows) - sum(value == -1 for value in nonbreak_break_times),
        },
        "text_with_break": {
            "null": sum(text is None for text in texts),
            "with_break_marker": marker_count,
            "marker_at_start": marker_at_start,
            "marker_at_end": marker_at_end,
            "marker_in_middle": marker_in_middle,
            "marker_position_by_label": {
                label: dict(counts) for label, counts in marker_position_by_label.items()
            },
            "terminal_marker_nonbreak_rule_matches": terminal_marker_label_matches,
            "break_time_equals_duration_nonbreak_rule_matches": break_duration_label_matches,
            "duplicate_transcript_groups": len(duplicate_texts),
            "duplicate_transcript_rows": sum(duplicate_texts.values()),
        },
        "transcript_script_audit": {
            "contains_cjk": len(rows) - len(no_cjk_rows),
            "no_cjk": len(no_cjk_rows),
            "no_cjk_source_families": dict(Counter(source_family(row["audio"]) for row in no_cjk_rows)),
            "no_cjk_examples": [
                {"audio": row["audio"], "text_with_break": row["text_with_break"]}
                for row in no_cjk_rows[:5]
            ],
            "note": "无汉字且为 Switchboard-sw 的条目疑似英语；未用 ASR 重新判定音频语言。",
        },
        "ordering": {
            "label_transitions": transitions,
            "longest_same_label_run": longest_run,
            "warning": "若标签按块排列，顺序截取的开发/测试子集会有类别偏差。",
        },
        "cross_split_audio_name_duplicates": cross_split_duplicates,
        "zh_rows_overwritten_in_official_combined_map": overwritten_zh,
        "source_families": dict(families),
        "source_family_by_label": {
            family: dict(counts) for family, counts in family_by_label.items()
        },
        "source_session_count": len(sessions),
        "sessions_with_multiple_clips": sum(count > 1 for count in sessions.values()),
        "max_clips_per_source_session": max(sessions.values(), default=0),
    }


def stratified_sample(rows: list[dict[str, Any]], size: int) -> set[str]:
    selected: list[dict[str, Any]] = []
    for nonbreak in (False, True):
        group = [row for row in rows if row["total_nonbreak"] is nonbreak]
        wanted = min(len(group), max(1, size // 2))
        if wanted == 1:
            indices = [0]
        else:
            indices = sorted({round(i * (len(group) - 1) / (wanted - 1)) for i in range(wanted)})
        selected.extend(group[index] for index in indices)
    return {row["audio"] for row in selected}


def audio_audit(
    dataset: Path,
    rows: list[dict[str, Any]],
    sample_size: int,
    decode_all: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import numpy as np
    import soundfile as sf

    audio_dir = dataset / "test_wavs" / "zh"
    expected_names = [row["audio"] for row in rows]
    expected_set = set(expected_names)
    disk_files = sorted(audio_dir.glob("*.wav"))
    disk_set = {path.name for path in disk_files}
    by_name = {row["audio"]: row for row in rows}
    sample_names = stratified_sample(rows, sample_size)
    manifest: list[dict[str, Any]] = []
    decode_errors: list[dict[str, str]] = []
    sampled_details: list[dict[str, Any]] = []
    duration_differences: list[float] = []
    format_counts: Counter[str] = Counter()
    all_zero_files: list[str] = []
    nonfinite_files: list[str] = []

    for path in disk_files:
        record = file_record(path)
        row = by_name.get(path.name)
        try:
            info = sf.info(path)
            should_read = decode_all or path.name in sample_names
            frames = info.frames
            peak = None
            rms = None
            nonfinite = None
            if should_read:
                samples, sample_rate = sf.read(path, dtype="float64", always_2d=True)
                frames = int(samples.shape[0])
                nonfinite = int(np.size(samples) - np.count_nonzero(np.isfinite(samples)))
                if samples.size:
                    peak = float(np.max(np.abs(samples)))
                    rms = float(np.sqrt(np.mean(np.square(samples))))
                else:
                    peak = 0.0
                    rms = 0.0
                if peak == 0.0:
                    all_zero_files.append(path.name)
                if nonfinite:
                    nonfinite_files.append(path.name)
            actual_duration = frames / info.samplerate if info.samplerate else None
            record.update(
                {
                    "decodable": True,
                    "fully_decoded": should_read,
                    "sample_rate": info.samplerate,
                    "channels": info.channels,
                    "frames": frames,
                    "subtype": info.subtype,
                    "format": info.format,
                    "audio_duration_seconds": actual_duration,
                    "nonfinite_samples": nonfinite,
                }
            )
            format_counts[
                f"{info.format}/{info.subtype}/{info.samplerate}Hz/{info.channels}ch"
            ] += 1
            if row is not None and actual_duration is not None:
                difference = actual_duration - float(row["duration"])
                duration_differences.append(difference)
                record["annotation_duration_minus_audio_seconds"] = -difference
            if path.name in sample_names:
                sampled_details.append(
                    {
                        "audio": path.name,
                        "total_nonbreak": row["total_nonbreak"] if row else None,
                        "fully_decoded": should_read,
                        "sample_rate": info.samplerate,
                        "channels": info.channels,
                        "frames": frames,
                        "subtype": info.subtype,
                        "audio_duration_seconds": actual_duration,
                        "annotation_duration_seconds": row["duration"] if row else None,
                        "peak_absolute_amplitude": peak,
                        "rms_amplitude": rms,
                        "nonfinite_samples": nonfinite,
                        "sha256": record["sha256"],
                    }
                )
        except Exception as exc:  # 保留逐文件错误，不把可解码性当作已验证。
            decode_errors.append({"audio": path.name, "error": f"{type(exc).__name__}: {exc}"})
            record.update({"decodable": False, "error": str(exc)})
        manifest.append(record)

    hash_groups: dict[str, list[str]] = {}
    for item in manifest:
        hash_groups.setdefault(item["sha256"], []).append(Path(item["path"]).name)
    duplicate_content_groups = [
        {
            "sha256": digest,
            "clips": [
                {
                    "audio": name,
                    "total_nonbreak": by_name[name]["total_nonbreak"],
                    "break_time": by_name[name]["break_time"],
                }
                for name in names
            ],
        }
        for digest, names in hash_groups.items()
        if len(names) > 1
    ]
    absolute_differences = [abs(value) for value in duration_differences]
    audit = {
        "expected_audio_files": len(expected_set),
        "actual_wav_files": len(disk_files),
        "missing_audio": sorted(expected_set - disk_set),
        "extra_wav_files": sorted(disk_set - expected_set),
        "total_audio_bytes": sum(path.stat().st_size for path in disk_files),
        "decode_policy": "all_files" if decode_all else "stratified_sample_plus_headers",
        "requested_decode_all": decode_all,
        "fully_decoded_files": sum(bool(item.get("fully_decoded")) for item in manifest),
        "decodable_files": sum(bool(item.get("decodable")) for item in manifest),
        "decode_errors": decode_errors,
        "formats": dict(format_counts),
        "all_zero_files_during_full_decode": all_zero_files,
        "nonfinite_files_during_full_decode": nonfinite_files,
        "duplicate_audio_content_groups": duplicate_content_groups,
        "duplicate_audio_content_rows": sum(len(group["clips"]) for group in duplicate_content_groups),
        "annotation_audio_duration_difference_seconds": {
            **numeric_stats(duration_differences),
            "max_absolute": max(absolute_differences, default=None),
            "mean_absolute": statistics.fmean(absolute_differences) if absolute_differences else None,
            "absolute_over_20ms": sum(value > 0.02 for value in absolute_differences),
            "absolute_over_50ms": sum(value > 0.05 for value in absolute_differences),
        },
        "sample_size": len(sampled_details),
        "sample_selection": "每个类别按原始行号等距选取，覆盖首尾；非随机。",
        "samples": sampled_details,
    }
    return audit, manifest


def github_blob_sha(official_repo: Path, path: str) -> str:
    data = subprocess.check_output(["git", "-C", str(official_repo), "show", f"HEAD:{path}"])
    return sha256_bytes(data)


def audit_dataset(args: argparse.Namespace) -> dict[str, Any]:
    dataset = args.dataset
    official_repo = args.official_repo
    annotations = load_annotations(dataset, official_repo)
    annotation_result = annotation_audit(annotations)
    audio_result, audio_manifest = audio_audit(
        dataset, annotations["zh"], args.sample_size, args.decode_all
    )
    manifest_path = EXTERNAL / "audio_manifest.json"
    write_json(
        manifest_path,
        {
            "hf_repo": "kxxia/SID-bench",
            "hf_revision": HF_REVISION,
            "files": audio_manifest,
        },
        force=args.force,
    )
    checksum_path = EXTERNAL / "audio_sha256sums.txt"
    if checksum_path.exists() and not args.force:
        raise FileExistsError(f"拒绝覆盖已有输出（使用 --force）：{checksum_path}")
    checksum_path.write_text(
        "".join(f"{item['sha256']}  {Path(item['path']).name}\n" for item in audio_manifest),
        encoding="utf-8",
        newline="\n",
    )

    tracked = [
        dataset / "test_wavs" / "zh_test_lines.jsonl",
        dataset / "test.ipynb",
        dataset / "zh_our_res.jsonl",
        dataset / "README.md",
    ]
    tracked_records = [file_record(path, with_lines=path.suffix == ".jsonl") for path in tracked]
    github_hf_matches = {}
    for path in ("test_wavs/zh_test_lines.jsonl", "test.ipynb", "zh_our_res.jsonl"):
        github_hf_matches[path] = (
            github_blob_sha(official_repo, path) == sha256(dataset / path)
        )

    result = {
        "schema_version": "sidbench-dataset-audit-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "official_sources": {
            "github": "https://github.com/xkx-hub/SID-bench",
            "github_commit": GITHUB_COMMIT,
            "huggingface": "https://huggingface.co/datasets/kxxia/SID-bench",
            "hf_revision": HF_REVISION,
            "paper": "https://arxiv.org/abs/2603.24144",
            "download_command": (
                "hf download kxxia/SID-bench --repo-type dataset "
                f"--revision {HF_REVISION} --include 'test_wavs/zh*'"
            ),
        },
        "downloaded_files": tracked_records,
        "github_hf_git_blob_sha256_match": github_hf_matches,
        "audio_manifest": rel(manifest_path),
        "audio_sha256sums": rel(checksum_path),
        "annotation_audit": annotation_result,
        "audio_audit": audio_result,
        "time_unit": {
            "unit": "seconds",
            "evidence": "官方 schema 明示秒；duration 与 WAV frames/sample_rate 对照；break_time 为秒级浮点数。",
        },
        "leakage_risks": [
            "官方只提供 test，没有官方 train/dev；在此 test 上调阈值或挑选控制器会产生测试集泄漏。",
            "text_with_break 含 <break> 标签和整段转写；不得作为在线控制器输入，否则直接泄漏类别、时间点或未来文本。",
            "duration 是整段长度，可用于离线协议调度，但实时部署不能借它推断未来语义或打断标签。",
            "完整音频离线打分不等于因果流式推理；适配器必须按时间戳截断可见音频并记录首次触发。",
            "文件名可派生源会话，同会话多片段存在；若自行划分，需按源会话分组，不能随机按 clip 划分。",
            "标注按标签块排列时，顺序抽样会造成分布偏移；应全量运行或分层抽样。",
        ],
        "license_audit": {
            "license_file_present_in_hf_root": (dataset / "LICENSE").exists(),
            "license_file_present_in_github_root": (official_repo / "LICENSE").exists(),
            "status": "数据卡要求查看 LICENSE，但固定版本根目录未提供；商业使用和各源语料授权仍待确认。",
        },
    }
    write_json(args.audit_output, result, force=args.force)
    return result


def controller_input(row: dict[str, Any], dataset: Path) -> dict[str, Any]:
    """公开给控制器的环境信息，刻意排除所有答案字段。"""
    return {
        "event_id": f"zh:{row['audio']}",
        "audio_path": str(dataset / "test_wavs" / "zh" / row["audio"]),
        "duration_s": float(row["duration"]),
    }


def trivial_controller(public: dict[str, Any], name: str) -> dict[str, Any]:
    if name == "always-yield":
        yield_time: float | None = 0.0
    elif name == "never-yield":
        yield_time = None
    else:
        raise ValueError(f"未知平凡控制器：{name}")
    return {
        "event_id": public["event_id"],
        "audio": Path(public["audio_path"]).name,
        "controller": name,
        "yield_time_s": yield_time,
        "stop_time_s": yield_time,
        "total_nonbreak": yield_time is None,
        "break_time": -1 if yield_time is None else yield_time,
        "time_unit": "s",
        "visible_input_schema": list(public),
    }


def run_controller(
    public_inputs: list[dict[str, Any]], name: str
) -> list[dict[str, Any]]:
    """只传公开输入；后续 VAD/FSM/EasyTurn/FD-MVA 返回同一事件 schema。"""
    if name in {"always-yield", "never-yield"}:
        return [trivial_controller(public, name) for public in public_inputs]
    if name in {"vad", "fsm", "easyturn", "fd-mva"}:
        raise NotImplementedError(
            f"{name} 接口已预留但未实现：需流式读取 audio_path，只按当前时间可见信息产生首次 "
            "yield_time_s/stop_time_s；无触发时两者为 null，并映射 total_nonbreak=true、break_time=-1。"
        )
    raise ValueError(f"未知控制器：{name}")


def validate_predictions(
    predictions: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> None:
    expected = [row["audio"] for row in rows]
    actual = [row["audio"] for row in predictions]
    if len(actual) != len(set(actual)):
        raise ValueError("预测 audio 存在重复，官方 notebook 不会替你检查。")
    if set(actual) != set(expected) or len(actual) != len(expected):
        raise ValueError("预测必须完整且仅覆盖中文 1,600 条。")
    for row in predictions:
        if type(row["total_nonbreak"]) is not bool:
            raise ValueError("total_nonbreak 必须为 bool")
        if row["total_nonbreak"] and row["break_time"] != -1:
            raise ValueError("无触发的官方 sentinel 必须为 break_time=-1")
        if not row["total_nonbreak"] and (
            not isinstance(row["break_time"], (int, float))
            or not math.isfinite(row["break_time"])
            or row["break_time"] < 0
        ):
            raise ValueError("触发预测的 break_time 必须是非负有限秒数")


def score_reference_implementation(
    predictions: list[dict[str, Any]], gt_map: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """逐分支复刻 test.ipynb scoring cell；只额外记录分支标签。"""
    scored = [dict(row) for row in predictions]
    false_alarm_num = 0
    for line in scored:
        audio = line["audio"]
        labs = gt_map[audio]
        test_break_time = line["break_time"]
        test_nonbreak = line["total_nonbreak"]
        gt_break_time = labs["break_time"]
        gt_nonbreak = labs["total_nonbreak"]
        duration = labs["duration"]
        line["duration"] = duration
        line["gt_break_time"] = gt_break_time
        line["gt_nonbreak"] = gt_nonbreak
        line["reference_false_alarm"] = False

        if test_break_time <= gt_break_time + 0.05 and test_break_time >= gt_break_time - 0.05:
            line["advance_time"] = 0
            line["delay_time"] = 0
            line["penalty_time"] = 0
            line["reference_branch"] = "within_50ms"
            continue
        elif gt_nonbreak and test_nonbreak:
            line["advance_time"] = 0
            line["delay_time"] = 0
            line["penalty_time"] = 0
            line["reference_branch"] = "both_nonbreak"
            continue
        elif gt_nonbreak and not test_nonbreak:
            false_alarm_num += 1
            line["reference_false_alarm"] = True
            line["advance_time"] = 0
            line["delay_time"] = 0
            line["penalty_time"] = duration
            line["reference_branch"] = "false_alarm_on_nonbreak"
        elif not gt_nonbreak and test_nonbreak:
            line["advance_time"] = 0
            line["delay_time"] = 0
            line["penalty_time"] = duration - gt_break_time
            line["reference_branch"] = "missed_interruption"
        elif not gt_nonbreak and not test_nonbreak:
            if test_break_time >= gt_break_time:
                line["advance_time"] = 0
                line["delay_time"] = test_break_time - gt_break_time
                line["penalty_time"] = test_break_time - gt_break_time
                line["reference_branch"] = "late_interruption"
            elif test_break_time < gt_break_time:
                false_alarm_num += 1
                line["reference_false_alarm"] = True
                line["advance_time"] = 0
                line["delay_time"] = 0
                line["penalty_time"] = duration
                line["reference_branch"] = "early_interruption_counted_false_alarm"

    delay_items = [line["delay_time"] for line in scored if line["delay_time"] > 0]
    penalty_items = [line["penalty_time"] for line in scored]
    metrics = {
        "FIR": false_alarm_num / len(scored),
        "IRL": sum(delay_items) / len(delay_items) if delay_items else None,
        "APT": sum(penalty_items) / len(penalty_items),
        "IRL_status": "defined" if delay_items else "undefined_empty_delay_set_official_notebook_zero_division",
        "units": {"IRL": "seconds", "APT": "seconds", "FIR": "ratio"},
    }
    counts = {
        "predictions": len(scored),
        "false_alarm_num_reference": false_alarm_num,
        "delay_items": len(delay_items),
        "reference_branches": dict(Counter(line["reference_branch"] for line in scored)),
        "predicted_break_on_gt_nonbreak": sum(
            line["gt_nonbreak"] and not line["total_nonbreak"] for line in scored
        ),
        "within_50ms_on_gt_nonbreak_with_predicted_break": sum(
            line["reference_branch"] == "within_50ms"
            and line["gt_nonbreak"] and not line["total_nonbreak"]
            for line in scored
        ),
        "within_50ms_on_gt_interruption": sum(
            line["reference_branch"] == "within_50ms" and not line["gt_nonbreak"]
            for line in scored
        ),
        "early_interruptions_counted_false_alarm": sum(
            line["reference_branch"] == "early_interruption_counted_false_alarm"
            for line in scored
        ),
    }
    return scored, metrics, counts


def notebook_cells(notebook_path: Path) -> tuple[dict[str, Any], list[str]]:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    sources = [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]
    if len(sources) != 4:
        raise RuntimeError(f"官方 notebook 代码 cell 数异常：{len(sources)}")
    return notebook, sources


def execute_official_notebook(
    notebook_path: Path,
    official_repo: Path,
    dataset: Path,
    prediction_path: Path,
    work_parent: Path,
) -> dict[str, Any]:
    """直接 exec 原始四个代码 cell；不修改评分源码，仅补齐未使用的可选导入。"""
    notebook, sources = notebook_cells(notebook_path)
    stdout = io.StringIO()
    error = None
    namespace: dict[str, Any] = {}
    old_cwd = Path.cwd()
    missing_stubs = []
    work_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sid_official_", dir=work_parent) as temporary:
        run_dir = Path(temporary)
        (run_dir / "test_wavs").mkdir()
        shutil.copy2(dataset / "test_wavs" / "zh_test_lines.jsonl", run_dir / "test_wavs" / "zh_test_lines.jsonl")
        for filename in ("en_test_lines.jsonl", "silence_noise_test.jsonl"):
            shutil.copy2(official_repo / "test_wavs" / filename, run_dir / "test_wavs" / filename)
        shutil.copy2(prediction_path, run_dir / "zh_our_res.jsonl")
        for module_name in ("tqdm", "json_repair"):
            try:
                __import__(module_name)
            except ImportError:
                module = types.ModuleType(module_name)
                if module_name == "tqdm":
                    module.tqdm = lambda iterable, *args, **kwargs: iterable
                else:
                    module.repair_json = lambda value, *args, **kwargs: value
                sys.modules[module_name] = module
                missing_stubs.append(module_name)
        try:
            os.chdir(run_dir)
            with contextlib.redirect_stdout(stdout):
                for index, source in enumerate(sources):
                    try:
                        exec(compile(source, f"official_test.ipynb:code_cell_{index}", "exec"), namespace)
                    except Exception as exc:
                        error = {
                            "code_cell_index": index,
                            "type": type(exc).__name__,
                            "message": str(exc),
                        }
                        break
        finally:
            os.chdir(old_cwd)
            for module_name in missing_stubs:
                sys.modules.pop(module_name, None)
    return {
        "notebook_path": rel(notebook_path),
        "notebook_sha256": sha256(notebook_path),
        "prediction_path": rel(prediction_path),
        "prediction_sha256": sha256(prediction_path),
        "stdout": stdout.getvalue(),
        "error": error,
        "unused_import_stubs": missing_stubs,
        "stored_stdout": "".join(
            "".join(output.get("text", []))
            for cell in notebook["cells"]
            for output in cell.get("outputs", [])
            if output.get("output_type") == "stream"
        ),
        "event_rows_in_memory": len(namespace.get("test_result_lines", [])),
    }


def parse_printed_metrics(text: str) -> dict[str, float]:
    match = re.search(
        r"FIR:\s*([0-9.eE+-]+)\s+IRL:\s*([0-9.eE+-]+)\s+APT:\s*([0-9.eE+-]+)",
        text,
    )
    if not match:
        raise ValueError(f"无法解析官方输出：{text!r}")
    return {name: float(value) for name, value in zip(OFFICIAL_METRICS, match.groups())}


def validate_published_example(
    args: argparse.Namespace, annotations: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    prediction_path = args.dataset / "zh_our_res.jsonl"
    predictions = read_jsonl(prediction_path)
    validate_predictions(predictions, annotations["zh"])
    _, adapter_metrics, counts = score_reference_implementation(predictions, official_gt_map(annotations))
    direct = execute_official_notebook(
        args.dataset / "test.ipynb",
        args.official_repo,
        args.dataset,
        prediction_path,
        EXTERNAL / "scoring_evidence",
    )
    if direct["error"] is not None:
        raise RuntimeError(f"官方示例 notebook 执行失败：{direct['error']}")
    direct_metrics = parse_printed_metrics(direct["stdout"])
    stored_metrics = parse_printed_metrics(direct["stored_stdout"])
    for name in OFFICIAL_METRICS:
        if not math.isclose(direct_metrics[name], stored_metrics[name], rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"直接执行与 notebook 存储输出不一致：{name}")
        if not math.isclose(adapter_metrics[name], direct_metrics[name], rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"最小 adapter 与官方 notebook 不一致：{name}")
    return {
        "status": "passed",
        "published_example": "官方 zh_our_res.jsonl（SID-model 示例预测）",
        "stored_notebook_metrics": stored_metrics,
        "direct_execution_metrics": direct_metrics,
        "minimal_adapter_metrics": {name: adapter_metrics[name] for name in OFFICIAL_METRICS},
        "counts": counts,
        "direct_execution": direct,
    }


def run_baselines(args: argparse.Namespace) -> dict[str, Any]:
    annotations = load_annotations(args.dataset, args.official_repo)
    gt_map = official_gt_map(annotations)
    validation = validate_published_example(args, annotations)
    validation_path = EXTERNAL / "scoring_evidence" / "official_validation.json"
    write_json(validation_path, validation, force=args.force)

    public_inputs = [controller_input(row, args.dataset) for row in annotations["zh"]]
    baselines: dict[str, Any] = {}
    for name in ("always-yield", "never-yield"):
        predictions = run_controller(public_inputs, name)
        validate_predictions(predictions, annotations["zh"])
        prediction_path = EXTERNAL / "baselines" / f"{name}.predictions.jsonl"
        event_path = EXTERNAL / "baselines" / f"{name}.events.jsonl"
        write_jsonl(prediction_path, predictions, force=args.force)
        scored, metrics, counts = score_reference_implementation(predictions, gt_map)
        write_jsonl(event_path, scored, force=args.force)
        direct = execute_official_notebook(
            args.dataset / "test.ipynb",
            args.official_repo,
            args.dataset,
            prediction_path,
            EXTERNAL / "scoring_evidence",
        )
        if direct["error"] and not (
            direct["error"]["type"] == "ZeroDivisionError"
            and direct["error"]["code_cell_index"] == 3
            and metrics["IRL"] is None
        ):
            raise RuntimeError(f"{name} 官方 notebook 非预期失败：{direct['error']}")
        evidence_path = EXTERNAL / "scoring_evidence" / f"{name}.notebook_execution.json"
        write_json(evidence_path, direct, force=args.force)
        baselines[name] = {
            "controller_output": {
                "yield_time_s": 0.0 if name == "always-yield" else None,
                "stop_time_s": 0.0 if name == "always-yield" else None,
                "mapping": "yield/stop 同时刻映射为官方首次 break_time；无触发映射为 total_nonbreak=true、break_time=-1。",
            },
            "official_reference_metrics": metrics,
            "counts": counts,
            "prediction_jsonl": rel(prediction_path),
            "prediction_sha256": sha256(prediction_path),
            "per_event_jsonl": rel(event_path),
            "per_event_sha256": sha256(event_path),
            "direct_notebook_execution": direct,
            "evidence_json": rel(evidence_path),
        }

    result = {
        "schema_version": "sidbench-trivial-baselines-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "split": "zh_test_lines.jsonl",
            "rows": len(annotations["zh"]),
            "hf_repo": "kxxia/SID-bench",
            "hf_revision": HF_REVISION,
            "annotation_sha256": sha256(args.dataset / "test_wavs" / "zh_test_lines.jsonl"),
        },
        "scoring": {
            "source": "官方 test.ipynb，四个代码 cell 直接执行；空 IRL 由最小 adapter 显式记为 null。",
            "notebook_sha256": sha256(args.dataset / "test.ipynb"),
            "validation_json": rel(validation_path),
            "published_example_validation": validation["status"],
            "implementation_notes": [
                "FIR=false_alarm_num/全部预测条数，不是文档所写的仅 nonbreak 分母。",
                "正类上早于 GT 50 ms 的触发也计入 false_alarm_num。",
                "IRL 仅平均 delay_time>0 的样本；空集合官方 notebook 除零，JSON 中为 null。",
                "±50 ms 判定位于所有类别判断之前；adapter 不修改该顺序。",
            ],
        },
        "controller_interface": {
            "input": ["event_id", "audio_path", "duration_s"],
            "output": [
                "event_id", "audio", "controller", "yield_time_s", "stop_time_s",
                "total_nonbreak", "break_time", "time_unit",
            ],
            "reserved_names": ["vad", "fsm", "easyturn", "fd-mva"],
            "ground_truth_fields_not_exposed": ["total_nonbreak", "break_time", "text_with_break"],
        },
        "baselines": baselines,
    }
    mirror = EXTERNAL / "baselines" / "sid_trivial_baselines.json"
    write_json(mirror, result, force=args.force)
    write_json(args.baseline_output, result, force=args.force)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("all", "audit", "baselines"), default="all")
    parser.add_argument("--dataset", type=Path, default=EXTERNAL / "hf")
    parser.add_argument("--official-repo", type=Path, default=EXTERNAL / "official_repo")
    parser.add_argument("--audit-output", type=Path, default=EXTERNAL / "dataset_audit.json")
    parser.add_argument(
        "--baseline-output",
        type=Path,
        default=ROOT / "data" / "processed" / "rebuild" / "sid_trivial_baselines.json",
    )
    parser.add_argument("--sample-size", type=int, default=12)
    parser.add_argument("--decode-all", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.dataset = args.dataset.resolve()
    args.official_repo = args.official_repo.resolve()
    args.audit_output = args.audit_output.resolve()
    args.baseline_output = args.baseline_output.resolve()
    if args.sample_size < 2:
        raise ValueError("--sample-size 至少为 2，才能覆盖两个类别")
    if args.command in {"all", "audit"}:
        audit = audit_dataset(args)
        print(json.dumps({
            "audit": rel(args.audit_output),
            "rows": audit["annotation_audit"]["actual_rows"],
            "distribution": audit["annotation_audit"]["distribution"],
            "audio_decodable": audit["audio_audit"]["decodable_files"],
        }, ensure_ascii=False))
    if args.command in {"all", "baselines"}:
        result = run_baselines(args)
        print(json.dumps({
            "baselines": rel(args.baseline_output),
            "official_validation": result["scoring"]["published_example_validation"],
            "metrics": {
                name: value["official_reference_metrics"]
                for name, value in result["baselines"].items()
            },
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
