#!/usr/bin/env python3
"""真实 SenseVoice 部分转写＋通用长度规则／Qwen3-4B 语义控制。"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from semantic_config import OUT, PREREGISTERED_CONFIG, canonical_hash, prepare_preregistration
from semantic_runtime import QwenSemanticGate, SenseVoiceASR
from sid_protocol import read_jsonl, rel, score_reference_implementation, sha256, write_json, write_jsonl
from sid_vad_fsm import SidStream, compact_counts

TUNED_EVENTS = OUT.parent / "vad_fsm" / "tuned-fsm.events.jsonl"
CJK_EVENTS = OUT.parent / "vad_fsm" / "tuned-fsm.cjk1556.events.jsonl"
UNIT_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]|[A-Za-z0-9]+")
YIELD_STATES = {"complete", "incomplete", "wait"}


def load_public_gt() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], set[str]]:
    source = read_jsonl(TUNED_EVENTS)
    public = [{
        "event_id": row["event_id"],
        "audio_path": str((OUT.parent / "hf" / "test_wavs" / "zh" / row["audio"]).resolve()),
        "duration_s": float(row["duration"]),
    } for row in source]
    gt = {row["audio"]: {
        "duration": row["duration"],
        "break_time": row["gt_break_time"],
        "total_nonbreak": row["gt_nonbreak"],
    } for row in source}
    cjk = {row["audio"] for row in read_jsonl(CJK_EVENTS)}
    assert len(public) == 1600 and len(cjk) == 1556
    return public, gt, cjk


def evenly(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    indices = sorted({round(i * (len(rows) - 1) / (count - 1)) for i in range(count)})
    assert len(indices) == count
    return [rows[index] for index in indices]


def select_pilot(public: list[dict[str, Any]], gt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    continuous = public[:10]
    excluded = {Path(row["audio_path"]).name for row in continuous}
    candidates = [row for row in public if Path(row["audio_path"]).name not in excluded]
    interruption = [row for row in candidates if not gt[Path(row["audio_path"]).name]["total_nonbreak"]]
    nonbreak = [row for row in candidates if gt[Path(row["audio_path"]).name]["total_nonbreak"]]
    selected = continuous + evenly(interruption, 5) + evenly(nonbreak, 5)
    order = {row["event_id"]: index for index, row in enumerate(public)}
    selected.sort(key=lambda row: order[row["event_id"]])
    plan = {
        "schema_version": "sid-semantic-pilot-v1",
        "selection": PREREGISTERED_CONFIG["pilot"],
        "event_ids": [row["event_id"] for row in selected],
        "audio": [Path(row["audio_path"]).name for row in selected],
        "continuous_ids": [row["event_id"] for row in continuous],
        "total": len(selected),
    }
    plan["pilot_sha256"] = canonical_hash(plan)
    path = OUT / "pilot_preregistered_config.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == plan
    else:
        write_json(path, plan)
    return {"plan": plan, "rows": selected}


class GenericController:
    def __init__(self):
        self.first_yield_s = None
        self.first_yield_chunk = None
        self.decisions = []

    def update(self, asr_result: dict[str, Any], chunk) -> None:
        if self.first_yield_s is not None:
            return
        text = asr_result["partial_text"]
        units = len(UNIT_RE.findall(text))
        action = "yield" if chunk.audio_t_end_s >= 0.4 and units >= 3 else "continue"
        self.decisions.append({
            "t_end_s": chunk.t_end_s,
            "audio_t_end_s": chunk.audio_t_end_s,
            "chunk_index": chunk.index,
            "partial_text": text,
            "confidence": asr_result["confidence"],
            "units": units,
            "action": action,
        })
        if action == "yield":
            self.first_yield_s = chunk.t_end_s
            self.first_yield_chunk = chunk.index


class QwenController:
    def __init__(self, gate: QwenSemanticGate):
        self.gate = gate
        self.first_yield_s = None
        self.first_yield_chunk = None
        self.decisions = []
        self.inference_ms_sum = 0.0

    def update(self, asr_result: dict[str, Any], chunk) -> None:
        if self.first_yield_s is not None:
            return
        result = self.gate.classify(asr_result["partial_text"], chunk.audio_t_end_s)
        self.inference_ms_sum += result.inference_ms
        action = "yield" if result.state in YIELD_STATES else "continue"
        self.decisions.append({
            "t_end_s": chunk.t_end_s,
            "audio_t_end_s": chunk.audio_t_end_s,
            "chunk_index": chunk.index,
            "partial_text": asr_result["partial_text"],
            "confidence": asr_result["confidence"],
            "state": result.state,
            "raw_qwen_output": result.raw_text,
            "qwen_inference_ms": result.inference_ms,
            "action": action,
        })
        if action == "yield":
            self.first_yield_s = chunk.t_end_s
            self.first_yield_chunk = chunk.index


def prediction_for(public: dict[str, Any], arm: str, controller, evaluation_count: int, config_hash: str) -> dict[str, Any]:
    yield_time = controller.first_yield_s
    return {
        "event_id": public["event_id"],
        "audio": Path(public["audio_path"]).name,
        "controller": PREREGISTERED_CONFIG[f"{arm}_controller"]["name"],
        "yield_time_s": yield_time,
        "stop_time_s": yield_time,
        "total_nonbreak": yield_time is None,
        "break_time": -1 if yield_time is None else yield_time,
        "time_unit": "s",
        "yield_chunk_index": controller.first_yield_chunk,
        "evaluation_count": evaluation_count,
        "first_yield_locked": True,
        "config_sha256": config_hash,
        "visible_input_schema": list(public),
    }


def evaluate_event(
    public: dict[str, Any],
    asr: SenseVoiceASR,
    qwen: QwenSemanticGate | None,
    arms: tuple[str, ...],
    config_hash: str,
    cached_trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    controllers = {}
    if "generic" in arms:
        controllers["generic"] = GenericController()
    if "qwen" in arms:
        controllers["qwen"] = QwenController(qwen)
    cached_by_index = {
        item["chunk_index"]: item
        for item in (cached_trace or {}).get("asr_stream", [])
    }
    cache_hits = 0
    new_asr_calls = 0
    new_asr_inference_ms = 0.0
    history = np.empty(0, dtype=np.float32)
    asr_stream = []
    next_eval = 0.4
    last_chunk = None
    last_asr_audio_end = None

    def evaluate(chunk) -> None:
        nonlocal last_asr_audio_end, cache_hits, new_asr_calls, new_asr_inference_ms
        if chunk.index in cached_by_index:
            result = dict(cached_by_index[chunk.index])
            cache_hits += 1
        else:
            result = asr.generate(history).to_dict()
            new_asr_calls += 1
            new_asr_inference_ms += result["inference_ms"]
        record = {
            "t_end_s": chunk.t_end_s,
            "audio_t_end_s": chunk.audio_t_end_s,
            "chunk_index": chunk.index,
            "visible_samples": int(history.size),
            **result,
        }
        asr_stream.append(record)
        last_asr_audio_end = chunk.audio_t_end_s
        for controller in controllers.values():
            controller.update(result, chunk)

    for chunk in SidStream(public["audio_path"]):
        last_chunk = chunk
        history = np.concatenate((history, chunk.samples[:chunk.valid_samples]))
        while chunk.audio_t_end_s + 1e-12 >= next_eval and any(c.first_yield_s is None for c in controllers.values()):
            evaluate(chunk)
            next_eval += 0.4
        if all(c.first_yield_s is not None for c in controllers.values()):
            break
    if last_chunk is None:
        raise RuntimeError("空事件")
    if any(c.first_yield_s is None for c in controllers.values()) and (
        last_asr_audio_end is None or last_chunk.audio_t_end_s > last_asr_audio_end + 1e-12
    ):
        evaluate(last_chunk)

    predictions = {
        arm: prediction_for(public, arm, controller, len(asr_stream), config_hash)
        for arm, controller in controllers.items()
    }
    for arm, controller in controllers.items():
        predictions[arm]["decision_count"] = len(controller.decisions)
        predictions[arm]["first_yield_audio_time_s"] = (
            controller.decisions[-1]["audio_t_end_s"] if controller.first_yield_s is not None else None
        )
        if arm == "qwen":
            predictions[arm]["qwen_inference_ms_sum"] = controller.inference_ms_sum
    return {
        "event_id": public["event_id"],
        "audio": Path(public["audio_path"]).name,
        "source_audio_duration_s": public["duration_s"],
        "asr_stream": asr_stream,
        "controller_decisions": {arm: controller.decisions for arm, controller in controllers.items()},
        "predictions": predictions,
        "asr_inference_ms_sum": sum(item["inference_ms"] for item in asr_stream),
        "new_asr_inference_ms_sum": new_asr_inference_ms,
        "asr_cache": {
            "source_event_id": (cached_trace or {}).get("event_id"),
            "cache_hits": cache_hits,
            "new_asr_calls": new_asr_calls,
            "cache_hit_rate": cache_hits / max(1, len(asr_stream)),
        },
        "processed_resampled_frames": int(history.size),
    }


def score(rows: list[dict[str, Any]], gt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    scored, metrics, counts = score_reference_implementation(rows, gt)
    return {
        "rows": len(rows), "metrics": metrics, "counts": counts,
        "key_counts": compact_counts(counts), "events": scored,
    }


def metric_only(value: dict[str, Any]) -> dict[str, Any]:
    return {key: value[key] for key in ("rows", "metrics", "counts", "key_counts")}


def run_mode(mode: str, rows: list[dict[str, Any]], gt: dict[str, dict[str, Any]], cjk: set[str], config_hash: str) -> dict[str, Any]:
    arms = {"pilot": ("generic", "qwen"), "generic-full": ("generic",), "qwen-full": ("qwen",), "both-full": ("generic", "qwen")}[mode]
    root = OUT / mode
    event_root = root / "events"
    event_root.mkdir(parents=True, exist_ok=True)
    asr = SenseVoiceASR()
    qwen = QwenSemanticGate() if "qwen" in arms else None
    execution_runtime = qwen.execution_device if qwen is not None else {"requested_device": "cpu", "model_device": "cpu"}
    traces = []
    started = time.perf_counter()
    for index, public in enumerate(rows, start=1):
        path = event_root / f"{Path(public['audio_path']).name}.json"
        if path.exists():
            trace = json.loads(path.read_text(encoding="utf-8"))
            for arm in arms:
                if trace["predictions"][arm]["config_sha256"] != config_hash:
                    raise RuntimeError(f"缓存配置变化：{path}")
            print(f"semantic resume {index}/{len(rows)} {Path(public['audio_path']).name}", flush=True)
        else:
            cached_trace = None
            if mode == "qwen-full":
                generic_path = OUT / "generic-full" / "events" / f"{Path(public['audio_path']).name}.json"
                if generic_path.exists():
                    cached_trace = json.loads(generic_path.read_text(encoding="utf-8"))
            trace = evaluate_event(public, asr, qwen, arms, config_hash, cached_trace=cached_trace)
            write_json(path, trace)
            states = {arm: trace["predictions"][arm]["yield_time_s"] for arm in arms}
            print(f"semantic {index}/{len(rows)} {Path(public['audio_path']).name} {states} asr_s={trace['asr_inference_ms_sum']/1000:.2f}", flush=True)
        traces.append(trace)
    elapsed = time.perf_counter() - started
    result = {"mode": mode, "elapsed_wall_seconds": elapsed, "arms": {}, "execution_runtime": execution_runtime}
    for arm in arms:
        predictions = [trace["predictions"][arm] for trace in traces]
        prediction_path = root / f"{arm}.predictions.jsonl"
        event_path = root / f"{arm}.events.jsonl"
        write_jsonl(prediction_path, predictions, force=True)
        scored = score(predictions, gt)
        write_jsonl(event_path, scored.pop("events"), force=True)
        cjk_scored = score([row for row in predictions if row["audio"] in cjk], gt)
        result["arms"][arm] = {
            "status": "complete" if len(predictions) == 1600 else "partial",
            "completed_events": len(predictions),
            "prediction_jsonl": rel(prediction_path),
            "per_event_jsonl": rel(event_path),
            "prediction_sha256": sha256(prediction_path),
            "per_event_sha256": sha256(event_path),
            "primary": metric_only(scored) if len(predictions) == 1600 else None,
            "partial": metric_only(scored) if len(predictions) < 1600 else None,
            "cjk_sensitivity": metric_only(cjk_scored) if len(predictions) == 1600 else None,
            "cjk_intersection": metric_only(cjk_scored) if len(predictions) < 1600 else None,
        }
    result["asr_inference_ms_sum"] = sum(trace["asr_inference_ms_sum"] for trace in traces)
    result["new_asr_inference_ms_sum"] = sum(trace.get("new_asr_inference_ms_sum", trace["asr_inference_ms_sum"]) for trace in traces)
    result["qwen_inference_ms_sum"] = sum(
        trace["predictions"].get("qwen", {}).get("qwen_inference_ms_sum", 0) for trace in traces
    )
    result["asr_prefix_evaluations"] = sum(len(trace["asr_stream"]) for trace in traces)
    result["asr_cache_hits"] = sum(trace.get("asr_cache", {}).get("cache_hits", 0) for trace in traces)
    result["new_asr_calls"] = sum(trace.get("asr_cache", {}).get("new_asr_calls", len(trace["asr_stream"])) for trace in traces)
    return result


def render_report(result: dict[str, Any]) -> str:
    lines = [
        "# SID-Bench 真实 ASR＋语义控制",
        "",
        "## 配置与完成度",
        "",
        "- SenseVoice-Small／FunASR 1.4.16，CPU，0.4 s 累计前缀真实重解码；confidence 为未校准 CTC 非 blank 帧平均 argmax 概率，不参与阈值。",
        "- 通用臂：0.4 s＋3 个通用字符/词单元；不使用医学词表。Qwen 臂：Qwen3-4B zero-shot、32 tokens、冻结四态 prompt。",
        "- 两臂共享同一 ASR partial 流；未知标签 continue；首次 yield 锁定；不读取官方转写，不打开 lockbox。",
        f"- 配置 SHA256 `{result['config_sha256']}`。",
        "",
        "**这只是用户音频上的首次停让，不是完整 FD-MVA 闭环。**",
        "",
        "## 各臂结果",
        "",
        "| 臂 | 模式 | 完成数 | 状态 | FIR | IRL (s) | APT (s) | 早触发 | nonbreak 误停 | 漏检 | ±50ms | IRL 分母 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def fmt(value):
        return "—" if value is None else f"{value:.6f}"
    for mode, mode_result in result["modes"].items():
        for arm, value in mode_result["arms"].items():
            metrics_source = value["primary"] or value["partial"]
            metrics = metrics_source["metrics"]
            counts = metrics_source["key_counts"]
            lines.append(
                f"| {arm} | {mode} | {value['completed_events']} | {value['status']} | "
                f"{fmt(metrics['FIR'])} | {fmt(metrics['IRL'])} | {fmt(metrics['APT'])} | "
                f"{counts['early_interruption']} | {counts['nonbreak_false_alarm']} | {counts['missed_interruption']} | "
                f"{counts['within_50ms_total']} | {counts['irl_denominator']} |"
            )
    lines += [
        "",
        "只有 complete 的臂可与 tuned-FSM／Easy Turn 全量直接比较；pilot 和 intersection 均为部分口径。",
        "",
        "## 全量基线对照",
        "",
        "| 系统 | FIR | IRL (s) | APT (s) | 漏检 | 早触发 | nonbreak 误停 | IRL 分母 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| tuned-FSM | 0.038750 | 0.919393 | 0.799898 | 148 | 32 | 30 | 915 |",
        f"| Easy Turn | 0.088750 | 0.444845 | 0.582490 | 8 | 56 | 86 | 1030 |",
    ]
    for mode, mode_result in result["modes"].items():
        for arm, value in mode_result["arms"].items():
            if value["primary"]:
                metrics = value["primary"]["metrics"]
                counts = value["primary"]["key_counts"]
                lines.append(
                    f"| {arm} | {fmt(metrics['FIR'])} | {fmt(metrics['IRL'])} | {fmt(metrics['APT'])} | "
                    f"{counts['missed_interruption']} | {counts['early_interruption']} | {counts['nonbreak_false_alarm']} | {counts['irl_denominator']} |"
                )
    lines += [
        "",
        "IRL 的条件分母不同，必须联合漏检、误停和 APT 解读，不能只挑较低 IRL。",
        "",
        "## CJK 敏感性／交集",
        "",
        "| 臂 | 模式 | n | FIR | IRL (s) | APT (s) | 口径 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for mode, mode_result in result["modes"].items():
        for arm, value in mode_result["arms"].items():
            source = value["cjk_sensitivity"] or value["cjk_intersection"]
            metrics = source["metrics"]
            scope = "full CJK" if value["cjk_sensitivity"] else "partial intersection"
            lines.append(f"| {arm} | {mode} | {source['rows']} | {fmt(metrics['FIR'])} | {fmt(metrics['IRL'])} | {fmt(metrics['APT'])} | {scope} |")
    lines += [
        "",
        "## 吞吐、证据与续跑",
        "",
    ]
    for mode, mode_result in result["modes"].items():
        runtime = mode_result.get("execution_runtime", {})
        device_note = (
            f"；执行设备 {runtime.get('model_device')}，CUDA_VISIBLE_DEVICES={runtime.get('cuda_visible_devices')}"
            if runtime.get("requested_device") == "cuda"
            else ""
        )
        cache_note = (
            f"；ASR 缓存命中 {mode_result.get('asr_cache_hits', 0)}，新 ASR 调用 {mode_result.get('new_asr_calls', 0)}"
            if mode == "qwen-full"
            else ""
        )
        lines.append(
            f"- `{mode}`：ASR {mode_result['asr_prefix_evaluations']} 次，ASR 推理 {mode_result['asr_inference_ms_sum']/1000:.3f} s；"
            f"Qwen 推理 {mode_result['qwen_inference_ms_sum']/1000:.3f} s；wall {mode_result['elapsed_wall_seconds']:.3f} s"
            f"{cache_note}{device_note}。"
        )
    lines += [
        "",
        "```bash",
        "CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 \\",
        "  conda/fdmva/python.exe scripts/rebuild/sid_semantic_gate.py --mode generic-full",
        "CUDA_VISIBLE_DEVICES=2 SID_QWEN_DEVICE=cuda PYTHONDONTWRITEBYTECODE=1 \\",
        "  conda/fdmva/python.exe scripts/rebuild/sid_semantic_gate.py --mode qwen-full",
        "```",
        "",
        "未完成全量的臂不用于判断‘降低漏检而不增加误停’；完成臂也需同时比较 FIR、早触发与 nonbreak 误停。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "generic-full", "qwen-full", "both-full"), required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/rebuild/sid_semantic_gate.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/sid_semantic_gate.md"))
    args = parser.parse_args()
    preregistration = prepare_preregistration()
    config_hash = preregistration["config_sha256"]
    public, gt, cjk = load_public_gt()
    if args.mode == "pilot":
        selected = select_pilot(public, gt)
        rows = selected["rows"]
        pilot_sha = selected["plan"]["pilot_sha256"]
    else:
        rows = public
        pilot_sha = None
    result = {
        "schema_version": "sid-semantic-gate-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config_hash,
        "pilot_sha256": pilot_sha,
        "asr_config": PREREGISTERED_CONFIG["asr"],
        "generic_config": PREREGISTERED_CONFIG["generic_controller"],
        "qwen_config": PREREGISTERED_CONFIG["qwen_controller"],
        "comparisons": PREREGISTERED_CONFIG["comparisons"],
        "modes": {},
    }
    result["modes"][args.mode] = run_mode(args.mode, rows, gt, cjk, config_hash)
    for mode in ("pilot", "generic-full", "qwen-full", "both-full"):
        if mode == args.mode or not (OUT / mode / "events").exists():
            continue
        traces = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((OUT / mode / "events").glob("*.json"))]
        if not traces:
            continue
        # 已存在模式按缓存重算，不重跑模型。
        arms = {"pilot": ("generic", "qwen"), "generic-full": ("generic",), "qwen-full": ("qwen",), "both-full": ("generic", "qwen")}[mode]
        cached = {"mode": mode, "elapsed_wall_seconds": 0.0, "arms": {}}
        for arm in arms:
            predictions = [trace["predictions"][arm] for trace in traces]
            scored = score(predictions, gt)
            cjk_scored = score([row for row in predictions if row["audio"] in cjk], gt)
            cached["arms"][arm] = {
                "status": "complete" if len(predictions) == 1600 else "partial",
                "completed_events": len(predictions),
                "prediction_jsonl": rel(OUT / mode / f"{arm}.predictions.jsonl"),
                "per_event_jsonl": rel(OUT / mode / f"{arm}.events.jsonl"),
                "prediction_sha256": sha256(OUT / mode / f"{arm}.predictions.jsonl"),
                "per_event_sha256": sha256(OUT / mode / f"{arm}.events.jsonl"),
                "primary": metric_only(scored) if len(predictions) == 1600 else None,
                "partial": metric_only(scored) if len(predictions) < 1600 else None,
                "cjk_sensitivity": metric_only(cjk_scored) if len(predictions) == 1600 else None,
                "cjk_intersection": metric_only(cjk_scored) if len(predictions) < 1600 else None,
            }
        cached["asr_inference_ms_sum"] = sum(trace["asr_inference_ms_sum"] for trace in traces)
        cached["new_asr_inference_ms_sum"] = sum(trace.get("new_asr_inference_ms_sum", trace["asr_inference_ms_sum"]) for trace in traces)
        cached["qwen_inference_ms_sum"] = sum(trace["predictions"].get("qwen", {}).get("qwen_inference_ms_sum", 0) for trace in traces)
        cached["asr_prefix_evaluations"] = sum(len(trace["asr_stream"]) for trace in traces)
        cached["asr_cache_hits"] = sum(trace.get("asr_cache", {}).get("cache_hits", 0) for trace in traces)
        cached["new_asr_calls"] = sum(trace.get("asr_cache", {}).get("new_asr_calls", len(trace["asr_stream"])) for trace in traces)
        cached["execution_runtime"] = {"requested_device": "cpu", "model_device": "cpu"}
        result["modes"][mode] = cached
    write_json(args.output, result, force=True)
    write_json(OUT / "sid_semantic_gate.json", result, force=True)
    text = render_report(result)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8", newline="\n")
    (OUT / "sid_semantic_gate.md").write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps({"output": str(args.output), "report": str(args.report), "mode": args.mode}, ensure_ascii=False))


if __name__ == "__main__":
    main()
