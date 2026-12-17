#!/usr/bin/env python3
"""Easy Turn × SID：冻结映射的因果部分/全量评估与断点续跑。"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from easyturn_config import EASY_ROOT, PREREGISTERED_CONFIG, canonical_hash, prepare_preregistration
from easyturn_runtime import EasyTurnRuntime
from sid_protocol import read_jsonl, rel, score_reference_implementation, sha256, write_json, write_jsonl
from sid_vad_fsm import SidStream, compact_counts

TUNED_EVENTS = EASY_ROOT.parent / "sidbench" / "vad_fsm" / "tuned-fsm.events.jsonl"
CJK_EVENTS = EASY_ROOT.parent / "sidbench" / "vad_fsm" / "tuned-fsm.cjk1556.events.jsonl"
PILOT_CONFIG_PATH = EASY_ROOT / "pilot_preregistered_config.json"
SMOKE_PATH = EASY_ROOT / "smoke" / "first_success.json"
YIELD_STATES = {"complete", "incomplete", "wait"}


def load_public_and_gt() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], set[str]]:
    rows = read_jsonl(TUNED_EVENTS)
    if len(rows) != 1600:
        raise RuntimeError("既有 GT 清单不是 1,600 条")
    public = [
        {
            "event_id": row["event_id"],
            "audio_path": str((EASY_ROOT.parent / "sidbench" / "hf" / "test_wavs" / "zh" / row["audio"]).resolve()),
            "duration_s": float(row["duration"]),
        }
        for row in rows
    ]
    gt = {
        row["audio"]: {
            "duration": row["duration"],
            "break_time": row["gt_break_time"],
            "total_nonbreak": row["gt_nonbreak"],
        }
        for row in rows
    }
    cjk = {row["audio"] for row in read_jsonl(CJK_EVENTS)}
    if len(cjk) != 1556:
        raise RuntimeError("既有 CJK 清单不是 1,556 条")
    return public, gt, cjk


def evenly(values: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if len(values) < count:
        raise RuntimeError("分层候选不足")
    indices = sorted({round(i * (len(values) - 1) / (count - 1)) for i in range(count)})
    if len(indices) != count:
        raise RuntimeError("等距选样产生重复位置")
    return [values[index] for index in indices]


def pilot_selection(public: list[dict[str, Any]], gt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    continuous = public[:20]
    excluded = {Path(row["audio_path"]).name for row in continuous}
    candidates = [row for row in public if Path(row["audio_path"]).name not in excluded]
    interruption = [row for row in candidates if not gt[Path(row["audio_path"]).name]["total_nonbreak"]]
    nonbreak = [row for row in candidates if gt[Path(row["audio_path"]).name]["total_nonbreak"]]
    stratified = evenly(interruption, 10) + evenly(nonbreak, 10)
    selected = continuous + stratified
    order = {row["event_id"]: index for index, row in enumerate(public)}
    selected.sort(key=lambda row: order[row["event_id"]])
    membership = {
        **{row["event_id"]: "continuous_first20" for row in continuous},
        **{row["event_id"]: "stratified20" for row in stratified},
    }
    plan = {
        "schema_version": "sid-easyturn-pilot-v1",
        "selection_policy": "先取连续前20；排除后按原顺序在两个 GT 类别各等距10条；不看 Easy Turn 输出。",
        "continuous_count": len(continuous),
        "stratified_count": len(stratified),
        "total": len(selected),
        "membership": membership,
        "selected_event_ids": [row["event_id"] for row in selected],
        "selected_audio": [Path(row["audio_path"]).name for row in selected],
        "no_result_based_selection": True,
    }
    plan["pilot_sha256"] = canonical_hash(plan)
    return {"plan": plan, "rows": selected}


def prepare_pilot(public: list[dict[str, Any]], gt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    selected = pilot_selection(public, gt)
    if PILOT_CONFIG_PATH.exists():
        stored = json.loads(PILOT_CONFIG_PATH.read_text(encoding="utf-8"))
        if stored != selected["plan"]:
            raise RuntimeError("pilot 预登记样本或规则已改变")
    else:
        write_json(PILOT_CONFIG_PATH, selected["plan"])
    return selected


def tupleize(value: Any) -> Any:
    return tuple(tupleize(item) for item in value) if isinstance(value, list) else value


def evaluate_event(
    public: dict[str, Any], runtime: EasyTurnRuntime, config_hash: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    history = np.empty(0, dtype=np.float32)
    next_evaluation = 0.4
    last_evaluation_audio_end: float | None = None
    last_chunk = None
    evaluations: list[dict[str, Any]] = []
    yield_time: float | None = None
    yield_state: str | None = None
    yield_chunk_index: int | None = None
    early_stopped = False

    def run_prediction(chunk) -> None:
        nonlocal history, last_evaluation_audio_end, yield_time, yield_state, yield_chunk_index
        generated = runtime.generate(history)
        state = generated.state
        mapped = "yield" if state in YIELD_STATES else "continue"
        evaluations.append({
            "t_end_s": chunk.t_end_s,
            "audio_t_end_s": chunk.audio_t_end_s,
            "chunk_index": chunk.index,
            "visible_samples": int(history.size),
            "mapped_action": mapped,
            **generated.to_dict(),
        })
        last_evaluation_audio_end = chunk.audio_t_end_s
        if mapped == "yield" and yield_time is None:
            yield_time = chunk.t_end_s
            yield_state = state
            yield_chunk_index = chunk.index

    for chunk in SidStream(public["audio_path"]):
        last_chunk = chunk
        if chunk.valid_samples:
            history = np.concatenate((history, chunk.samples[:chunk.valid_samples]))
        while chunk.audio_t_end_s + 1e-12 >= next_evaluation and yield_time is None:
            run_prediction(chunk)
            next_evaluation += 0.4
        if yield_time is not None:
            early_stopped = True
            break
    if last_chunk is None:
        raise RuntimeError("事件没有可见 chunk")
    if yield_time is None and (
        last_evaluation_audio_end is None
        or last_chunk.audio_t_end_s > last_evaluation_audio_end + 1e-12
    ):
        run_prediction(last_chunk)

    audio = Path(public["audio_path"]).name
    prediction = {
        "event_id": public["event_id"],
        "audio": audio,
        "controller": "easyturn",
        "yield_time_s": yield_time,
        "stop_time_s": yield_time,
        "total_nonbreak": yield_time is None,
        "break_time": -1 if yield_time is None else yield_time,
        "time_unit": "s",
        "yield_state": yield_state,
        "yield_chunk_index": yield_chunk_index,
        "evaluation_count": len(evaluations),
        "inference_ms_sum": sum(item["inference_ms"] for item in evaluations),
        "early_stopped_after_first_yield": early_stopped,
        "config_sha256": config_hash,
        "visible_input_schema": list(public),
        "state_mapping": {item: "yield" if item in YIELD_STATES else "continue" for item in ("complete", "incomplete", "backchannel", "wait")},
    }
    trace = {
        "event_id": public["event_id"],
        "audio": audio,
        "source_audio_duration_s": public["duration_s"],
        "processed_resampled_frames": int(history.size),
        "evaluations": evaluations,
        "prediction": prediction,
        "final_prompt_rng_state": runtime.prompt_rng.getstate(),
    }
    return prediction, trace


def score_rows(rows: list[dict[str, Any]], gt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    scored, metrics, counts = score_reference_implementation(rows, gt)
    return {"rows": len(rows), "metrics": metrics, "counts": counts, "key_counts": compact_counts(counts), "events": scored}


def metric_only(value: dict[str, Any]) -> dict[str, Any]:
    return {key: value[key] for key in ("rows", "metrics", "counts", "key_counts")}


def render_report(result: dict[str, Any]) -> str:
    smoke = result.get("smoke_evidence", {})
    prediction = smoke.get("prediction", {})
    lines = [
        "# Easy Turn × SID-Bench 因果评估",
        "",
        "## 官方版本与真实推理证据",
        "",
        "- GitHub `ASLP-lab/Easy-Turn` commit `fe175eaa8442c9a0834acf29f8640ee74c2aceca`。",
        "- Easy Turn HF revision `7d1f8b06776b575ac22e2fd4aa7913da2f4b8b98`；checkpoint SHA256 `1cb535bb0ffe3ffa0ac941bae4898aeb87adef7b88bb58f665af08eded6f6070`。",
        "- Qwen2.5-0.5B-Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775`。",
        "- 专用 Python 3.10.21；Torch/Torchaudio 2.1.0+cpu；Transformers 4.44.0；librosa 0.11.0。",
        "- NVML 无法核实 GPU 0/1 占用，因此全程 `CUDA_VISIBLE_DEVICES=-1`，未使用 GPU。",
        "",
        f"首次官方样本状态：**{smoke.get('status', 'missing')}**；原始状态标签：`{prediction.get('state')}`；推理耗时：{prediction.get('inference_ms')} ms；模型加载：{smoke.get('model_load_seconds')} s。",
        "",
        "原始生成文本：",
        "",
        "```text",
        prediction.get("raw_text", "尚无成功输出"),
        "```",
        "",
        "这只是本地真实生成证据，不是官方论文指标复现。",
        "",
        "## 冻结映射与当前完成度",
        "",
        "- complete/incomplete/wait → 首次 yield/stop；backchannel 与无法解析标签 → continue。",
        "- 每 0.4 s 对累计可见前缀重算，最终短尾也评估；首次 yield 后停止该事件。",
        "- 不读取 `text_with_break`，不打开 lockbox；CJK 清单复用既有冻结文件。",
        f"- 当前状态：**{result['status']}**；完成 {result['completed_events']} 条（本次选择集 {result['selected_events']} 条）。",
        f"- 配置 SHA256 `{result['config_sha256']}`；pilot SHA256 `{result.get('pilot_sha256')}`。",
        "",
        "**这只是用户音频上的首次停让，不是完整 FD-MVA 闭环。**",
        "",
    ]
    if result.get("primary_metrics"):
        primary = result["primary_metrics"]
        sensitivity = result["cjk_sensitivity"]
        def fmt(x):
            return "null" if x is None else f"{x:.6f}"
        lines += [
            "## 完整 zh 1,600 条官方评分",
            "",
            "| 范围 | n | FIR | IRL (s) | APT (s) | 早触发 | nonbreak 误停 | 漏检 | ±50ms | IRL 分母 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, value in (("official_zh_all", primary), ("CJK_sensitivity", sensitivity)):
            metrics, counts = value["metrics"], value["key_counts"]
            lines.append(
                f"| {name} | {value['rows']} | {fmt(metrics['FIR'])} | {fmt(metrics['IRL'])} | {fmt(metrics['APT'])} | "
                f"{counts['early_interruption']} | {counts['nonbreak_false_alarm']} | {counts['missed_interruption']} | "
                f"{counts['within_50ms_total']} | {counts['irl_denominator']} |"
            )
        comparison = result["comparison_analysis"]
        tuned = result["comparison_tuned_fsm"]["primary"]
        lines += [
            "",
            "## 与 tuned-FSM 全量同口径对照",
            "",
            "差值均为 Easy Turn − tuned-FSM；IRL/APT/FIR 越低越好，漏检和误停也越低越好。",
            "",
            "| 项目 | Easy Turn | tuned-FSM | 差值 |",
            "|---|---:|---:|---:|",
        ]
        for key, label in (("FIR", "FIR"), ("IRL", "IRL (s)"), ("APT", "APT (s)")):
            easy_value = primary["metrics"][key]
            tuned_value = tuned["metrics"][key]
            delta = easy_value - tuned_value if easy_value is not None and tuned_value is not None else None
            lines.append(f"| {label} | {fmt(easy_value)} | {fmt(tuned_value)} | {fmt(delta)} |")
        for key, label in (
            ("missed_interruption", "漏检"),
            ("early_interruption", "早触发"),
            ("nonbreak_false_alarm", "nonbreak 误停"),
            ("within_50ms_total", "±50ms"),
            ("irl_denominator", "IRL 分母"),
        ):
            easy_value = primary["key_counts"][key]
            tuned_value = tuned["key_counts"][key]
            lines.append(f"| {label} | {easy_value} | {tuned_value} | {easy_value - tuned_value:+d} |")
        lines += ["", comparison["interpretation"], ""]

    if result.get("partial_metrics"):
        lines += [
            "## Pilot 部分指标（不可与全量直接排名）",
            "",
            "| 范围 | n | FIR | IRL (s) | APT (s) | 早触发 | nonbreak 误停 | 漏检 | IRL 分母 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, value in result["partial_metrics"].items():
            metrics, counts = value["metrics"], value["key_counts"]
            def fmt(x):
                return "null" if x is None else f"{x:.6f}"
            lines.append(
                f"| {name} | {value['rows']} | {fmt(metrics['FIR'])} | {fmt(metrics['IRL'])} | {fmt(metrics['APT'])} | "
                f"{counts['early_interruption']} | {counts['nonbreak_false_alarm']} | {counts['missed_interruption']} | {counts['irl_denominator']} |"
            )
        lines += [
            "",
            "部分样本按预登记顺序/分层产生，不是全量代表估计，不与 tuned-FSM 全量 FIR 0.038750、IRL 0.919393 s、APT 0.799898 s 排名。",
            "",
        ]
    lines += [
        "## 吞吐与续跑",
        "",
        f"- 已完成事件模型推理合计：{result['inference_ms_sum'] / 1000:.3f} s；平均每事件：{result['average_inference_ms_per_event'] / 1000:.3f} s。",
        f"- 按当前平均值粗略外推 1,600 条：{result['projected_full_minutes']:.2f} 分钟；该外推不含模型加载、音频解码和评分。",
        f"- 当前阻塞/说明：{result['completion_note']}",
        "",
        "一键启动或续跑完整 1,600 条（full 目录事件缓存会自动跳过；pilot 不混入 full 的 prompt 随机序列）：",
        "",
        "```bash",
        "CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 \\",
        "  data/external/easyturn/venv/Scripts/python.exe scripts/rebuild/sid_easyturn.py --mode full",
        "```",
        "",
        (
            "全量同口径比较见上表；漏检、延迟、误停和 APT 必须联合解读。"
            if result["status"] == "complete"
            else "Easy Turn 是否比 tuned-FSM 带来更低漏检或更快语义停让，必须等同一全量协议完成后再判断；当前不提前下结论。"
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--output", type=Path, default=Path("data/processed/rebuild/sid_easyturn.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/sid_easyturn.md"))
    args = parser.parse_args()
    preregistration = prepare_preregistration()
    config_hash = preregistration["config_sha256"]
    public, gt, cjk = load_public_and_gt()
    if args.mode == "pilot":
        selected = prepare_pilot(public, gt)
        rows = selected["rows"]
        pilot_plan = selected["plan"]
    else:
        rows = public
        pilot_plan = None
    output_root = EASY_ROOT / args.mode
    event_root = output_root / "events"
    event_root.mkdir(parents=True, exist_ok=True)

    runtime = EasyTurnRuntime(threads=4)
    predictions: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, public_row in enumerate(rows, start=1):
        audio = Path(public_row["audio_path"]).name
        event_path = event_root / f"{audio}.json"
        if event_path.exists():
            trace = json.loads(event_path.read_text(encoding="utf-8"))
            if trace["prediction"]["config_sha256"] != config_hash:
                raise RuntimeError(f"缓存配置不一致：{audio}")
            runtime.prompt_rng.setstate(tupleize(trace["final_prompt_rng_state"]))
            print(f"Easy Turn resume {index}/{len(rows)} {audio}", flush=True)
        else:
            prediction, trace = evaluate_event(public_row, runtime, config_hash)
            write_json(event_path, trace)
            print(
                f"Easy Turn {index}/{len(rows)} {audio} state={prediction['yield_state']} "
                f"calls={prediction['evaluation_count']} inference_s={prediction['inference_ms_sum']/1000:.2f}",
                flush=True,
            )
        predictions.append(trace["prediction"])

    prediction_path = output_root / "easyturn.predictions.jsonl"
    write_jsonl(prediction_path, predictions, force=True)
    score = score_rows(predictions, gt)
    event_path = output_root / "easyturn.events.jsonl"
    write_jsonl(event_path, score.pop("events"), force=True)
    partial_metrics = {"selected": metric_only(score)}
    if args.mode == "pilot":
        first20_ids = set(pilot_plan["selected_event_ids"][:0])
        continuous_ids = {event_id for event_id, group in pilot_plan["membership"].items() if group == "continuous_first20"}
        stratified_ids = set(pilot_plan["selected_event_ids"]) - continuous_ids
        for name, ids in (("continuous_first20", continuous_ids), ("stratified20", stratified_ids)):
            subset = [row for row in predictions if row["event_id"] in ids]
            partial_metrics[name] = metric_only(score_rows(subset, gt))
        del first20_ids
    cjk_rows = [row for row in predictions if row["audio"] in cjk]
    partial_metrics["cjk_intersection"] = metric_only(score_rows(cjk_rows, gt))

    inference_ms_sum = sum(row["inference_ms_sum"] for row in predictions)
    average_ms = inference_ms_sum / max(1, len(predictions))
    full_completed = args.mode == "full" and len(predictions) == 1600
    status = "complete" if full_completed else "partial"
    projected_minutes = average_ms * 1600 / 60000
    smoke = json.loads(SMOKE_PATH.read_text(encoding="utf-8")) if SMOKE_PATH.exists() else {}
    tuned_document = json.loads(Path("data/processed/rebuild/sid_vad_fsm.json").read_text(encoding="utf-8"))
    tuned_primary = tuned_document["baselines"]["tuned-fsm"]["primary"]
    comparison_analysis = None
    if full_completed:
        easy_metrics = score["metrics"]
        easy_counts = score["key_counts"]
        tuned_metrics = tuned_primary["metrics"]
        tuned_counts = tuned_primary["key_counts"]
        missed_delta = easy_counts["missed_interruption"] - tuned_counts["missed_interruption"]
        irl_delta = easy_metrics["IRL"] - tuned_metrics["IRL"]
        comparison_analysis = {
            "deltas": {
                "FIR": easy_metrics["FIR"] - tuned_metrics["FIR"],
                "IRL": irl_delta,
                "APT": easy_metrics["APT"] - tuned_metrics["APT"],
                "missed_interruption": missed_delta,
                "early_interruption": easy_counts["early_interruption"] - tuned_counts["early_interruption"],
                "nonbreak_false_alarm": easy_counts["nonbreak_false_alarm"] - tuned_counts["nonbreak_false_alarm"],
                "within_50ms_total": easy_counts["within_50ms_total"] - tuned_counts["within_50ms_total"],
                "irl_denominator": easy_counts["irl_denominator"] - tuned_counts["irl_denominator"],
            },
            "interpretation": (
                f"漏检变化为 {missed_delta:+d} 条（{'减少' if missed_delta < 0 else '增加' if missed_delta > 0 else '不变'}）；"
                f"IRL 变化为 {irl_delta:+.6f} s（{'更快' if irl_delta < 0 else '更慢' if irl_delta > 0 else '不变'}）。"
                "同时报告 FIR、APT、早触发、nonbreak 误停和 IRL 分母，不用单一有利指标代替整体判断。"
            ),
        }
    result = {
        "schema_version": "sid-easyturn-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "mode": args.mode,
        "completed_events": len(predictions),
        "selected_events": len(rows),
        "official_total_events": 1600,
        "direct_full_ranking_allowed": full_completed,
        "config_sha256": config_hash,
        "pilot_sha256": pilot_plan["pilot_sha256"] if pilot_plan else None,
        "official": PREREGISTERED_CONFIG["official"],
        "runtime": PREREGISTERED_CONFIG["runtime"],
        "state_mapping": PREREGISTERED_CONFIG["state_mapping"],
        "audio_protocol": PREREGISTERED_CONFIG["audio"],
        "generation_protocol": PREREGISTERED_CONFIG["generation"],
        "smoke_evidence": smoke,
        "prediction_jsonl": rel(prediction_path),
        "per_event_jsonl": rel(event_path),
        "prediction_sha256": sha256(prediction_path),
        "per_event_sha256": sha256(event_path),
        "partial_metrics": None if full_completed else partial_metrics,
        "primary_metrics": metric_only(score) if full_completed else None,
        "cjk_sensitivity": metric_only(score_rows(cjk_rows, gt)) if full_completed else None,
        "comparison_tuned_fsm": {
            "metrics": PREREGISTERED_CONFIG["run"]["comparison_tuned_fsm"],
            "primary": tuned_primary,
        },
        "comparison_analysis": comparison_analysis,
        "event_cache_dir": rel(event_root),
        "real_prediction_evidence": "每个缓存事件均含 evaluations 原始模型文本、状态、prompt、feature_frames 与 inference_ms。",
        "inference_ms_sum": inference_ms_sum,
        "average_inference_ms_per_event": average_ms,
        "projected_full_minutes": projected_minutes,
        "elapsed_wall_seconds_including_cached": time.perf_counter() - started,
        "completion_note": (
            "全量已完成。"
            if full_completed
            else "当前为预登记小批量/断点结果；吞吐外推仅供资源决策，不与 tuned-FSM 全量直接排名。"
        ),
        "resume_command": "CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 data/external/easyturn/venv/Scripts/python.exe scripts/rebuild/sid_easyturn.py --mode full",
        "boundary": "这只是用户音频上的首次停让，不是完整 FD-MVA 闭环。",
    }
    write_json(args.output, result, force=True)
    write_json(output_root / "sid_easyturn.json", result, force=True)
    report_text = render_report(result)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report_text, encoding="utf-8", newline="\n")
    (output_root / "sid_easyturn.md").write_text(report_text, encoding="utf-8", newline="\n")
    print(json.dumps({
        "status": status,
        "completed": len(predictions),
        "average_inference_s": average_ms / 1000,
        "projected_full_minutes": projected_minutes,
        "output": str(args.output),
        "report": str(args.report),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
