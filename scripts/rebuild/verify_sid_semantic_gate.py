#!/usr/bin/env python3
"""独立验收真实 ASR＋语义控制的缓存、因果性与官方指标。"""
from __future__ import annotations

import json
import math
from pathlib import Path

from sid_protocol import read_jsonl, sha256, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "external" / "sidbench" / "semantic_gate"
RESULT = ROOT / "data" / "processed" / "rebuild" / "sid_semantic_gate.json"
CJK = ROOT / "data" / "external" / "sidbench" / "vad_fsm" / "tuned-fsm.cjk1556.events.jsonl"


def verify_metrics(scored_events, expected):
    metrics = expected["metrics"]
    counts = expected["counts"]
    n = len(scored_events)
    false = sum(row["reference_false_alarm"] for row in scored_events)
    delays = [row["delay_time"] for row in scored_events if row["delay_time"] > 0]
    assert n == expected["rows"] == counts["predictions"]
    assert false == counts["false_alarm_num_reference"]
    assert len(delays) == counts["delay_items"]
    assert math.isclose(metrics["FIR"], false / n, abs_tol=1e-12)
    assert math.isclose(metrics["APT"], sum(row["penalty_time"] for row in scored_events) / n, abs_tol=1e-12)
    if delays:
        assert math.isclose(metrics["IRL"], sum(delays) / len(delays), abs_tol=1e-12)
    else:
        assert metrics["IRL"] is None


def main() -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    cjk_names = {row["audio"] for row in read_jsonl(CJK)}
    report = {"status": "passed", "modes": {}}
    for mode, mode_result in result["modes"].items():
        root = OUT / mode
        trace_files = sorted((root / "events").glob("*.json"))
        traces = [json.loads(path.read_text(encoding="utf-8")) for path in trace_files]
        mode_report = {"events": len(traces), "arms": {}}
        for arm, arm_result in mode_result["arms"].items():
            predictions = read_jsonl(root / f"{arm}.predictions.jsonl")
            events = read_jsonl(root / f"{arm}.events.jsonl")
            assert len(predictions) == len(events) == arm_result["completed_events"]
            assert len({row["audio"] for row in predictions}) == len(predictions)
            assert sha256(root / f"{arm}.predictions.jsonl") == arm_result["prediction_sha256"]
            assert sha256(root / f"{arm}.events.jsonl") == arm_result["per_event_sha256"]
            prediction_map = {row["audio"]: row for row in predictions}
            for trace in traces:
                audio = trace["audio"]
                prediction = prediction_map[audio]
                assert trace["predictions"][arm] == prediction
                stream = trace["asr_stream"]
                assert stream
                for index, item in enumerate(stream):
                    assert item["inference_ms"] >= 0 and item["visible_samples"] > 0
                    assert item["confidence"] is None or math.isfinite(item["confidence"])
                    if index:
                        assert item["visible_samples"] > stream[index - 1]["visible_samples"]
                        assert item["audio_t_end_s"] >= stream[index - 1]["audio_t_end_s"]
                        assert item["t_end_s"] >= stream[index - 1]["t_end_s"]
                by_chunk = {item["chunk_index"]: item for item in stream}
                decisions = trace["controller_decisions"][arm]
                assert prediction["decision_count"] == len(decisions)
                for decision in decisions:
                    source = by_chunk[decision["chunk_index"]]
                    assert decision["partial_text"] == source["partial_text"]
                    assert decision["confidence"] == source["confidence"]
                    if arm == "qwen":
                        assert decision["raw_qwen_output"]
                        assert decision["state"] in {None, "complete", "incomplete", "backchannel", "wait"}
                if prediction["total_nonbreak"]:
                    assert prediction["break_time"] == -1 and prediction["yield_time_s"] is None
                    assert all(item["action"] == "continue" for item in decisions)
                else:
                    assert decisions[-1]["action"] == "yield"
                    assert prediction["yield_time_s"] == decisions[-1]["t_end_s"]
                    assert prediction["stop_time_s"] == prediction["yield_time_s"]
                    assert prediction["break_time"] == prediction["yield_time_s"]
                    assert prediction["yield_chunk_index"] == decisions[-1]["chunk_index"]
                    if arm == "qwen":
                        assert decisions[-1]["state"] in {"complete", "incomplete", "wait"}
            expected = arm_result["primary"] or arm_result["partial"]
            verify_metrics(events, expected)
            cjk_expected = arm_result["cjk_sensitivity"] or arm_result["cjk_intersection"]
            cjk_events = [row for row in events if row["audio"] in cjk_names]
            verify_metrics(cjk_events, cjk_expected)
            mode_report["arms"][arm] = {
                "status": arm_result["status"],
                "completed": len(predictions),
                "metrics": expected["metrics"],
                "key_counts": expected["key_counts"],
                "cjk_rows": len(cjk_events),
            }
        mode_report["asr_evaluations"] = sum(len(trace["asr_stream"]) for trace in traces)
        assert mode_report["asr_evaluations"] == mode_result["asr_prefix_evaluations"]
        qwen_ms = sum(trace["predictions"].get("qwen", {}).get("qwen_inference_ms_sum", 0) for trace in traces)
        assert math.isclose(qwen_ms, mode_result["qwen_inference_ms_sum"], abs_tol=1e-6)
        if mode == "qwen-full":
            cache_hits = sum(trace["asr_cache"]["cache_hits"] for trace in traces)
            new_calls = sum(trace["asr_cache"]["new_asr_calls"] for trace in traces)
            assert cache_hits == mode_result["asr_cache_hits"]
            assert new_calls == mode_result["new_asr_calls"]
            runtime = mode_result["execution_runtime"]
            assert runtime["requested_device"] == "cuda"
            assert runtime["model_device"] == "cuda:0"
            assert runtime["cuda_visible_devices"] == "2"
            mode_report["asr_cache_hits"] = cache_hits
            mode_report["new_asr_calls"] = new_calls
            mode_report["execution_runtime"] = runtime
        report["modes"][mode] = mode_report
    write_json(OUT / "verification.json", report, force=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
