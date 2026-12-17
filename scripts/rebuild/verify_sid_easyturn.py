#!/usr/bin/env python3
"""独立验收 Easy Turn full 输出：真实事件证据、完整性与指标重算。"""
from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sid_protocol import read_jsonl, sha256, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "external" / "easyturn" / "full"
RESULT = ROOT / "data" / "processed" / "rebuild" / "sid_easyturn.json"
CJK = ROOT / "data" / "external" / "sidbench" / "vad_fsm" / "tuned-fsm.cjk1556.events.jsonl"


def main() -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    predictions = read_jsonl(OUT / "easyturn.predictions.jsonl") if (OUT / "easyturn.predictions.jsonl").exists() else []
    events = read_jsonl(OUT / "easyturn.events.jsonl") if (OUT / "easyturn.events.jsonl").exists() else []
    cache_files = sorted((OUT / "events").glob("*.json"))
    checks = {
        "result_status": result.get("status"),
        "predictions": len(predictions),
        "events": len(events),
        "event_caches": len(cache_files),
        "unique_prediction_audio": len({row["audio"] for row in predictions}),
    }
    if result.get("status") != "complete":
        checks["status"] = "incomplete"
        checks["accurate_completed_count"] = len(cache_files)
        write_json(OUT / "verification.json", checks, force=True)
        print(json.dumps(checks, ensure_ascii=False, indent=2))
        return

    assert len(predictions) == len(events) == len(cache_files) == 1600
    assert len({row["audio"] for row in predictions}) == 1600
    prediction_map = {row["audio"]: row for row in predictions}
    evaluation_states = Counter()
    total_evaluations = 0
    for cache_path in cache_files:
        trace = json.loads(cache_path.read_text(encoding="utf-8"))
        audio = trace["audio"]
        assert audio in prediction_map, audio
        prediction = prediction_map[audio]
        assert trace["prediction"] == prediction, audio
        evaluations = trace["evaluations"]
        assert evaluations, audio
        assert prediction["evaluation_count"] == len(evaluations), audio
        assert math.isclose(
            prediction["inference_ms_sum"],
            sum(item["inference_ms"] for item in evaluations),
            rel_tol=0,
            abs_tol=1e-6,
        ), audio
        assert prediction["visible_input_schema"] == ["event_id", "audio_path", "duration_s"]
        previous_t = -1.0
        previous_audio_t = -1.0
        previous_visible = 0
        for item in evaluations:
            assert item["raw_text"], audio
            assert item["state"] in {None, "complete", "incomplete", "backchannel", "wait"}, audio
            assert item["inference_ms"] >= 0 and item["feature_frames"] > 0, audio
            assert 0 <= item["prompt_index"] <= 4, audio
            assert item["t_end_s"] >= previous_t, audio
            assert item["audio_t_end_s"] >= previous_audio_t, audio
            assert item["visible_samples"] > previous_visible, audio
            previous_t = item["t_end_s"]
            previous_audio_t = item["audio_t_end_s"]
            previous_visible = item["visible_samples"]
            evaluation_states[item["state"] or "unparsed"] += 1
            total_evaluations += 1
        if prediction["total_nonbreak"]:
            assert prediction["break_time"] == -1 and prediction["yield_time_s"] is None, audio
            assert all(item["mapped_action"] == "continue" for item in evaluations), audio
            assert not prediction["early_stopped_after_first_yield"], audio
        else:
            assert prediction["yield_state"] in {"complete", "incomplete", "wait"}, audio
            assert evaluations[-1]["mapped_action"] == "yield", audio
            assert prediction["yield_time_s"] == evaluations[-1]["t_end_s"], audio
            assert prediction["stop_time_s"] == prediction["yield_time_s"], audio
            assert prediction["break_time"] == prediction["yield_time_s"], audio
            assert prediction["yield_chunk_index"] == evaluations[-1]["chunk_index"], audio
            if not prediction["early_stopped_after_first_yield"]:
                # 首次 YIELD 恰好发生在最终短尾评估时，无需提前截断音频。
                assert math.isclose(
                    evaluations[-1]["audio_t_end_s"],
                    trace["source_audio_duration_s"],
                    rel_tol=0,
                    abs_tol=2 / 16000,
                ), audio

    primary = result["primary_metrics"]
    assert primary["rows"] == 1600
    metrics = primary["metrics"]
    counts = primary["counts"]
    false_alarms = sum(row["reference_false_alarm"] for row in events)
    delays = [row["delay_time"] for row in events if row["delay_time"] > 0]
    assert false_alarms == counts["false_alarm_num_reference"]
    assert len(delays) == counts["delay_items"]
    assert math.isclose(metrics["FIR"], false_alarms / 1600, abs_tol=1e-12)
    assert math.isclose(metrics["APT"], sum(row["penalty_time"] for row in events) / 1600, abs_tol=1e-12)
    if delays:
        assert math.isclose(metrics["IRL"], sum(delays) / len(delays), abs_tol=1e-12)
    else:
        assert metrics["IRL"] is None
    branch_counts = Counter(row["reference_branch"] for row in events)
    assert dict(branch_counts) == counts["reference_branches"]

    cjk_names = {row["audio"] for row in read_jsonl(CJK)}
    cjk_predictions = [row for row in predictions if row["audio"] in cjk_names]
    assert len(cjk_predictions) == len(cjk_names) == 1556
    assert result["cjk_sensitivity"]["rows"] == 1556
    cjk_events = [row for row in events if row["audio"] in cjk_names]
    assert len(cjk_events) == 1556
    cjk_metrics = result["cjk_sensitivity"]["metrics"]
    cjk_false = sum(row["reference_false_alarm"] for row in cjk_events)
    cjk_delays = [row["delay_time"] for row in cjk_events if row["delay_time"] > 0]
    assert math.isclose(cjk_metrics["FIR"], cjk_false / 1556, abs_tol=1e-12)
    assert math.isclose(cjk_metrics["APT"], sum(row["penalty_time"] for row in cjk_events) / 1556, abs_tol=1e-12)
    if cjk_delays:
        assert math.isclose(cjk_metrics["IRL"], sum(cjk_delays) / len(cjk_delays), abs_tol=1e-12)
    else:
        assert cjk_metrics["IRL"] is None
    assert len(cjk_delays) == result["cjk_sensitivity"]["key_counts"]["irl_denominator"]
    deltas = result["comparison_analysis"]["deltas"]
    tuned = result["comparison_tuned_fsm"]["primary"]
    for key in ("FIR", "IRL", "APT"):
        assert math.isclose(deltas[key], metrics[key] - tuned["metrics"][key], abs_tol=1e-12)
    for key in ("missed_interruption", "early_interruption", "nonbreak_false_alarm", "within_50ms_total", "irl_denominator"):
        assert deltas[key] == primary["key_counts"][key] - tuned["key_counts"][key]

    checks.update({
        "status": "passed",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "total_model_evaluations": total_evaluations,
        "evaluation_states": dict(evaluation_states),
        "yield_predictions": sum(not row["total_nonbreak"] for row in predictions),
        "non_yield_predictions": sum(row["total_nonbreak"] for row in predictions),
        "metrics": metrics,
        "key_counts": primary["key_counts"],
        "cjk_metrics": result["cjk_sensitivity"]["metrics"],
        "comparison_deltas": deltas,
        "prediction_sha256": sha256(OUT / "easyturn.predictions.jsonl"),
        "per_event_sha256": sha256(OUT / "easyturn.events.jsonl"),
        "all_events_have_real_model_outputs": True,
        "metric_recalculation_passed": True,
        "cjk_recalculation_coverage_passed": True,
    })
    write_json(OUT / "verification.json", checks, force=True)
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
