#!/usr/bin/env python3
"""SID-Bench 因果 Silero-VAD + MMedFD FSM 对照。

控制器只接收 controller_input 的公开字段。标注转写仅在全部预测完成后用于
预登记的 CJK 敏感性筛选，绝不会进入 VAD/FSM。两组阈值在任何 SID 预测前固定。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mmedfd.gates.fsm import AcousticFSMController, FSMRules

from sid_protocol import (
    EXTERNAL,
    GITHUB_COMMIT,
    HF_REVISION,
    OFFICIAL_METRICS,
    controller_input,
    execute_official_notebook,
    load_annotations,
    official_gt_map,
    parse_printed_metrics,
    rel,
    score_reference_implementation,
    sha256,
    validate_predictions,
    validate_published_example,
    write_json,
    write_jsonl,
)

OUT = EXTERNAL / "vad_fsm"
CONFIG_PATH = OUT / "preregistered_config.json"
TEST_RESULTS_PATH = OUT / "test_results.json"
MODEL_PATH = EXTERNAL / "silero_vad_repo" / "src" / "silero_vad" / "data" / "silero_vad.jit"
SILERO_COMMIT = "446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4"
SILERO_JIT_SHA256 = "07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a"
SOXR_WHEEL_SHA256 = "a1e43e0fef9b87e58eddf4b760b0b3d5c23a58e29bf2a16b72f6b0b8880ec02c"
SAMPLE_RATE = 16000
CHUNK_MS = 32
CHUNK_SAMPLES = 512
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

PREREGISTERED_CONFIG: dict[str, Any] = {
    "schema_version": "sid-vad-fsm-preregistration-v1",
    "selection_policy": "两组均运行并全部报告；不得读取 SID 指标后改参、删组或选择主结果。",
    "primary": {"name": "official_zh_all", "rows": 1600},
    "sensitivity": {
        "name": "preregistered_contains_cjk",
        "rows": 1556,
        "rule": "unicode CJK regex on text_with_break, applied only after controller predictions",
        "controller_exposure": False,
    },
    "stream": {
        "input_chunk_ms": CHUNK_MS,
        "model_window_samples": CHUNK_SAMPLES,
        "model_window_ms_at_16k": 32.0,
        "sample_rate_hz": SAMPLE_RATE,
        "resampler": "soxr.ResampleStream",
        "resampler_version": "1.2.0",
        "resampler_quality": "HQ",
        "resampler_wheel_sha256": SOXR_WHEEL_SHA256,
        "time_semantics": "t_end_s 为已消费的源音频秒数；补零不计入 valid_samples 或动作时间。",
        "final_padding": "仅最后一个不足 512 的模型窗右侧补零。",
        "agent_speaking": True,
    },
    "vad": {
        "implementation": "official Silero TorchScript, stateful streaming, CPU",
        "repository": "https://github.com/snakers4/silero-vad",
        "commit": SILERO_COMMIT,
        "model_path": "data/external/sidbench/silero_vad_repo/src/silero_vad/data/silero_vad.jit",
        "model_sha256": SILERO_JIT_SHA256,
        "threshold": 0.5,
        "neg_threshold": 0.35,
        "threshold_source": "VADIterator 公开默认 threshold=0.5、neg_threshold=max(threshold-0.15,0.01)",
        "min_speech_duration_ms": None,
        "min_silence_duration_ms": None,
        "speech_pad_ms": None,
        "note": "不做离线 segment 删除或 padding；enter/exit 滞后由流式状态处理，onset/silence 时长交给 FSM。",
    },
    "baselines": [
        {
            "name": "acoustic",
            "silence_speak_ms": 700.0,
            "onset_yield_ms": 400.0,
            "source": "src/mmedfd/gates/fsm.py FSMRules 公开默认",
        },
        {
            "name": "tuned-fsm",
            "silence_speak_ms": 37.5,
            "onset_yield_ms": 800.0,
            "source": "MMedFD dev 已冻结配置：scripts/08_tune_fsm.py；src/mmedfd/gates/llm_gate.py FALLBACK_RULES",
            "sid_semantic_note": "agent_speaking=true 时 silence_speak_ms 不参与动作；仍按预登记运行 onset=800ms，不因 SID 结果撤组。",
        },
    ],
    "scoring": {
        "implementation": "官方 test.ipynb + 已验证最小 adapter",
        "irl_empty": "保留 null；原 notebook ZeroDivisionError 作为证据，不写成 0。",
        "comparison": ["always-yield", "never-yield", "official zh_our_res.jsonl"],
    },
}


def canonical_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def prepare_preregistration() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    expected_hash = canonical_hash(PREREGISTERED_CONFIG)
    if CONFIG_PATH.exists():
        stored = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if stored.get("config_sha256") != expected_hash or stored.get("config") != PREREGISTERED_CONFIG:
            raise RuntimeError("预登记配置与当前代码不一致；禁止在 SID 运行后改参，需先恢复固定配置。")
        return stored
    if not MODEL_PATH.exists() or sha256(MODEL_PATH) != SILERO_JIT_SHA256:
        raise RuntimeError("Silero 模型缺失或 SHA256 与预登记不符。")
    value = {
        "preregistered_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": expected_hash,
        "config": PREREGISTERED_CONFIG,
        "model_bytes": MODEL_PATH.stat().st_size,
        "model_sha256_verified": True,
        "sid_predictions_started": False,
    }
    write_json(CONFIG_PATH, value)
    return value


@dataclass(frozen=True)
class StreamChunk:
    samples: np.ndarray
    valid_samples: int
    t_end_s: float
    audio_t_end_s: float
    index: int

    @property
    def duration_s(self) -> float:
        return self.valid_samples / SAMPLE_RATE


class SidStream:
    """小块读取源 WAV；soxr 流式状态保证未消费的源音频不会影响已输出 chunk。"""

    def __init__(self, audio_path: str | Path, chunk_ms: int = CHUNK_MS):
        self.audio_path = Path(audio_path)
        self.chunk_ms = chunk_ms

    def __iter__(self) -> Iterator[StreamChunk]:
        import soxr

        with sf.SoundFile(self.audio_path, "r") as source:
            if source.channels != 1:
                raise ValueError(f"只接受单声道 SID 音频：{self.audio_path}")
            source_rate = int(source.samplerate)
            source_frames = int(source.frames)
            if source_frames <= 0:
                raise ValueError("空音频")
            source_block = max(1, round(source_rate * self.chunk_ms / 1000))
            resampler = None
            if source_rate != SAMPLE_RATE:
                resampler = soxr.ResampleStream(
                    source_rate, SAMPLE_RATE, 1, dtype="float32", quality="HQ"
                )
            buffer = np.empty(0, dtype=np.float32)
            emitted = 0
            index = 0
            while source.tell() < source_frames:
                wanted = min(source_block, source_frames - source.tell())
                block = source.read(frames=wanted, dtype="float32", always_2d=False)
                block = np.asarray(block, dtype=np.float32).reshape(-1)
                final = source.tell() == source_frames
                produced = (
                    resampler.resample_chunk(block, last=final)
                    if resampler is not None
                    else block
                )
                produced = np.asarray(produced, dtype=np.float32).reshape(-1)
                if produced.size:
                    buffer = np.concatenate((buffer, produced))
                source_t_end = source.tell() / source_rate
                while buffer.size >= CHUNK_SAMPLES:
                    samples = np.array(buffer[:CHUNK_SAMPLES], dtype=np.float32, copy=True)
                    buffer = buffer[CHUNK_SAMPLES:]
                    emitted += CHUNK_SAMPLES
                    yield StreamChunk(
                        samples=samples,
                        valid_samples=CHUNK_SAMPLES,
                        t_end_s=source_t_end,
                        audio_t_end_s=emitted / SAMPLE_RATE,
                        index=index,
                    )
                    index += 1
                if final:
                    if buffer.size:
                        valid = int(buffer.size)
                        samples = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
                        samples[:valid] = buffer
                        emitted += valid
                        yield StreamChunk(
                            samples=samples,
                            valid_samples=valid,
                            t_end_s=source_t_end,
                            audio_t_end_s=emitted / SAMPLE_RATE,
                            index=index,
                        )
                        index += 1
                        buffer = np.empty(0, dtype=np.float32)
                    expected = round(source_frames * SAMPLE_RATE / source_rate)
                    if abs(emitted - expected) > 1:
                        raise RuntimeError(
                            f"重采样长度异常：{self.audio_path.name} emitted={emitted} expected={expected}"
                        )
                    if not math.isclose(source_t_end, source_frames / source_rate, abs_tol=1e-12):
                        raise RuntimeError("源音频时间单位或终点错误")


class SileroTorchVAD:
    def __init__(self, model_path: Path = MODEL_PATH):
        import torch

        torch.set_num_threads(1)
        self.torch = torch
        self.model = torch.jit.load(str(model_path), map_location=torch.device("cpu"))
        self.model.eval()
        self.model_path = model_path

    def reset(self) -> None:
        self.model.reset_states()

    def probability(self, samples: np.ndarray) -> float:
        if samples.shape != (CHUNK_SAMPLES,) or samples.dtype != np.float32:
            raise ValueError("Silero 输入必须为 float32[512]")
        with self.torch.no_grad():
            tensor = self.torch.from_numpy(samples).cpu()
            output = self.model(tensor, SAMPLE_RATE)
            value = float(output.detach().cpu().item())
        if not math.isfinite(value):
            raise RuntimeError("Silero 输出非有限数")
        return value


class CausalVadFSM:
    """公开默认 VAD enter/exit + 现有 AcousticFSMController；首次 YIELD 后锁定。"""

    def __init__(self, baseline: dict[str, Any]):
        self.name = baseline["name"]
        self.rules = FSMRules(
            silence_speak_ms=float(baseline["silence_speak_ms"]),
            onset_yield_ms=float(baseline["onset_yield_ms"]),
        )
        self.fsm = AcousticFSMController(self.rules)
        self.speech_active = False
        self.user_onset_s = 0.0
        self.silence_s = 0.0
        self.first_yield_s: float | None = None
        self.first_yield_chunk: int | None = None
        self.updates = 0

    def update(self, probability: float, chunk: StreamChunk) -> None:
        if self.first_yield_s is not None:
            return
        duration = chunk.duration_s
        if self.speech_active:
            if probability < 0.35:
                self.speech_active = False
                self.user_onset_s = 0.0
                self.silence_s = duration
            else:
                self.user_onset_s += duration
                self.silence_s = 0.0
        else:
            if probability >= 0.5:
                self.speech_active = True
                self.user_onset_s = duration
                self.silence_s = 0.0
            else:
                self.user_onset_s = 0.0
                self.silence_s += duration
        obs = SimpleNamespace(
            agent_speaking=True,
            user_onset_s=self.user_onset_s,
            silence_s=self.silence_s,
        )
        action = self.fsm.act(obs)
        self.updates += 1
        if action == "YIELD":
            self.first_yield_s = chunk.t_end_s
            self.first_yield_chunk = chunk.index


def prediction_from_controller(
    public: dict[str, Any], controller: CausalVadFSM, chunks: int, config_hash: str
) -> dict[str, Any]:
    yield_time = controller.first_yield_s
    return {
        "event_id": public["event_id"],
        "audio": Path(public["audio_path"]).name,
        "controller": controller.name,
        "yield_time_s": yield_time,
        "stop_time_s": yield_time,
        "total_nonbreak": yield_time is None,
        "break_time": -1 if yield_time is None else yield_time,
        "time_unit": "s",
        "yield_chunk_index": controller.first_yield_chunk,
        "vad_chunks": chunks,
        "onset_yield_ms": controller.rules.onset_yield_ms,
        "silence_speak_ms": controller.rules.silence_speak_ms,
        "agent_speaking": True,
        "first_yield_locked": True,
        "config_sha256": config_hash,
        "visible_input_schema": list(public),
    }


def run_public_event(
    public: dict[str, Any], vad: SileroTorchVAD, config_hash: str
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """唯一控制器入口；签名上就没有标注行或 text_with_break。"""
    controllers = [CausalVadFSM(item) for item in PREREGISTERED_CONFIG["baselines"]]
    vad.reset()
    trace: dict[str, Any] = {
        "event_id": public["event_id"],
        "audio": Path(public["audio_path"]).name,
        "t_end_s": [],
        "audio_t_end_s": [],
        "valid_samples": [],
        "vad_probability": [],
    }
    with sf.SoundFile(public["audio_path"], "r") as info:
        trace["source_sample_rate"] = int(info.samplerate)
        trace["source_frames"] = int(info.frames)
    for chunk in SidStream(public["audio_path"]):
        probability = vad.probability(chunk.samples)
        trace["t_end_s"].append(chunk.t_end_s)
        trace["audio_t_end_s"].append(chunk.audio_t_end_s)
        trace["valid_samples"].append(chunk.valid_samples)
        trace["vad_probability"].append(probability)
        for controller in controllers:
            controller.update(probability, chunk)
    trace["resampled_frames"] = sum(trace["valid_samples"])
    trace["chunks"] = len(trace["valid_samples"])
    predictions = {
        controller.name: prediction_from_controller(
            public, controller, trace["chunks"], config_hash
        )
        for controller in controllers
    }
    trace["controllers"] = {
        name: {
            "yield_time_s": prediction["yield_time_s"],
            "yield_chunk_index": prediction["yield_chunk_index"],
        }
        for name, prediction in predictions.items()
    }
    return predictions, trace


def compact_counts(counts: dict[str, Any]) -> dict[str, Any]:
    branches = counts["reference_branches"]
    return {
        "early_interruption": counts["early_interruptions_counted_false_alarm"],
        "nonbreak_false_alarm": branches.get("false_alarm_on_nonbreak", 0),
        "nonbreak_predicted_break_including_exempt": counts["predicted_break_on_gt_nonbreak"],
        "missed_interruption": branches.get("missed_interruption", 0),
        "within_50ms_total": branches.get("within_50ms", 0),
        "within_50ms_interruption": counts["within_50ms_on_gt_interruption"],
        "within_50ms_nonbreak_exempt": counts["within_50ms_on_gt_nonbreak_with_predicted_break"],
        "irl_denominator": counts["delay_items"],
        "reference_false_alarm_total": counts["false_alarm_num_reference"],
    }


def score_one_subset(
    predictions: list[dict[str, Any]], gt_map: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scored, metrics, counts = score_reference_implementation(predictions, gt_map)
    return scored, {"metrics": metrics, "counts": counts, "key_counts": compact_counts(counts)}


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(result: dict[str, Any]) -> str:
    lines = [
        "# SID-Bench 因果 Silero-VAD＋FSM 对照",
        "",
        "## 结论与边界",
        "",
        "- 两个预登记基线均完整运行官方 zh 1,600 条；主口径不按结果选择。",
        "- **这只是用户音频上的首次停让，不是完整 FD-MVA 闭环**：没有 agent TTS、真实播放取消、响应、dead-air 或恢复指标。",
        "- 控制器没有读取 `text_with_break`；CJK 只在预测结束后用于预登记敏感性筛选。",
        "- tuned 的 37.5 ms silence 阈值在 `agent_speaking=true` 时不参与动作；800 ms onset 仍有效，两组均保留。",
        "",
        "## 固定实现",
        "",
        f"- Silero TorchScript commit `{SILERO_COMMIT}`；模型 SHA256 `{SILERO_JIT_SHA256}`；CPU、每事件 reset。",
        f"- 源音频按 32 ms 小块读取；48 kHz 通过 soxr 1.2.0 `ResampleStream(HQ)` 流式转到 16 kHz；模型窗 512 samples（32 ms）。",
        "- VAD enter=0.5、exit=0.35，均为公开默认；不使用离线最小时长、segment padding 或未来平滑。",
        f"- 配置 SHA256 `{result['config_sha256']}`；脚本 SHA256 `{result['implementation_sha256']}`。",
        f"- 因果测试：{result['tests']['tests_run']} 项，status={result['tests']['status']}。",
        "- `t_end_s` 是已消费源音频时间；末窗右侧补零不计入时长；首次 YIELD 后控制器状态锁定。",
        "",
        "## 官方 zh 全量结果",
        "",
        "| 控制器 | FIR ↓ | IRL (s) ↓ | APT (s) ↓ | 早触发 | nonbreak 误停 | 漏检 | ±50ms 总数 | IRL 分母 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, value in result["baselines"].items():
        primary = value["primary"]
        metrics = primary["metrics"]
        counts = primary["key_counts"]
        lines.append(
            f"| {name} | {fmt(metrics['FIR'])} | {fmt(metrics['IRL'])} | {fmt(metrics['APT'])} | "
            f"{counts['early_interruption']} | {counts['nonbreak_false_alarm']} | "
            f"{counts['missed_interruption']} | {counts['within_50ms_total']} | {counts['irl_denominator']} |"
        )
    lines += [
        "",
        "nonbreak 误停仅计官方 `false_alarm_on_nonbreak` 分支；近 `duration±50ms` 的 nonbreak 预测另列于 JSON 的 `within_50ms_nonbreak_exempt`。IRL 空集合保留 null，原 notebook 除零证据保留。",
        "",
        "## 预登记 CJK 敏感性（1,556 条）",
        "",
        "| 控制器 | n | FIR ↓ | IRL (s) ↓ | APT (s) ↓ | 早触发 | nonbreak 误停 | 漏检 | IRL 分母 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, value in result["baselines"].items():
        sensitivity = value["sensitivity_cjk"]
        metrics = sensitivity["metrics"]
        counts = sensitivity["key_counts"]
        lines.append(
            f"| {name} | {sensitivity['rows']} | {fmt(metrics['FIR'])} | {fmt(metrics['IRL'])} | {fmt(metrics['APT'])} | "
            f"{counts['early_interruption']} | {counts['nonbreak_false_alarm']} | "
            f"{counts['missed_interruption']} | {counts['irl_denominator']} |"
        )
    lines += [
        "",
        "该敏感性只按转写是否含汉字筛选，未重新做音频语言识别，也不替代官方全量主口径。",
        "",
        "## 与平凡控制器及官方示例预测对照",
        "",
        "| 结果 | FIR ↓ | IRL (s) ↓ | APT (s) ↓ |",
        "|---|---:|---:|---:|",
    ]
    for name, value in result["baselines"].items():
        metrics = value["primary"]["metrics"]
        lines.append(f"| {name} | {fmt(metrics['FIR'])} | {fmt(metrics['IRL'])} | {fmt(metrics['APT'])} |")
    for name in ("always-yield", "never-yield"):
        metrics = result["comparison"]["trivial"][name]["official_reference_metrics"]
        lines.append(f"| {name} | {fmt(metrics['FIR'])} | {fmt(metrics['IRL'])} | {fmt(metrics['APT'])} |")
    official = result["comparison"]["official_example"]["direct_execution_metrics"]
    lines.append(
        f"| 官方示例预测（非本地模型推理） | {fmt(official['FIR'])} | {fmt(official['IRL'])} | {fmt(official['APT'])} |"
    )
    lines += [
        "",
        "官方示例的本地直接执行原始数值为 0.1375 / 0.33837436932391524 / 0.6561522135416666；它只是官方提供的预测文件评分对照。",
        "",
        "## 逐事件与复现证据",
        "",
    ]
    for name, value in result["baselines"].items():
        lines.append(f"- `{name}`：`{value['per_event_jsonl']}`；预测 `{value['prediction_jsonl']}`。")
    lines += [
        f"- 共享 VAD 因果轨迹：`{result['trace_jsonl']}`。",
        "- 同一事件的 VAD 概率只计算一次，两个 FSM 独立维护 enter/exit、onset 和首次动作锁。",
        "- ONNX Runtime 因本机 DLL 加载失败未使用；没有改用能量 VAD，实际结果为官方 Silero TorchScript。",
        "",
        "复跑（Git Bash）：",
        "",
        "```bash",
        "CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 \\",
        "  .venv/Scripts/python.exe scripts/rebuild/sid_vad_fsm.py --force",
        "```",
        "",
        "下一步应接 EasyTurn 或真实流式 ASR＋语义控制，仍需保持同一因果回放与冻结配置纪律。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=EXTERNAL / "hf")
    parser.add_argument("--official-repo", type=Path, default=EXTERNAL / "official_repo")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "rebuild" / "sid_vad_fsm.json")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "sid_vad_fsm.md")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.dataset = args.dataset.resolve()
    args.official_repo = args.official_repo.resolve()
    args.output = args.output.resolve()
    args.report = args.report.resolve()

    preregistration = prepare_preregistration()
    config_hash = preregistration["config_sha256"]
    if args.prepare_only:
        print(json.dumps({"preregistration": rel(CONFIG_PATH), "config_sha256": config_hash}, ensure_ascii=False))
        return

    implementation_sha = sha256(Path(__file__))
    tests = json.loads(TEST_RESULTS_PATH.read_text(encoding="utf-8")) if TEST_RESULTS_PATH.exists() else None
    if not tests or tests.get("status") != "passed":
        raise RuntimeError("先运行 scripts/rebuild/test_sid_vad_fsm.py 并确保因果测试通过。")
    if tests.get("implementation_sha256") != implementation_sha:
        raise RuntimeError("实现已在测试后改变，必须重新运行因果测试。")
    if tests.get("config_sha256") != config_hash:
        raise RuntimeError("配置已在测试后改变，禁止继续。")

    annotations = load_annotations(args.dataset, args.official_repo)
    zh_rows = annotations["zh"]
    gt_map = official_gt_map(annotations)
    public_inputs = [controller_input(row, args.dataset) for row in zh_rows]
    official_validation = validate_published_example(args, annotations)
    write_json(OUT / "scoring_evidence" / "official_validation.json", official_validation, force=args.force)

    import torch

    vad = SileroTorchVAD()
    predictions: dict[str, list[dict[str, Any]]] = {
        item["name"]: [] for item in PREREGISTERED_CONFIG["baselines"]
    }
    traces = []
    started = time.perf_counter()
    for index, public in enumerate(public_inputs, start=1):
        event_predictions, trace = run_public_event(public, vad, config_hash)
        for name, prediction in event_predictions.items():
            predictions[name].append(prediction)
        traces.append(trace)
        if index % 100 == 0 or index == len(public_inputs):
            elapsed = time.perf_counter() - started
            print(f"SID causal VAD/FSM {index}/{len(public_inputs)} elapsed={elapsed:.1f}s", flush=True)
    elapsed = time.perf_counter() - started
    trace_path = OUT / "vad_fsm.trace.jsonl"
    write_jsonl(trace_path, traces, force=args.force)

    # 仅此处以后读取转写做预登记敏感性筛选；控制器已经完成且只收到 public_inputs。
    cjk_names = {
        row["audio"] for row in zh_rows if CJK_RE.search(row.get("text_with_break") or "")
    }
    if len(cjk_names) != 1556:
        raise RuntimeError(f"预登记 CJK 条数应为 1556，实际 {len(cjk_names)}")

    baselines: dict[str, Any] = {}
    for name, rows in predictions.items():
        validate_predictions(rows, zh_rows)
        prediction_path = OUT / f"{name}.predictions.jsonl"
        event_path = OUT / f"{name}.events.jsonl"
        sensitivity_event_path = OUT / f"{name}.cjk1556.events.jsonl"
        write_jsonl(prediction_path, rows, force=args.force)
        scored, primary = score_one_subset(rows, gt_map)
        write_jsonl(event_path, scored, force=args.force)
        cjk_rows = [row for row in rows if row["audio"] in cjk_names]
        cjk_scored, sensitivity = score_one_subset(cjk_rows, gt_map)
        sensitivity["rows"] = len(cjk_rows)
        write_jsonl(sensitivity_event_path, cjk_scored, force=args.force)

        direct = execute_official_notebook(
            args.dataset / "test.ipynb",
            args.official_repo,
            args.dataset,
            prediction_path,
            OUT / "scoring_evidence",
        )
        metrics = primary["metrics"]
        if direct["error"] is None:
            direct_metrics = parse_printed_metrics(direct["stdout"])
            for metric_name in OFFICIAL_METRICS:
                if not math.isclose(metrics[metric_name], direct_metrics[metric_name], rel_tol=0, abs_tol=1e-12):
                    raise RuntimeError(f"{name} adapter 与官方 notebook 的 {metric_name} 不一致")
        elif not (
            direct["error"]["type"] == "ZeroDivisionError"
            and direct["error"]["code_cell_index"] == 3
            and metrics["IRL"] is None
        ):
            raise RuntimeError(f"{name} 官方 notebook 非预期错误：{direct['error']}")
        evidence_path = OUT / "scoring_evidence" / f"{name}.notebook_execution.json"
        write_json(evidence_path, direct, force=args.force)
        baselines[name] = {
            "primary": primary,
            "sensitivity_cjk": sensitivity,
            "prediction_jsonl": rel(prediction_path),
            "prediction_sha256": sha256(prediction_path),
            "per_event_jsonl": rel(event_path),
            "per_event_sha256": sha256(event_path),
            "sensitivity_per_event_jsonl": rel(sensitivity_event_path),
            "direct_notebook_execution": direct,
            "evidence_json": rel(evidence_path),
        }

    trivial_path = ROOT / "data" / "processed" / "rebuild" / "sid_trivial_baselines.json"
    trivial = json.loads(trivial_path.read_text(encoding="utf-8"))["baselines"]
    result = {
        "schema_version": "sid-vad-fsm-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_inference_seconds": elapsed,
        "config_sha256": config_hash,
        "preregistered_config_json": rel(CONFIG_PATH),
        "implementation_sha256": implementation_sha,
        "test_script_sha256": sha256(ROOT / "scripts" / "rebuild" / "test_sid_vad_fsm.py"),
        "tests": tests,
        "dataset": {
            "rows": len(zh_rows),
            "hf_revision": HF_REVISION,
            "github_commit": GITHUB_COMMIT,
            "annotation_sha256": sha256(args.dataset / "test_wavs" / "zh_test_lines.jsonl"),
            "sensitivity_rows": len(cjk_names),
            "text_with_break_controller_exposure": False,
        },
        "runtime": {
            "device": "cpu",
            "torch_version": torch.__version__,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "torch_threads": torch.get_num_threads(),
            "silero_commit": SILERO_COMMIT,
            "silero_jit_sha256": SILERO_JIT_SHA256,
            "soxr_version": "1.2.0",
            "onnx_note": "本机 onnxruntime DLL ImportError；改用官方 TorchScript，不是能量兜底。",
        },
        "trace_jsonl": rel(trace_path),
        "trace_sha256": sha256(trace_path),
        "baselines": baselines,
        "comparison": {
            "trivial": trivial,
            "official_example": official_validation,
        },
        "boundary": "这只是用户音频上的首次停让，不是完整 FD-MVA 闭环。",
    }
    mirror = OUT / "sid_vad_fsm.json"
    write_json(mirror, result, force=args.force)
    write_json(args.output, result, force=args.force)
    report_text = render_report(result)
    for report_path in (args.report, OUT / "sid_vad_fsm.md"):
        if report_path.exists() and not args.force:
            raise FileExistsError(f"拒绝覆盖已有报告：{report_path}")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_text, encoding="utf-8", newline="\n")
    print(json.dumps({
        "output": rel(args.output),
        "report": rel(args.report),
        "metrics": {
            name: value["primary"]["metrics"] for name, value in baselines.items()
        },
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
