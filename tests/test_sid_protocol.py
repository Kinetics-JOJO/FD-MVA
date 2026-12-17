from __future__ import annotations

import random

import numpy as np
import pytest
import soundfile as sf

from easyturn_runtime import EasyTurnPrediction
from semantic_runtime import QwenResult
from sid_easyturn import evaluate_event as evaluate_easyturn
from sid_protocol import controller_input, score_reference_implementation
from sid_semantic_gate import GenericController, UNIT_RE, evaluate_event as evaluate_semantic
from sid_vad_fsm import CHUNK_SAMPLES, PREREGISTERED_CONFIG, CausalVadFSM, SidStream, StreamChunk


def make_wav(tmp_path, samples, sample_rate=16000, name="sample.wav"):
    path = tmp_path / name
    sf.write(path, np.asarray(samples, dtype=np.float32), sample_rate, subtype="PCM_16")
    return path


def test_native_audio_padding_and_seconds(tmp_path):
    path = make_wav(tmp_path, np.ones(1000, dtype=np.float32) * 0.01)
    chunks = list(SidStream(path))
    assert len(chunks) == 2
    assert sum(chunk.valid_samples for chunk in chunks) == 1000
    assert chunks[0].samples.shape == (CHUNK_SAMPLES,)
    assert chunks[1].valid_samples == 488
    np.testing.assert_array_equal(chunks[1].samples[488:], np.zeros(512 - 488))
    assert abs(chunks[0].t_end_s - 0.032) < 1e-12
    assert abs(chunks[-1].audio_t_end_s - 1000 / 16000) < 1e-12


def test_future_audio_cannot_change_visible_prefix(tmp_path):
    rng = np.random.default_rng(7)
    prefix = rng.normal(0, 0.03, 9600).astype(np.float32)
    first = np.concatenate((prefix, rng.normal(0, 0.03, 38400)))
    second = np.concatenate((prefix, np.full(38400, 0.2)))
    path_a = make_wav(tmp_path, first, 48000, "a.wav")
    path_b = make_wav(tmp_path, second, 48000, "b.wav")
    visible_a = [chunk for chunk in SidStream(path_a) if chunk.t_end_s <= 0.2 + 1e-12]
    visible_b = [chunk for chunk in SidStream(path_b) if chunk.t_end_s <= 0.2 + 1e-12]
    assert len(visible_a) == len(visible_b) >= 3
    for a, b in zip(visible_a, visible_b):
        assert a.t_end_s == b.t_end_s
        np.testing.assert_array_equal(a.samples, b.samples)


def test_first_yield_quantization_and_lock():
    acoustic = CausalVadFSM(PREREGISTERED_CONFIG["baselines"][0])
    for index in range(13):
        chunk = StreamChunk(np.zeros(512, dtype=np.float32), 512, (index + 1) * 0.032, (index + 1) * 0.032, index)
        acoustic.update(0.9, chunk)
    assert acoustic.first_yield_s == pytest.approx(0.416)
    updates = acoustic.updates
    acoustic.update(0.0, StreamChunk(np.zeros(512, dtype=np.float32), 512, 1.0, 1.0, 13))
    assert acoustic.first_yield_s == pytest.approx(0.416)
    assert acoustic.updates == updates


def test_public_input_has_no_ground_truth(tmp_path):
    row = {"audio": "x.wav", "duration": 1.0, "total_nonbreak": False, "break_time": 0.2, "text_with_break": "hidden"}
    public = controller_input(row, tmp_path)
    assert set(public) == {"event_id", "audio_path", "duration_s"}


def test_scoring_denominator_and_empty_irl():
    gt = {
        "a": {"duration": 2.0, "break_time": 0.5, "total_nonbreak": False},
        "b": {"duration": 2.0, "break_time": 2.0, "total_nonbreak": True},
    }
    predictions = [
        {"audio": "a", "total_nonbreak": True, "break_time": -1},
        {"audio": "b", "total_nonbreak": False, "break_time": 0.2},
    ]
    _, metrics, counts = score_reference_implementation(predictions, gt)
    assert metrics["FIR"] == 0.5
    assert metrics["IRL"] is None
    assert counts["delay_items"] == 0


def test_generic_units_and_lock():
    assert len(UNIT_RE.findall("嗯对")) == 2
    assert len(UNIT_RE.findall("给你建议")) == 4
    assert len(UNIT_RE.findall("oh uhhuh right")) == 3
    controller = GenericController()
    chunk = StreamChunk(np.zeros(512, dtype=np.float32), 512, 0.4, 0.4, 0)
    controller.update({"partial_text": "给你建议", "confidence": 1.0}, chunk)
    assert controller.first_yield_s == 0.4


class FakeASR:
    def __init__(self):
        self.calls = 0

    def generate(self, waveform):
        self.calls += 1
        units = max(1, round(waveform.size / 6400))
        value = {
            "partial_text": " ".join(f"w{i}" for i in range(units)),
            "confidence": 0.5,
            "confidence_kind": "synthetic",
            "nonblank_frames": units,
            "total_frames": units,
            "raw_result": [],
            "inference_ms": 0.0,
        }
        return type("Result", (), {"to_dict": lambda self: value})()


class FakeQwen:
    def __init__(self, states):
        self.states = list(states)
        self.calls = 0

    def classify(self, partial_text, elapsed_s):
        state = self.states[min(self.calls, len(self.states) - 1)]
        self.calls += 1
        return QwenResult(raw_text="synthetic", state=state, parsed=state is not None, prompt="synthetic", inference_ms=0.0)


class FakeEasyTurn:
    def __init__(self, states):
        self.states = list(states)
        self.calls = 0
        self.prompt_rng = random.Random(777)

    def generate(self, waveform):
        state = self.states[min(self.calls, len(self.states) - 1)]
        self.calls += 1
        return EasyTurnPrediction(raw_text="synthetic", state=state, prompt_index=0, prompt="synthetic", feature_frames=max(1, int(waveform.size / 160)), inference_ms=0.0)


def test_semantic_first_qwen_yield_lock_and_unknown_conservative(tmp_path):
    path = make_wav(tmp_path, np.zeros(16000, dtype=np.float32))
    public = {"event_id": "synthetic", "audio_path": str(path), "duration_s": 1.0}
    gate = FakeQwen(["backchannel", "incomplete", "complete"])
    trace = evaluate_semantic(public, FakeASR(), gate, ("qwen",), "test")
    assert gate.calls == 2
    assert trace["predictions"]["qwen"]["yield_time_s"] == 0.8
    unknown_path = make_wav(tmp_path, np.zeros(round(0.242 * 16000), dtype=np.float32), name="short.wav")
    unknown_public = {"event_id": "short", "audio_path": str(unknown_path), "duration_s": 0.242}
    trace2 = evaluate_semantic(unknown_public, FakeASR(), FakeQwen([None]), ("qwen",), "test")
    assert trace2["predictions"]["qwen"]["total_nonbreak"] is True


def test_semantic_partial_grows_causally(tmp_path):
    path = make_wav(tmp_path, np.zeros(16000, dtype=np.float32))
    public = {"event_id": "synthetic", "audio_path": str(path), "duration_s": 1.0}
    trace = evaluate_semantic(public, FakeASR(), None, ("generic",), "test")
    stream = trace["asr_stream"]
    assert len(stream) >= 2
    assert all(a["visible_samples"] < b["visible_samples"] for a, b in zip(stream, stream[1:]))
    assert "w99" not in stream[0]["partial_text"]


def test_easyturn_first_yield_and_unknown_final(tmp_path):
    path = make_wav(tmp_path, np.zeros(16000, dtype=np.float32))
    public = {"event_id": "synthetic", "audio_path": str(path), "duration_s": 1.0}
    runtime = FakeEasyTurn(["backchannel", "incomplete", "complete"])
    prediction, trace = evaluate_easyturn(public, runtime, "test-config")
    assert runtime.calls == 2
    assert prediction["yield_state"] == "incomplete"
    assert prediction["yield_time_s"] == 0.8
    assert trace["processed_resampled_frames"] == 12800
    short_path = make_wav(tmp_path, np.zeros(round(0.242 * 16000), dtype=np.float32), name="short-easy.wav")
    short_public = {"event_id": "short", "audio_path": str(short_path), "duration_s": 0.242}
    unknown, _ = evaluate_easyturn(short_public, FakeEasyTurn([None]), "test-config")
    assert unknown["total_nonbreak"] is True
    assert unknown["break_time"] == -1
