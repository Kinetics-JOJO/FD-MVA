# FD-MVA: Decoupling Real-Time Floor Control from Asynchronous Semantic Verification

**Stop, Correct, Resume — technical code for full-duplex Chinese medical voice agents.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](pyproject.toml)
[![MMedFD paper](https://img.shields.io/badge/arXiv-2509.19817-b31b1b.svg)](https://arxiv.org/abs/2509.19817)

FD-MVA separates **time-critical floor control** from **asynchronous semantic verification and clinical generation**. A fast reflex path provisionally mutes playback when a patient interrupts; a slower path refines the transcript, guards medical concepts, adjudicates the interruption, and regenerates the response. An explicit playback contract then resumes or redirects the dialogue instead of leaving the agent latched in a yield state.

This repository contains the **technical implementation only**: core Python packages, experiment entry points, configuration files, synthetic-input tests, and the two overview figures used in this README. Experimental datasets, frozen results, generated tables, technical reports, model weights, raw audio, and session transcripts are not included.

> **Research software only.** FD-MVA is not a certified medical device and must not be used for clinical triage, diagnosis, or treatment without appropriate validation, regulatory approval, and clinician oversight.

## Motivation

A clinical voice agent must do more than generate a fluent answer. When a patient interrupts, it must:

1. **Stop promptly** rather than waiting for ASR and LLM verification while playback continues.
2. **Correct conservatively** so that phonetically similar errors do not alter medical concepts or negations.
3. **Resume coherently** with the active task and updated patient state after the interruption.

Serial pipelines couple these timescales: semantic latency becomes additional playback overlap. FD-MVA commits a provisional mute from fast evidence while semantic verification continues asynchronously.

<p align="center">
  <img src="docs/assets/motivation.png" alt="Motivation: serial pipelines stop late, while FD-MVA decouples fast muting from asynchronous semantic verification" width="100%">
</p>

## System architecture

<p align="center">
  <img src="docs/assets/framework.png" alt="FD-MVA architecture: a fast reflex path, an asynchronous semantic and generation path, and explicit adjudication and playback control" width="100%">
</p>

### Fast reflex path

The fast path processes audio frames through voice-activity detection, streaming ASR, lexical and dense clinical evidence, and a risk-aware turn gate. It can issue a **provisional mute** without waiting for offline ASR, LLM reasoning, response generation, or TTS.

Relevant modules:

- `src/mmedfd/gates/`: finite-state, learned, and LLM turn gates.
- `src/mmedfd/control/`: playback directives and cancellation behavior.
- `src/mmedfd/env/`: causal observations, decisions, events, and playback state.

### Slow semantic and generation path

An asynchronous path performs offline ASR refinement, constrained concept correction, clinical generation, and mute-gated speech synthesis. Semantic adjudication either:

- **Rejects** a false or harmless interruption and resumes the retained plan; or
- **Confirms** the interruption, flushes stale TTS output, and queues an updated response.

Relevant modules:

- `src/mmedfd/guard.py`: lexical filtering, pinyin retrieval, semantic rollback, and correction provenance.
- `src/mmedfd/data/`: concept, timeline, and oracle utilities.
- `src/tts/`: CosyVoice text-normalization compatibility shim.

### Explicit recovery contract

The controller treats stopping and recovery as explicit state transitions rather than isolated predictions:

- **Non-blocking causality:** slow components never block the initial mute decision.
- **Deterministic recovery:** yield, resume, regeneration, and closure have explicit transitions.
- **Auditable control:** decisions and rollback rationales expose structured provenance.

## Repository layout

```text
src/mmedfd/
  control/                playback contract and directives
  gates/                  FSM, learned, and LLM turn gates
  env/                    causal environment, actions, events, replay, and scoring
  eval/                   closed-loop, rollout, metrics, and protocol logic
  metrics/                healthcare-concept error rate
  data/                   concepts, timelines, and oracle utilities
  guard.py                constrained clinical concept correction
src/tts/                  CosyVoice compatibility shim
configs/                  experiment and model configurations
scripts/
  canonical/run.py        canonical-data and learned-gate entry points
  sid/run.py              interruption-detection entry points
  guard/run.py            Guard and noise evaluation entry points
  closed_loop/run.py      closed-loop evaluation entry points
  latency/run.py          latency and TTS-restart entry points
  rebuild/                experiment implementations used by the entry points
  18_guard_eval.py        Guard evaluator
  19_guard_semantic_label.py
tests/                    synthetic-input unit and protocol tests
docs/assets/              README motivation and architecture figures
```

The `scripts/rebuild/` paths are retained for compatibility with experiment configurations and provenance references. Normal workflows should use the grouped `run.py` entry points.

## Installation

Python **3.11** is the reference version for the lightweight package.

```bash
git clone https://github.com/Kinetics-JOJO/FD-MVA.git
cd FD-MVA

python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows Git Bash: source .venv/Scripts/activate

python -m pip install -e .
python -m pip install -r requirements.txt
```

You can also create the environment with `uv venv --python 3.11 --seed .venv` or Conda before running the same pip commands.

Optional model-serving and GPU dependencies are listed in [requirements-gpu.txt](requirements-gpu.txt). Install them in a separate environment when running large-model inference.

## Tests

The retained tests use synthetic text, synthetic audio, and temporary files. They do not require the removed experimental evidence, raw datasets, model weights, or GPU services.

```bash
python -m pytest tests -q
```

Coverage includes the playback contract, stop/resume behavior, closed-loop protocol accounting, constrained Guard behavior, pinyin correction, HC-WER, patient policy, and causal SID controller behavior.

## Experiment entry points

Full experiments require external datasets, model checkpoints, and in some cases GPU or audio hardware. Prepare those assets separately and update the corresponding configuration or environment variables; do not place private data in this repository.

```bash
python scripts/canonical/run.py build --config configs/rebuild_2026_11.yaml
python scripts/canonical/run.py teacher
python scripts/canonical/run.py train-gate
python scripts/sid/run.py vad-fsm --force
python scripts/guard/run.py eval-dev
python scripts/closed_loop/run.py redflag run --variant patient_closure_fix
python scripts/latency/run.py e2e --trials 60
```

These commands are implementation entry points, not self-contained reproduction claims. Review each configuration before execution.

| Task | Typical requirement |
|---|---|
| Lightweight package and retained tests | CPU; Python 3.11 |
| Canonical data processing | External MMedFD assets and query WAV files |
| Learned-gate training and inference | Torch; prepared training assets |
| SID controllers | SID audio plus the selected ASR/VAD stack |
| SenseVoice, Qwen, and LLM Guard | Full inference environment; GPU recommended |
| Live latency and TTS restart | Warm model services; original model/audio assets; audio hardware where applicable |

## Data and model boundaries

- **MMedFD Lite:** CC BY-NC 4.0; no dataset release, session transcript, or raw audio is bundled.
- **SID-Bench:** users must obtain the dataset and review upstream permissions themselves; no SID audio or annotations are bundled.
- **DEMAND:** CC BY-SA 3.0; no recordings or mixtures are bundled.
- **Third-party models:** Qwen, SenseVoice, Whisper/faster-whisper, Silero VAD, Easy Turn, CosyVoice2, Moshi, and related assets retain their respective licenses and terms.

See [NOTICE](NOTICE) for third-party notices. Absence of an upstream license is not permission to redistribute.

## Responsible use

The implementation is intended for research on full-duplex control, constrained medical ASR correction, and interruption recovery. Synthetic tests verify software behavior only; they do not establish clinical safety, diagnostic accuracy, regulatory compliance, or performance on real patients.

## Citation

If this code or the underlying benchmark is useful for your research, please cite the **MMedFD paper**:

> Hongzhao Chen, XiaoYang Wang, Jing Lan, Hexiao Ding, Yufeng Jiang, MingHui Yang, DanHui Xu, Jun Luo, Nga-Chun Ng, Gerald W. Y. Cheng, Yunlin Mao, and Jung Sun Yoo. **MMedFD: A Real-world Healthcare Benchmark for Multi-turn Full-Duplex Automatic Speech Recognition.** arXiv:2509.19817, 2025. [Paper](https://arxiv.org/abs/2509.19817) · [Dataset and resources](https://github.com/Kinetics-JOJO/MMedFD)

```bibtex
@misc{chen2025mmedfdrealworldhealthcarebenchmark,
  title         = {MMedFD: A Real-world Healthcare Benchmark for Multi-turn Full-Duplex Automatic Speech Recognition},
  author        = {Hongzhao Chen and XiaoYang Wang and Jing Lan and Hexiao Ding and Yufeng Jiang and MingHui Yang and DanHui Xu and Jun Luo and Nga-Chun Ng and Gerald W. Y. Cheng and Yunlin Mao and Jung Sun Yoo},
  year          = {2025},
  eprint        = {2509.19817},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  url           = {https://arxiv.org/abs/2509.19817}
}
```

GitHub's **Cite this repository** metadata points to the same paper through [CITATION.cff](CITATION.cff).

## License

The project code is licensed under [Apache License 2.0](LICENSE). Copyright and third-party attribution notices are provided in [NOTICE](NOTICE). Third-party datasets, models, and upstream software are not relicensed by this repository.
