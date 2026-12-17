#!/usr/bin/env python
"""Real-chain latency and TTS restart measurements."""
from scripts._entrypoint import dispatch

dispatch({
    "e2e": "scripts.rebuild.e2e_latency",
    "tts-synth": "scripts.rebuild.tts_restart_synth_acks",
    "tts-cached": "scripts.rebuild.tts_restart_probe",
    "tts-dynamic": "scripts.rebuild.tts_restart_dynamic",
    "tts-merge": "scripts.rebuild.tts_restart_merge",
})
