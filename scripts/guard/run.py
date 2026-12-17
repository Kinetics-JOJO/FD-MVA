#!/usr/bin/env python
"""Guard lexicon, dev/lockbox evaluation, and DEMAND stress pipeline."""
from scripts._entrypoint import dispatch

dispatch({
    "lexicon": "scripts.rebuild.guard_01_lexicon",
    "workpoint": "scripts.rebuild.guard_02_workpoint",
    "semantic-dev": "scripts.rebuild.guard_03_semantic_label",
    "llm-dev": "scripts.rebuild.guard_04_llm_correct",
    "eval-dev": "scripts.rebuild.guard_05_dev_eval",
    "lockbox-prep": "scripts.rebuild.guard_06_lockbox_prep",
    "lockbox-llm": "scripts.rebuild.guard_07_lockbox_llm",
    "lockbox-report": "scripts.rebuild.guard_08_lockbox_report",
    "cross-family": "scripts.rebuild.guard_09_cross_family",
    "noise-fetch": "scripts.rebuild.noise_01_fetch",
    "noise-mix": "scripts.rebuild.noise_02_mix",
    "noise-asr": "scripts.rebuild.noise_03_asr",
    "noise-prep": "scripts.rebuild.noise_04_prep_label",
    "noise-label": "scripts.rebuild.noise_05_label",
    "noise-eval": "scripts.rebuild.noise_06_eval",
})
