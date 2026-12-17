#!/usr/bin/env python
"""Closed-loop red-flag and strong-baseline protocols."""
from scripts._entrypoint import dispatch

dispatch({
    "redflag": "scripts.rebuild.closed_loop_redflag",
    "strong-fsm": "scripts.rebuild.closed_loop_strong_fsm",
    "strong-qwen": "scripts.rebuild.closed_loop_strong_qwen",
    "fixture": "scripts.rebuild.closed_loop_strong_baselines",
})
