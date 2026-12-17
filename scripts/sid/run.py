#!/usr/bin/env python
"""SID-Bench preparation, causal controllers, and verification."""
from scripts._entrypoint import dispatch

dispatch({
    "audit": "scripts.rebuild.sid_protocol",
    "vad-fsm": "scripts.rebuild.sid_vad_fsm",
    "semantic": "scripts.rebuild.sid_semantic_gate",
    "easyturn": "scripts.rebuild.sid_easyturn",
    "verify-semantic": "scripts.rebuild.verify_sid_semantic_gate",
    "verify-easyturn": "scripts.rebuild.verify_sid_easyturn",
})
