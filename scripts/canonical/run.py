#!/usr/bin/env python
"""Canonical data, teacher assets, and gate training."""
from scripts._entrypoint import dispatch

dispatch({
    "build": "scripts.rebuild.build_canonical",
    "teacher": "scripts.rebuild.build_teacher_assets",
    "train-gate": "scripts.rebuild.train_rebuild_gate",
    "identity": "scripts.rebuild.method_identity",
})
