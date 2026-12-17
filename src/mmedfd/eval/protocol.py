# -*- coding: utf-8 -*-
"""Executable train/dev-only model-selection and hybrid calibration guards."""
from __future__ import annotations

from typing import Any, Iterable


class ProtocolViolation(RuntimeError):
    pass


def select_checkpoint_on_dev(dev_eval: dict[str, dict[str, Any]]) -> str:
    """Select by dev cost-TAA, then epoch; there is deliberately no test argument."""
    if not dev_eval:
        raise ProtocolViolation("dev evaluation is empty; checkpoint selection is forbidden")
    for name, result in dev_eval.items():
        if "cost_decode" not in result or "TAA" not in result["cost_decode"]:
            raise ProtocolViolation(f"invalid dev evaluation for {name}")
    return max(dev_eval, key=lambda name: (
        float(dev_eval[name]["cost_decode"]["TAA"]), int(dev_eval[name]["epoch"])
    ))


def assert_calibration_protocol(calibration_split: str,
                                calibration_seeds: Iterable[int],
                                evaluation_split: str,
                                evaluation_seeds: Iterable[int]) -> dict[str, Any]:
    """Require one explicit split per side, disjoint splits and disjoint seeds."""
    if calibration_split not in {"train", "dev"}:
        raise ProtocolViolation("calibration split must be train or dev; test calibration is forbidden")
    if evaluation_split not in {"train", "dev", "test"}:
        raise ProtocolViolation("evaluation must name one train/dev/test split")
    if calibration_split == evaluation_split:
        raise ProtocolViolation("calibration and evaluation splits must be disjoint")
    cal_seeds = {int(seed) for seed in calibration_seeds}
    eval_seeds = {int(seed) for seed in evaluation_seeds}
    if not cal_seeds or not eval_seeds:
        raise ProtocolViolation("calibration and evaluation seeds must be explicit and nonempty")
    overlap = sorted(cal_seeds & eval_seeds)
    if overlap:
        raise ProtocolViolation(f"calibration/evaluation seed overlap is forbidden: {overlap}")
    return {
        "calibration_split": calibration_split,
        "calibration_seeds": sorted(cal_seeds),
        "evaluation_split": evaluation_split,
        "evaluation_seeds": sorted(eval_seeds),
        "seed_overlap": [],
        "split_overlap": [],
    }
