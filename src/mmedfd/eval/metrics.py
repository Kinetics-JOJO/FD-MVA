# -*- coding: utf-8 -*-
"""Strict, reusable TCR and SYL metrics for production and diagnostic recompute."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable

import numpy as np


def fixed_checklist_pass(slots: dict[str, Any], checklist: list[str] | None) -> bool:
    """A fixed empty/missing checklist is a protocol failure, never ``all([])`` success."""
    if not checklist:
        return False
    try:
        return all(bool(slots[slot]["covered"]) for slot in checklist)
    except (KeyError, TypeError):
        return False


def _tcr_cohort(runs: list[dict[str, Any]], seeds: list[int], pass_field: str) -> dict[str, Any]:
    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        by_session[run["chat_id"]].append(run)
    k = len(seeds)
    pass_k_sessions = 0
    incomplete_sessions = 0
    for session_runs in by_session.values():
        by_seed = {int(run["seed"]): run for run in session_runs}
        complete = all(seed in by_seed for seed in seeds)
        incomplete_sessions += int(not complete)
        if complete and all(bool(by_session_run["_strict_pass"]) for by_session_run in
                           [by_seed[seed] for seed in seeds]):
            pass_k_sessions += 1
    n_runs = len(runs)
    n_sessions = len(by_session)
    n_pass = sum(bool(run["_strict_pass"]) for run in runs)
    empty_runs = [run for run in runs if not run.get("checklist")]
    return {
        "n_sessions": n_sessions,
        "n_runs": n_runs,
        "n_pass_runs": int(n_pass),
        "tcr": round(n_pass / n_runs, 6) if n_runs else None,
        "k": k,
        "pass_k": round(pass_k_sessions / n_sessions, 6) if n_sessions else None,
        "n_pass_k_sessions": pass_k_sessions,
        "n_incomplete_seed_sessions": incomplete_sessions,
        "empty_checklist_sessions": len({run["chat_id"] for run in empty_runs}),
        "empty_checklist_runs": len(empty_runs),
        "empty_checklist_pass_runs": sum(bool(run["_strict_pass"]) for run in empty_runs),
        "empty_checklist_legacy_pass_runs": sum(
            bool(run.get("_legacy_pass")) for run in empty_runs
        ),
        "pass_k_aggregation": "all configured seeds must be present and pass per session",
        "pass_field": pass_field,
    }


def summarize_tcr_runs(runs: list[dict[str, Any]], seeds: Iterable[int], *,
                       pass_field: str = "pass") -> dict[str, Any]:
    """Return all/nonempty cohorts; pass^k is session-first with complete seed coverage."""
    seeds = [int(seed) for seed in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and unique")
    strict = []
    for source in runs:
        run = dict(source)
        run["_legacy_pass"] = bool(source.get(pass_field))
        # Empty fixed checklists fail even when the legacy stored pass was True.
        run["_strict_pass"] = bool(source.get("checklist")) and bool(source.get(pass_field))
        strict.append(run)
    result = {
        "all_session": _tcr_cohort(strict, seeds, pass_field),
        "nonempty_session": _tcr_cohort(
            [run for run in strict if run.get("checklist")], seeds, pass_field
        ),
        "seeds": seeds,
        "empty_checklist_policy": "failure; legacy automatic successes removed",
    }
    per_split = {}
    for split in sorted({str(run.get("split", "unknown")) for run in strict}):
        subset = [run for run in strict if str(run.get("split", "unknown")) == split]
        per_split[split] = {
            "all_session": _tcr_cohort(subset, seeds, pass_field),
            "nonempty_session": _tcr_cohort(
                [run for run in subset if run.get("checklist")], seeds, pass_field
            ),
        }
    result["per_split"] = per_split
    return result


def _latency_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None,
                "min": None, "max": None}
    array = np.asarray(values, dtype=float)
    return {
        "n": len(values), "mean": round(float(array.mean()), 6),
        "p50": round(float(np.percentile(array, 50)), 6),
        "p95": round(float(np.percentile(array, 95)), 6),
        "min": round(float(array.min()), 6), "max": round(float(array.max()), 6),
    }


def summarize_syl_events(events: list[dict[str, Any]], budget_ms: float = 320.0) -> dict[str, Any]:
    """Full-eligible stop rate plus conditional latency and explicit censor reasons.

    Negative values are anticipatory stops: retained without clipping and counted
    as <= budget. Explicit timeout and missing stop remain failures in the full
    eligible denominator. Ineligible/no-playback-target events are censored, not
    silently called successes or latency observations.
    """
    eligible = [event for event in events if bool(event.get("agent_speaking_at_trf"))]
    n_censored = len(events) - len(eligible)
    observed: list[float] = []
    n_timeout = n_missed = n_success = 0
    for event in eligible:
        stop = event.get("stop")
        if not isinstance(stop, dict):
            if bool(event.get("timeout")):
                n_timeout += 1
            else:
                n_missed += 1
            continue
        try:
            value = float(stop["syl_ms"])
        except (KeyError, TypeError, ValueError):
            n_censored += 1
            continue
        if not math.isfinite(value):
            n_censored += 1
            continue
        observed.append(value)
        if bool(event.get("timeout")):
            # Contradictory records remain visible; an observed stop is not timeout.
            n_missed += 1
        if value <= budget_ms:
            n_success += 1
    n_eligible = len(eligible)
    anticipatory = [value for value in observed if value < 0]
    non_anticipatory = [value for value in observed if value >= 0]
    return {
        "n_total": len(events),
        "n_eligible": n_eligible,
        "n_observed_stop": len(observed),
        "n_timeout": n_timeout,
        "n_missed": n_missed,
        "n_censored": n_censored,
        "n_timeout_or_missing": n_timeout + n_missed,
        "n_success_within_budget": n_success,
        "n_success_320ms": n_success,
        "n_beyond_budget": sum(value > budget_ms for value in observed),
        "stop_rate_320ms": n_success / n_eligible if n_eligible else None,
        "stop_success_within_budget": n_success / n_eligible if n_eligible else None,
        "observed_stop_coverage": len(observed) / n_eligible if n_eligible else None,
        "conditional_latency_ms": _latency_stats(observed),
        "conditional_latency_scope": "valid observed stops only; not an all-event latency pass rate",
        "anticipatory": {
            "n": len(anticipatory),
            "rate_of_observed": round(len(anticipatory) / len(observed), 6) if observed else None,
            "latency_ms": _latency_stats(anticipatory),
            "non_anticipatory_latency_ms": _latency_stats(non_anticipatory),
            "policy": "negative SYL retained unclipped as early stop and included in stop_rate_320ms",
        },
        "n_negative_syl": len(anticipatory),
        "observed_syl_ms": observed,
        "budget_ms": budget_ms,
        "denominator": "all eligible events; explicit timeout and missed included",
        "censor_policy": "no playback target or invalid/nonfinite latency; never counted as success",
    }
