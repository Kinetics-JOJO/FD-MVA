from __future__ import annotations

import pytest

from mmedfd.eval.closed_loop import ClosedObs
from scripts.rebuild import closed_loop_strong_baselines as strong


def test_tuned_fsm_adapter_maps_only_acoustic_fields():
    controller = strong.TunedFSMClosedLoopController()
    speaking = ClosedObs(t=1.0, v_t=1, agent_audible=True, patient_onset_s=0.8, silence_s=0.0)
    assert controller.act(speaking) == "YIELD"
    speaking.patient_onset_s = 0.4
    assert controller.act(speaking) == "SPEAK"
    listening = ClosedObs(t=2.0, v_t=1, agent_audible=False, patient_onset_s=0.8, silence_s=0.0)
    assert controller.act(listening) == "LISTEN"
    silent = ClosedObs(t=3.0, v_t=0, agent_audible=False, patient_onset_s=0.0, silence_s=0.1)
    assert controller.act(silent) == "SPEAK"


def test_complete_run_reader_rejects_partial_duplicate_and_missing():
    base = {"chat_id": "s", "seed": 11, "arm": "fd_mva", "status": "complete"}
    assert strong.require_complete_runs([base], ["s"], [11], ["fd_mva"]) == [base]
    with pytest.raises(ValueError, match="non-complete"):
        strong.require_complete_runs([dict(base, status="partial")], ["s"], [11], ["fd_mva"])
    with pytest.raises(ValueError, match="duplicate"):
        strong.require_complete_runs([base, base], ["s"], [11], ["fd_mva"])
    with pytest.raises(ValueError, match="incomplete"):
        strong.require_complete_runs([], ["s"], [11], ["fd_mva"])


def test_censor_is_separate_and_timeout_stays_in_denominator():
    result = strong.protocol_metric_self_check()
    assert result["status"] == "passed"
    assert result["actual"] == {
        "n_eligible": 3,
        "n_success_320ms": 1,
        "n_timeout": 1,
        "n_missed": 1,
        "n_censored": 1,
    }
