"""Checks for the down-and-out illustration."""

from __future__ import annotations

import numpy as np

from qa07.barrier import (
    BARRIER,
    S0,
    TERMINAL,
    down_and_out_call_payoff,
    european_call_payoff,
    first_crossing,
    path_a,
    path_b,
    validate_paths,
)
from qa07.payload import limits_payload
from qa07.smile import quote_table, STRIKES, SKEW_IV


def test_paths_satisfy_contract_constraints():
    report = validate_paths()
    assert report["ok"] is True
    surviving = path_a()
    knocked = path_b()
    assert surviving[0] == S0
    assert knocked[0] == S0
    assert surviving[-1] == TERMINAL
    assert knocked[-1] == TERMINAL
    assert float(np.min(surviving)) > BARRIER
    assert float(np.min(knocked)) <= BARRIER
    crossing = first_crossing(knocked)
    assert crossing is not None
    assert 0.42 <= crossing["time"] <= 0.62
    assert 70.0 <= float(np.min(knocked)) <= 75.0


def test_expiration_payoffs():
    assert european_call_payoff() == 10.0
    assert down_and_out_call_payoff(path_a()) == 10.0
    assert down_and_out_call_payoff(path_b()) == 0.0


def test_limits_payload_reuses_chapter_three_skew():
    payload = limits_payload()
    rows = quote_table(STRIKES, SKEW_IV, 1.0)
    assert payload["mode"] == "limits"
    assert payload["iv110Label"] == "25%"
    assert payload["iv80Label"] == "31%"
    assert abs(payload["iv110"] - 0.25) < 1e-10
    assert abs(payload["iv80"] - 0.31) < 1e-10
    assert abs(rows[3]["implied_vol"] - 0.25) < 1e-10
    assert abs(rows[0]["implied_vol"] - 0.31) < 1e-10
    assert payload["pathA"][0] == 100.0
    assert payload["pathB"][-1] == 120.0
    assert payload["barrierB"] == 0.0
