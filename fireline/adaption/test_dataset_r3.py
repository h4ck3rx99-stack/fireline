import json

from fireline.adaption.dataset_r3 import balance, strict_completion
from fireline.copilot.evaluate_local_commander import deployment_breakdown
from fireline.copilot.local_commander import LocalCommander


def test_strict_completion_drops_prose_and_renames_target():
    labels = [{"unit": "dozer_0", "action": "firebreak", "target_xy": [4.0, 7.0],
               "priority": 0.9, "reason": "protect village"}]
    out = json.loads(strict_completion(labels))
    assert out == {"assignments": [{"unit": "dozer_0", "action": "firebreak",
                                    "target_cell": [4, 7]}]}


def test_balance_keeps_about_15_percent_no_action():
    rows = [{"_n_assign": 1, "i": i} for i in range(500)] + \
           [{"_n_assign": 0, "i": i} for i in range(2000)]
    out = balance(rows, n_rows=400, seed=1)
    idle = sum(r["_n_assign"] == 0 for r in out)
    assert len(out) == 400 and idle == 60


def test_deployment_breakdown_counts():
    truth = {"assignments": [{"unit": "a", "action": "x", "target_xy": [1, 2]},
                             {"unit": "b", "action": "y", "target_xy": [3, 4]},
                             {"unit": "c", "action": "y", "target_xy": [5, 6]}]}
    pred = {"assignments": [{"unit": "a", "action": "x", "target_cell": [1, 2]},
                            {"unit": "b", "action": "y", "target_cell": [9, 9]},
                            {"unit": "d", "action": "x", "target_cell": [0, 0]}]}
    assert deployment_breakdown(truth, pred) == {
        "expected": 3, "exact": 1, "attempted": 2, "right_action": 2, "idle": 1, "invented": 1}


def test_validator_accepts_r3_strict_schema_and_rejects_unknown_units():
    prompt = json.dumps({"units": [{"id": "dozer_0"}]})
    ok = '{"assignments":[{"unit":"dozer_0","action":"firebreak","target_cell":[4,7]}]}'
    bad = '{"assignments":[{"unit":"ghost","action":"firebreak","target_cell":[4,7]}]}'
    r2_no_reason = '{"assignments":[{"unit":"dozer_0","action":"firebreak","target_xy":[4,7]}]}'
    assert LocalCommander._usable_output(ok, prompt) == ok
    assert LocalCommander._usable_output(bad, prompt) is None
    assert LocalCommander._usable_output(r2_no_reason, prompt) is None
