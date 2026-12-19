from fireline.copilot.evaluate_local_commander import _unit_decisions


def test_unit_assignment_agreement_compares_action_and_target_for_all_units():
    situation = {"units": [{"id": "engine_0"}, {"id": "dozer_0"}]}
    truth = {"assignments": [{"unit": "engine_0", "action": "wet_line",
                              "target_xy": [4, 7]}]}
    prediction = {"assignments": [{"unit": "engine_0", "action": "wet_line",
                                   "target_xy": [4, 7]}]}
    assert _unit_decisions(situation, truth, prediction) == (2, 2)


def test_wrong_target_and_false_positive_count_as_disagreement():
    situation = {"units": [{"id": "engine_0"}, {"id": "dozer_0"}]}
    truth = {"assignments": [{"unit": "engine_0", "action": "wet_line",
                              "target_xy": [4, 7]}]}
    prediction = {"assignments": [{"unit": "engine_0", "action": "wet_line",
                                   "target_xy": [4, 8]},
                                  {"unit": "dozer_0", "action": "firebreak",
                                   "target_xy": [3, 3]}]}
    assert _unit_decisions(situation, truth, prediction) == (0, 2)
