from patentagent.config import load_config
from patentagent.orchestrator import priority_vector


def _score(**overrides):
    base = {"B": 0.5, "N": 0.5, "F": 0.5, "D": 0.5, "A": 0.5, "K": 0.5, "U": 0.5}
    base.update(overrides)
    return base


def test_top_two_improve_when_tied():
    vector = priority_vector([_score()], load_config())
    assert vector["improve"] == ["B", "N"]
    assert vector["labels"]["B"] == "IMPROVE"
    assert vector["labels"]["K"] == "HOLD"


def test_preserve_takes_precedence_when_contribution_drops():
    history = [_score(B=0.8), _score(B=0.7)]
    vector = priority_vector(history, load_config())
    assert "B" in vector["preserve"]
    assert vector["labels"]["B"] == "PRESERVE"
    assert "B" not in vector["improve"]


def _valve():
    return _score(B=0.719, N=0.875, D=0.775, F=0.571, A=0.550, K=0.833)


def test_forced_metric_is_f_on_the_valve_scores():
    vector = priority_vector([_valve()], load_config(), improve_history=[])
    assert vector["forced"] == "F"
    assert "F" in vector["improve"]


def test_forced_metric_waits_when_it_was_improved_recently():
    vector = priority_vector([_valve()], load_config(), improve_history=[["F", "K"], ["A", "F"]])
    assert vector["forced"] is None
    assert "F" not in vector["improve"]


def test_tabu_skips_to_the_next_metrics_and_blocks_the_force():
    vector = priority_vector([_valve()], load_config(), tabu=["K", "A", "F"], improve_history=[])
    assert "F" not in vector["improve"]
    assert vector["improve"][0] == "B"
