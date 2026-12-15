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
