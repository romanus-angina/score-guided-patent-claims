from pathlib import Path

from patentagent.config import load_config, project_root
from patentagent.localmodels import normalize_name
from patentagent.metrics import score_claim, utility

ROOT = project_root()


def _dkg(names, types):
    nodes = [{"id": normalize_name(name), "type": kind} for name, kind in zip(names, types)]
    return {"nodes": nodes, "edges": [], "novelty_nodes": [node["id"] for node in nodes], "novelty_edges": []}


def test_chair_example_is_concrete():
    claim = (ROOT / "data" / "reference" / "chair_example.txt").read_text(encoding="utf-8").strip()
    dkg = _dkg(["seat pan", "leg", "backrest"], ["component", "component", "component"])
    scores = score_claim(claim, dkg, claim, is_initial=True)
    print("CHAIR", {key: round(scores[key], 3) for key in ("B", "N", "D", "F", "A", "K", "U")})
    print("CHAIR_PARTS", {key: scores["components"][key] for key in ("B_lexical", "B_modifier", "B_effective", "A_r", "F_failed", "K_tokens")})
    assert scores["A"] < 0.2
    assert scores["F"] >= 0.7
    assert scores["D"] > 0.5
    assert scores["K"] < 0.5
    assert scores["N"] > 0.5
    assert scores["U"] == utility(scores)


def test_overbroad_claim_loses_novelty_and_effective_breadth():
    config = load_config()
    initial = "A power converter comprising: a lithium battery cell; and a buck converter coupled to the lithium battery cell."
    vague = "A system comprising: a component; and another component coupled to the component."
    dkg = _dkg(["lithium battery cell", "buck converter"], ["component", "component"])
    base = score_claim(initial, dkg, initial, is_initial=True, config=config)
    broad = score_claim(vague, dkg, initial, is_initial=False, config=config)
    print("BASE_B", round(base["components"]["B_lexical"], 3), "BROAD_B", round(broad["components"]["B_lexical"], 3))
    print("BROAD_N", round(broad["N"], 3), "BROAD_EFF", round(broad["components"]["B_effective"], 3))
    assert broad["components"]["B_lexical"] > base["components"]["B_lexical"]
    assert broad["N"] < 0.3
    assert broad["components"]["B_effective"] < 0.5


def test_antecedent_error_lowers_fidelity():
    good = "A device comprising: an antenna; a sensor; and a processor coupled to the antenna."
    bad = "A device comprising: a sensor; and a processor coupled to the antenna."
    dkg = {"nodes": [], "novelty_nodes": []}
    good_scores = score_claim(good, dkg, good, is_initial=True)
    bad_scores = score_claim(bad, dkg, bad, is_initial=True)
    assert "antecedent_basis" in bad_scores["components"]["F_failed"]
    assert bad_scores["F"] < good_scores["F"]
