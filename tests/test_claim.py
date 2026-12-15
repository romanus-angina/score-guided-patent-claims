from patentagent.claim import parse_claim, render_claim
from patentagent.data import split_claims
from patentagent.loop import _tabu_metrics, edit_outcome

CLAIMS = [
    "A wireless communication device comprising: a transceiver configured to receive a signal; a processor coupled to the transceiver; and a memory storing instructions that cause the processor to decode the signal.",
    "A gear assembly consisting of: a housing; a shaft disposed in the housing; and a gear fixed to the shaft.",
    "A polymer blend consisting essentially of: a polyethylene resin; and a UV stabilizer dispersed in the polyethylene resin.",
    "An input method including: receiving a touch input at a touchscreen; determining a gesture from the touch input; and executing a command associated with the gesture.",
    'Claim 1: "A system comprising a pump\n; and a valve connected to the pump"',
]


def test_five_claims_round_trip():
    expected = [
        ("comprising", 3),
        ("consisting of", 3),
        ("consisting essentially of", 2),
        ("including", 3),
        ("comprising", 2),
    ]
    for text, (transition, n_elements) in zip(CLAIMS, expected):
        parsed = parse_claim(text)
        assert parsed.transition == transition
        assert len(parsed.elements) == n_elements
        assert parsed.preamble
        again = parse_claim(render_claim(parsed))
        assert again.transition == parsed.transition
        assert again.elements == parsed.elements
        assert again.preamble == parsed.preamble
        assert render_claim(again).endswith(".")


def test_leading_claim_number_is_stripped():
    parsed = parse_claim("1. A system comprising: a pump; and a valve coupled to the pump.")
    assert parsed.preamble == "A system"
    assert "." not in parsed.raw[:-1]


def test_edit_outcome_and_tabu_window():
    assert edit_outcome(False, 0.5, 0.5) == "no change"
    assert edit_outcome(True, 0.50, 0.512) == "U changed by +0.012"
    state = {
        "iterations": [
            {
                "iteration": 2,
                "attempts": [{"iteration": 2, "noop": True, "target_metrics": ["K", "A"]}],
            }
        ]
    }
    assert _tabu_metrics(state, 5, 3) == ["K", "A"]
    assert _tabu_metrics(state, 6, 3) == []


def test_strict_coverage_is_lemma_only():
    from patentagent.config import load_config
    from patentagent.judge import _lemma_match, _lenient_match, coverage_from_entities

    config = load_config()
    filed = [{"lemma": "seat", "norm": "seat", "embedding": [1.0, 0.0]}]
    generated = [{"lemma": "chair", "norm": "seat", "embedding": [1.0, 0.0]}]
    report = coverage_from_entities(generated, filed, config)
    assert report["lenient_recall"] == 1.0
    assert report["lenient_precision"] == 1.0
    assert report["strict_recall"] == 0.0
    assert report["strict_precision"] == 0.0
    assert report["strict_f1"] == 0.0
    matched = coverage_from_entities(
        [{"lemma": "seat", "norm": "seat pan", "embedding": [0.0, 1.0]}],
        filed,
        config,
    )
    assert matched["strict_recall"] == 1.0
    assert matched["strict_precision"] == 1.0
    assert matched["strict_f1"] == 1.0
    assert _lenient_match(filed[0], generated[0], 0.75) is True
    assert _lemma_match(filed[0], generated[0], 0.75) is False


def test_inline_numbered_claims_split():
    raw = (
        "A device comprising: a sensor. 2. The device of claim 1, wherein the sensor is a camera. "
        "3. The device of claim 2, further comprising a battery."
    )
    claims = split_claims(raw)
    assert len(claims) == 3
    assert claims[0].startswith("A device")
    assert claims[1].startswith("The device of claim 1")
    assert not claims[0].startswith("1.")


def test_identical_claims_skip_the_judge(tmp_path, monkeypatch):
    from patentagent.config import load_config
    from patentagent.judge import judge_patent
    from patentagent.llm import RunContext
    from patentagent.storage import write_json

    ctx = RunContext(run_id="judge-skip", config=load_config(), root=tmp_path)
    claim = "1. A system comprising: a pump."
    other = "A system comprising: a pump."
    for name, text in (("single", claim), ("naive", other), ("score_guided", claim)):
        write_json(
            ctx.run_dir() / "patents" / "1" / f"{name}.json",
            {
                "finished": True,
                "final_claim": text,
                "best_claim": text,
                "iterations": [{"scores": {"B": 0.4}}],
                "best_scores": {"B": 0.4},
            },
        )

    def fail_call(*args, **kwargs):
        raise AssertionError("judge model was called")

    monkeypatch.setattr("patentagent.judge.call_llm", fail_call)
    monkeypatch.setattr(
        "patentagent.judge.coverage_report",
        lambda *args, **kwargs: {
            "lenient_recall": None,
            "lenient_precision": None,
            "lenient_f1": None,
            "strict_recall": None,
            "strict_precision": None,
            "strict_f1": None,
        },
    )
    result = judge_patent({"id": "1", "title": "T", "summary": "S", "domain": "computing"}, ctx, {})
    assert result["n_identical_ties"] == 3
    assert {tuple(row["pair"]) for row in result["comparisons"]} == {
        ("score_guided", "single"),
        ("score_guided", "naive"),
        ("naive", "single"),
    }
    assert all(row["winner"] == "tie" and row["identical"] for row in result["comparisons"])
