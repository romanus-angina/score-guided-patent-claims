from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "patentagent"
ALLOWED = {"data.py", "judge.py"}


def test_pipeline_does_not_reference_held_out_file():
    offenders = []
    for path in ROOT.rglob("*.py"):
        if "analysis" in path.parts:
            continue
        if path.name in ALLOWED:
            continue
        text = path.read_text(encoding="utf-8")
        if "held_out_claims" in text:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []
