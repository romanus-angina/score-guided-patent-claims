from patentagent.schedule import interleave_by_domain


def test_interleave_rotates_domains():
    patents = [
        {"id": "c1", "domain": "computing"},
        {"id": "c2", "domain": "computing"},
        {"id": "t1", "domain": "telecom"},
        {"id": "m1", "domain": "mechanical"},
        {"id": "m2", "domain": "mechanical"},
    ]
    ordered = interleave_by_domain(patents, ["computing", "telecom", "mechanical"])
    assert [row["id"] for row in ordered] == ["c1", "t1", "m1", "c2", "m2"]
