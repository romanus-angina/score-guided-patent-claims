from patentagent.claim import parse_claim, render_claim
from patentagent.data import split_claims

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
