import pytest

from malgen.family import parse_family


@pytest.mark.parametrize(
    "sig,family,subtype",
    [
        ("Win.Trojan.Agent-1234567", "Win.Trojan", "Agent"),
        ("Win.Worm.Mytob.gen-123", "Win.Worm", "Mytob.gen"),
        ("Unix.Malware.Generic-98765", "Unix.Malware", "Generic"),
        ("Doc.Macro.Downloader-1", "Doc.Macro", "Downloader"),
        ("Eicar-Test-Signature", "Eicar-Test-Signature", None),
        ("Heuristics.Phishing.Email-42", "Heuristics.Phishing", "Email"),
    ],
)
def test_parse_family(sig, family, subtype):
    r = parse_family(sig)
    assert r.family == family
    assert r.subtype == subtype
