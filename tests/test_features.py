import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishlens.features import (FEATURE_NAMES, extract_features, normalize_host,  # noqa: E402
                                path_warnings, registered_domain)


def test_normalize_strips_scheme_www_path_and_port():
    assert normalize_host("https://www.Example.com:8080/login?x=1") == "example.com"
    assert normalize_host("example.com") == "example.com"
    assert normalize_host("  http://sub.example.co.uk/  ") == "sub.example.co.uk"


def test_same_site_gives_same_features_with_or_without_www_and_path():
    a = extract_features("https://www.example.com")
    b = extract_features("http://example.com/some/long/path?id=3")
    assert a == b


def test_feature_vector_is_complete():
    f = extract_features("abc.example.com")
    assert list(f) == FEATURE_NAMES


def test_ip_and_punycode_flags():
    assert extract_features("http://192.168.1.10/login")["is_ip"] == 1
    assert extract_features("xn--pypal-4ve.com")["is_punycode"] == 1
    assert extract_features("example.com")["is_ip"] == 0


def test_private_suffix_and_registered_domain():
    f = extract_features("paypal-login.web.app")
    assert f["is_private_suffix"] == 1
    assert f["brand_in_domain"] == 1
    assert registered_domain("a.b.example.co.uk") == "example.co.uk"
    assert registered_domain("misjrg-sav.web.app") == "misjrg-sav.web.app"


def test_suspicious_words_and_brand_in_subdomain():
    f = extract_features("paypal.secure-login-verify.com")
    assert f["brand_in_subdomain"] == 1
    assert f["suspicious_word_count"] >= 3


def test_path_warnings():
    notes = path_warnings("http://user@evil.example:8081/account/verify")
    text = " ".join(notes)
    assert "@" in text and "HTTP" in text and "8081" in text and "verify" in text
    assert path_warnings("https://example.com") == []
    # A link typed without a scheme is not reported as plain HTTP
    assert not any("HTTP" in n for n in path_warnings("example.com/verify"))
