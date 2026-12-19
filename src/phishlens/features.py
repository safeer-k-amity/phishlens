"""URL normalization and hostname feature extraction for PhishLens.

Every feature here is computed from the URL text alone. The app never
opens the suspicious page, so a user can check a link without visiting it.

Why only the hostname? The PhiUSIIL dataset stores every legitimate URL as
"https://www.<domain>" with no path, while phishing URLs come in many
shapes. A model that sees the scheme, the "www." prefix or the path learns
that shortcut instead of learning what a phishing host looks like (see
audit.py). Normalizing to the bare hostname removes the shortcut.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit

import tldextract

# Offline extractor: uses the public suffix list bundled with the package,
# so the app works without internet access. Private suffixes (web.app,
# github.io, ...) are kept so free-hosting subdomains count as separate sites.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)

SUSPICIOUS_WORDS = (
    "login", "signin", "sign-in", "verify", "verification", "secure", "account",
    "update", "confirm", "banking", "wallet", "support", "recovery", "unlock",
    "billing", "payment", "invoice", "auth", "webmail", "password", "reward",
    "bonus", "claim", "airdrop", "gift", "free", "service", "customer", "helpdesk",
)

BRAND_WORDS = (
    "paypal", "apple", "icloud", "microsoft", "office", "outlook", "netflix",
    "amazon", "facebook", "instagram", "whatsapp", "google", "gmail", "yahoo",
    "chase", "wellsfargo", "bankofamerica", "hsbc", "dhl", "fedex", "usps",
    "coinbase", "binance", "metamask", "ledger", "steam", "adobe", "dropbox",
    "linkedin", "sbi", "hdfc", "icici", "paytm", "upi", "phonepe",
)

VOWELS = set("aeiou")

FEATURE_NAMES = [
    "host_length",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "digit_ratio",
    "num_labels",
    "subdomain_depth",
    "longest_label",
    "domain_length",
    "domain_has_digit",
    "domain_hyphens",
    "host_entropy",
    "vowel_ratio",
    "max_consonant_run",
    "is_ip",
    "is_punycode",
    "is_private_suffix",
    "suffix_length",
    "suffix_is_generic",
    "suspicious_word_count",
    "brand_in_subdomain",
    "brand_in_domain",
]

# Long-established generic and common country TLDs. A plain list, not a
# learned "risk score", so nothing here is fitted on the test data.
GENERIC_SUFFIXES = {
    "com", "org", "net", "edu", "gov", "int", "mil", "in", "co.in", "uk", "co.uk",
    "de", "fr", "it", "es", "nl", "jp", "co.jp", "au", "com.au", "ca", "us", "ch",
    "se", "no", "fi", "dk", "be", "at", "pl", "br", "com.br", "ru", "cn", "kr",
    "co.kr", "ir", "gr", "pt", "cz", "hu", "ro", "sk", "hr", "nz", "mx", "ar",
}


def normalize_host(url: str) -> str:
    """Return the bare lower-case hostname of a URL, without 'www.' or port."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    host = urlsplit(url).hostname or ""
    host = host.strip(".").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def registered_domain(host: str) -> str:
    """Registered domain (e.g. 'example.co.uk' or 'abc.web.app')."""
    ext = _EXTRACT(host)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}"
    return host


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return -sum(c / total * math.log2(c / total) for c in counts.values())


def _max_consonant_run(text: str) -> int:
    best = run = 0
    for ch in text:
        if ch.isalpha() and ch not in VOWELS:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def extract_features(url: str) -> dict:
    """Compute the hostname feature vector for one URL."""
    host = normalize_host(url)
    ext = _EXTRACT(host)
    labels = [p for p in host.split(".") if p]
    letters = [c for c in host if c.isalpha()]
    digits = sum(c.isdigit() for c in host)
    sub = ext.subdomain or ""
    dom = ext.domain or ""
    is_ip = _is_ip(host)

    return {
        "host_length": len(host),
        "num_dots": host.count("."),
        "num_hyphens": host.count("-"),
        "num_digits": digits,
        "digit_ratio": digits / len(host) if host else 0.0,
        "num_labels": len(labels),
        "subdomain_depth": 0 if not sub else sub.count(".") + 1,
        "longest_label": max((len(p) for p in labels), default=0),
        "domain_length": len(dom),
        "domain_has_digit": int(any(c.isdigit() for c in dom)),
        "domain_hyphens": dom.count("-"),
        "host_entropy": round(_entropy(host), 4),
        "vowel_ratio": (sum(c in VOWELS for c in letters) / len(letters)) if letters else 0.0,
        "max_consonant_run": _max_consonant_run(host),
        "is_ip": int(is_ip),
        "is_punycode": int("xn--" in host),
        "is_private_suffix": int(bool(ext.is_private)),
        "suffix_length": len(ext.suffix or ""),
        "suffix_is_generic": int((ext.suffix or "") in GENERIC_SUFFIXES),
        "suspicious_word_count": sum(w in host for w in SUSPICIOUS_WORDS),
        "brand_in_subdomain": int(any(b in sub for b in BRAND_WORDS)),
        "brand_in_domain": int(any(b in dom for b in BRAND_WORDS)),
    }


def path_warnings(url: str) -> list[str]:
    """Rule-based advisory notes about parts of the URL the model ignores.

    These are shown in the app as extra hints, and they do not change the
    model's score.
    """
    notes = []
    raw = url.strip()
    if "://" not in raw:
        raw = "http://" + raw
    parts = urlsplit(raw)
    if "@" in parts.netloc:
        notes.append("The address contains '@'. Browsers ignore everything before it, "
                     "a trick used to disguise the real site.")
    if url.strip().lower().startswith("http://"):
        notes.append("The link uses plain HTTP, so anything you type is sent unencrypted.")
    if parts.port and parts.port not in (80, 443):
        notes.append(f"The link points to an unusual port ({parts.port}).")
    tail = (parts.path + "?" + parts.query).lower()
    hits = sorted({w for w in SUSPICIOUS_WORDS if w in tail})
    if hits:
        notes.append("The page path mentions " + ", ".join(hits[:4]) +
                     ". Pages that ask you to log in or verify details deserve extra care.")
    if re.search(r"%[0-9a-f]{2}", tail):
        notes.append("Part of the address is percent-encoded, which can hide the real text.")
    return notes
