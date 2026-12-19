"""Load the trained model and turn a URL into a verdict with plain-English reasons."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .features import FEATURE_NAMES, extract_features, normalize_host, path_warnings

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "phishlens_model.joblib"

# How each feature is described to a non-technical user. The first text is
# used when the value is above the typical (median) value, the second when it
# is at or below it. Whether the sentence is listed as "risky" or "normal"
# depends on which way it moved the score for this particular link.
REASONS = {
    "host_length": ("The web address is long ({v} characters).",
                    "The web address is short ({v} characters)."),
    "num_dots": ("The address stacks several names together ({v} dots).",
                 "The address has a simple structure ({v} dots)."),
    "num_hyphens": ("The address uses {v} hyphens.", "The address uses few or no hyphens."),
    "num_digits": ("The address contains {v} digits.", "The address has few or no digits."),
    "digit_ratio": ("Numbers make up a large share of the address.",
                    "The address is mostly letters."),
    "num_labels": ("The address is split into many parts ({v}).", "The address has few parts ({v})."),
    "subdomain_depth": ("The site name has {v} extra sub-names in front of it.",
                        "There are no extra sub-names in front of the site name."),
    "longest_label": ("One part of the address is long ({v} characters).",
                      "No part of the address is long."),
    "domain_length": ("The main site name is long ({v} characters).",
                      "The main site name is short ({v} characters)."),
    "domain_has_digit": ("The main site name contains numbers.", "The main site name has no numbers."),
    "domain_hyphens": ("The main site name contains hyphens.", "The main site name has no hyphens."),
    "host_entropy": ("The letters look varied and random.", "The letters look like a readable name."),
    "vowel_ratio": ("The address has a normal mix of vowels.",
                    "The address has few vowels, so it is hard to pronounce."),
    "max_consonant_run": ("The address has a long run of consonants ({v}).",
                          "The letters form pronounceable chunks."),
    "is_ip": ("The link uses a raw IP address instead of a site name.",
              "The link uses a proper site name."),
    "is_punycode": ("The address uses special characters (punycode) that can imitate other letters.",
                    "The address uses plain letters."),
    "is_private_suffix": ("The site is on a free hosting service (like web.app or github.io), "
                          "where anyone can create a page in minutes.",
                          "The site has its own registered domain."),
    "suffix_length": ("The ending of the address is long.", "The ending of the address is short."),
    "suffix_is_generic": ("The address ends in a widely used ending such as .com, .org or .in.",
                          "The address ends in a less common ending (or a raw IP address), "
                          "which scammers often prefer."),
    "suspicious_word_count": ("The address contains pressure words like 'login', 'verify' or 'secure'.",
                              "The address has no pressure words like 'login' or 'verify'."),
    "brand_in_subdomain": ("A well-known brand name appears in front of a different site name.",
                           "No brand name appears in front of the site name."),
    "brand_in_domain": ("The address contains a well-known brand name. Check that it is the official site.",
                        "The address does not borrow a well-known brand name."),
}


class Predictor:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL):
        model_path = Path(model_path)
        bundle = joblib.load(model_path)
        self.gb = bundle["gb"]
        # The character n-gram model is stored in its own file next to the main one.
        self.ngram = bundle["ngram"] if "ngram" in bundle else joblib.load(
            model_path.with_name("phishlens_ngram.joblib"))
        self.median = bundle["median"]
        self.threshold = bundle["threshold"]

    def _explain(self, feats: dict, top: int = 3):
        """Local explanation by occlusion: swap each feature for the training
        median and measure how much the gradient boosting score moves.

        The score is compared in log-odds rather than probability, because
        probabilities flatten out near 0 and 1 and would hide the reasons
        behind very confident predictions."""
        base = self.gb.decision_function(pd.DataFrame([feats], columns=FEATURE_NAMES))[0]
        rows = []
        for f in FEATURE_NAMES:
            alt = dict(feats)
            alt[f] = self.median[f]
            rows.append(alt)
        alts = self.gb.decision_function(pd.DataFrame(rows, columns=FEATURE_NAMES))
        effects = sorted(zip(FEATURE_NAMES, base - alts), key=lambda t: abs(t[1]), reverse=True)
        towards_phish = [(f, d) for f, d in effects if d > 0.15][:top]
        towards_legit = [(f, d) for f, d in effects if d < -0.15][:top]

        def text(f, d):
            v = feats[f]
            high = v > self.median[f] if f not in ("vowel_ratio",) else v >= self.median[f]
            v = round(v, 2) if isinstance(v, float) else v
            return {"feature": f, "effect": round(float(d), 3),
                    "text": REASONS[f][0 if high else 1].format(v=v)}

        return ([text(f, d) for f, d in towards_phish],
                [text(f, d) for f, d in towards_legit])

    def check(self, url: str) -> dict:
        host = normalize_host(url)
        if not host or "." not in host:
            raise ValueError("Please enter a full web address, for example example.com")
        feats = extract_features(url)
        x = pd.DataFrame([feats], columns=FEATURE_NAMES)
        p_gb = float(self.gb.predict_proba(x)[:, 1][0])
        p_ng = float(self.ngram.predict_proba([host])[:, 1][0])
        prob = (p_gb + p_ng) / 2
        if prob >= 0.8:
            verdict = "dangerous"
        elif prob >= self.threshold:
            verdict = "suspicious"
        elif prob >= 0.3:
            verdict = "uncertain"
        else:
            verdict = "likely_safe"
        red, green = self._explain(feats)
        return {
            "url": url.strip(),
            "host": host,
            "risk": round(prob * 100, 1),
            "verdict": verdict,
            "is_phishing": prob >= self.threshold,
            "model_scores": {"gradient_boosting": round(p_gb, 4), "char_ngram": round(p_ng, 4)},
            "reasons_risky": red,
            "reasons_safe": green,
            "advisories": path_warnings(url),
        }
