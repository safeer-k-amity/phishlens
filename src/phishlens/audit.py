"""Shortcut audit of the PhiUSIIL dataset.

Checks how well trivial rules separate the two classes. If a rule that
knows nothing about phishing scores close to 100%, a model trained on the
raw URLs would learn the same shortcut. Results go to results/audit.json
and results/figures/audit_shortcuts.png.

Run:  python -m phishlens.audit --data data/PhiUSIIL_Phishing_URL_Dataset.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _split(u: str):
    return urlsplit(u if "://" in u else "http://" + u)


def run(data_path: Path, out_dir: Path) -> dict:
    df = pd.read_csv(data_path, usecols=["URL", "label", "URLSimilarityIndex", "IsHTTPS"])
    df["is_phish"] = (df["label"] == 0).astype(int)
    parts = df["URL"].map(_split)
    df["has_www"] = df["URL"].str.contains("://www.", regex=False)
    df["has_path"] = parts.map(lambda s: bool(s.path.strip("/")) or bool(s.query))
    df["https"] = df["IsHTTPS"] == 1
    df["usi_100"] = df["URLSimilarityIndex"] == 100

    # Each rule predicts "legitimate" when its condition holds.
    rules = {
        "URLSimilarityIndex = 100": df["usi_100"],
        "Starts with https://www.": df["has_www"] & df["https"],
        "https + www + no path": df["has_www"] & df["https"] & ~df["has_path"],
        "Has no path": ~df["has_path"],
    }
    rows = []
    for name, cond in rules.items():
        pred_phish = (~cond).astype(int)
        acc = float((pred_phish == df["is_phish"]).mean())
        rows.append({"rule": name, "accuracy": round(acc, 4)})

    share = df.groupby("is_phish")[["has_www", "https", "has_path"]].mean().round(4)
    summary = {
        "rows": int(len(df)),
        "phishing": int(df["is_phish"].sum()),
        "legitimate": int((1 - df["is_phish"]).sum()),
        "duplicate_urls": int(df["URL"].duplicated().sum()),
        "share_by_class": {
            "legitimate": share.loc[0].to_dict(),
            "phishing": share.loc[1].to_dict(),
        },
        "rule_baselines": rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(json.dumps(summary, indent=2))

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    names = [r["rule"] for r in rows]
    vals = [r["accuracy"] * 100 for r in rows]
    bars = ax.barh(names, vals, color="#4C78A8")
    ax.set_xlim(50, 101)
    ax.set_xlabel("Accuracy (%) of a one-line rule, no machine learning")
    ax.invert_yaxis()
    for b, v in zip(bars, vals):
        ax.text(v - 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center",
                ha="right", color="white", fontsize=9)
    ax.set_title("Shortcut audit: trivial rules on the raw PhiUSIIL URLs", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "audit_shortcuts.png")
    plt.close(fig)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/PhiUSIIL_Phishing_URL_Dataset.csv"))
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    print(json.dumps(run(a.data, a.out), indent=2))
