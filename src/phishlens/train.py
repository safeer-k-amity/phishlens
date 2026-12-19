"""Train and evaluate PhishLens models on hostname-only features.

Steps
1. Normalize every URL to its bare hostname and drop duplicates and
   hosts that appear with both labels.
2. Split 80/20 by registered domain, so sites from the same domain never
   appear in both training and test data.
3. Compare five models with 5-fold grouped cross-validation on the
   training part, then evaluate once on the held-out test part.
4. Compare the two best models with McNemar's test.
5. Save the chosen model, metrics and figures.

Run:  python -m phishlens.train --data data/PhiUSIIL_Phishing_URL_Dataset.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .features import FEATURE_NAMES, extract_features, normalize_host, registered_domain

SEED = 42


def load_hosts(data_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(data_path, usecols=["URL", "label"])
    raw["is_phish"] = (raw["label"] == 0).astype(int)
    raw["host"] = raw["URL"].map(normalize_host)
    raw = raw[raw["host"] != ""]
    # Hosts that carry both labels are ambiguous, so drop them.
    label_count = raw.groupby("host")["is_phish"].nunique()
    conflicting = set(label_count[label_count > 1].index)
    clean = raw[~raw["host"].isin(conflicting)].drop_duplicates("host").copy()
    clean["group"] = clean["host"].map(registered_domain)
    stats = {
        "raw_rows": int(len(raw)),
        "conflicting_hosts_removed": len(conflicting),
        "unique_hosts": int(len(clean)),
        "registered_domains": int(clean["group"].nunique()),
        "phishing_hosts": int(clean["is_phish"].sum()),
        "legitimate_hosts": int((1 - clean["is_phish"]).sum()),
    }
    clean.attrs["stats"] = stats
    return clean.reset_index(drop=True)


def build_matrix(hosts: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([extract_features(h) for h in hosts], columns=FEATURE_NAMES)


def make_models() -> dict:
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                                n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08,
                                                            max_leaf_nodes=63, random_state=SEED),
    }


def make_ngram_model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                        max_features=300_000),
        LogisticRegression(max_iter=3000, C=4.0),
    )


def scores(y_true, prob, threshold=0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
        "false_positive_rate": fp / (fp + tn),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def mcnemar(y, pred_a, pred_b) -> dict:
    a_right = pred_a == y
    b_right = pred_b == y
    b = int(np.sum(a_right & ~b_right))
    c = int(np.sum(~a_right & b_right))
    stat = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) else 0.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c,
            "chi2": stat, "p_value": float(chi2.sf(stat, 1))}


def run(data_path: Path, out: Path, model_dir: Path) -> dict:
    t0 = time.time()
    df = load_hosts(data_path)
    print("data", df.attrs["stats"])

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, df["is_phish"], df["group"]))
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    overlap = len(set(train["group"]) & set(test["group"]))

    X_tr, X_te = build_matrix(train["host"]), build_matrix(test["host"])
    y_tr, y_te = train["is_phish"].to_numpy(), test["is_phish"].to_numpy()
    print("features built", round(time.time() - t0, 1), "s")

    # 5-fold grouped cross-validation on the training part
    cv = {}
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(X_tr, y_tr, train["group"]))
    candidates = {**make_models(), "Char n-gram LR": None}
    for name in candidates:
        f1s, aucs = [], []
        for a, b in folds:
            if name == "Char n-gram LR":
                m = make_ngram_model().fit(train["host"].iloc[a], y_tr[a])
                p = m.predict_proba(train["host"].iloc[b])[:, 1]
            else:
                m = make_models()[name].fit(X_tr.iloc[a], y_tr[a])
                p = m.predict_proba(X_tr.iloc[b])[:, 1]
            s = scores(y_tr[b], p)
            f1s.append(s["f1"]); aucs.append(s["roc_auc"])
        cv[name] = {"f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
                    "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs))}
        print("cv", name, cv[name])

    # Fit on the full training part, evaluate once on the test part
    test_scores, probs, fit_time = {}, {}, {}
    fitted = {}
    for name in candidates:
        start = time.time()
        if name == "Char n-gram LR":
            m = make_ngram_model().fit(train["host"], y_tr)
            p = m.predict_proba(test["host"])[:, 1]
        else:
            m = make_models()[name].fit(X_tr, y_tr)
            p = m.predict_proba(X_te)[:, 1]
        fit_time[name] = time.time() - start
        fitted[name], probs[name] = m, p
        test_scores[name] = {**scores(y_te, p), "train_seconds": round(fit_time[name], 1)}

    # Hybrid: average of gradient boosting and the character model
    hybrid_p = (probs["Gradient Boosting"] + probs["Char n-gram LR"]) / 2
    probs["Hybrid (GB + n-gram)"] = hybrid_p
    test_scores["Hybrid (GB + n-gram)"] = {**scores(y_te, hybrid_p), "train_seconds":
                                           round(fit_time["Gradient Boosting"] + fit_time["Char n-gram LR"], 1)}

    ranked = sorted(test_scores, key=lambda k: test_scores[k]["f1"], reverse=True)
    best, second = ranked[0], ranked[1]
    test_mc = mcnemar(y_te, (probs[best] >= .5).astype(int), (probs[second] >= .5).astype(int))
    gb_vs_lr = mcnemar(y_te, (probs["Gradient Boosting"] >= .5).astype(int),
                       (probs["Logistic Regression"] >= .5).astype(int))

    # Latency of the full pipeline used by the app (feature extraction + both models)
    sample = test["host"].sample(2000, random_state=SEED).tolist()
    start = time.time()
    for h in sample:
        x = pd.DataFrame([extract_features(h)], columns=FEATURE_NAMES)
        fitted["Gradient Boosting"].predict_proba(x)
        fitted["Char n-gram LR"].predict_proba([h])
    latency_ms = (time.time() - start) / len(sample) * 1000

    # Global feature importance for the gradient boosting model
    sub = X_te.sample(8000, random_state=SEED)
    pi = permutation_importance(fitted["Gradient Boosting"], sub, y_te[sub.index],
                                scoring="f1", n_repeats=5, random_state=SEED, n_jobs=1)
    importance = sorted(zip(FEATURE_NAMES, pi.importances_mean, pi.importances_std),
                        key=lambda t: t[1], reverse=True)

    # Error analysis: where does the chosen model go wrong?
    chosen = "Hybrid (GB + n-gram)"
    pred = (probs[chosen] >= .5).astype(int)
    errs = test.assign(prob=probs[chosen], pred=pred)
    fp_ex = errs[(errs.pred == 1) & (errs.is_phish == 0)].sort_values("prob", ascending=False)
    fn_ex = errs[(errs.pred == 0) & (errs.is_phish == 1)].sort_values("prob")
    by_private = errs.assign(priv=X_te["is_private_suffix"].to_numpy()) \
        .groupby("priv").apply(lambda g: float((g.pred == g.is_phish).mean()), include_groups=False)

    # Threshold trade-off table for the chosen model
    thresholds = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        s = scores(y_te, probs[chosen], t)
        thresholds.append({"threshold": t, **{k: s[k] for k in ("precision", "recall", "f1", "false_positive_rate")}})

    # Save models for the app
    model_dir.mkdir(parents=True, exist_ok=True)
    # Two files, so each stays small enough for a browser upload to GitHub.
    joblib.dump({"gb": fitted["Gradient Boosting"], "features": FEATURE_NAMES,
                 "median": X_tr.median().to_dict(), "threshold": 0.5},
                model_dir / "phishlens_model.joblib", compress=("xz", 9))
    joblib.dump(fitted["Char n-gram LR"], model_dir / "phishlens_ngram.joblib", compress=("xz", 9))

    out.mkdir(parents=True, exist_ok=True)
    result = {
        "data": df.attrs["stats"],
        "split": {"train_hosts": int(len(train)), "test_hosts": int(len(test)),
                  "train_phishing": int(y_tr.sum()), "test_phishing": int(y_te.sum()),
                  "domain_overlap_between_train_and_test": overlap},
        "cross_validation": cv,
        "test": test_scores,
        "ranking_by_f1": ranked,
        "mcnemar_best_vs_second": {"best": best, "second": second, **test_mc},
        "mcnemar_gb_vs_lr": gb_vs_lr,
        "latency_ms_per_url": round(latency_ms, 2),
        "permutation_importance_gb": [{"feature": f, "mean": float(m), "std": float(s)}
                                      for f, m, s in importance],
        "thresholds_hybrid": thresholds,
        "accuracy_by_private_suffix": {"regular_domain": by_private.get(0), "free_hosting_suffix": by_private.get(1)},
        "false_positive_examples": fp_ex[["host", "prob"]].head(15).to_dict("records"),
        "false_negative_examples": fn_ex[["host", "prob"]].head(15).to_dict("records"),
        "seconds_total": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=float))
    make_figures(out / "figures", df, X_tr, train, y_te, probs, test_scores, importance, chosen)
    return result


def make_figures(fig_dir: Path, df, X_tr, train, y_te, probs, test_scores, importance, chosen):
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    blue, orange = "#4C78A8", "#E45756"

    # Class balance after cleaning
    fig, ax = plt.subplots(figsize=(4.5, 3), dpi=150)
    counts = df["is_phish"].value_counts().sort_index()
    ax.bar(["Legitimate", "Phishing"], counts.values, color=[blue, orange])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    ax.set_ylabel("Unique hostnames")
    ax.set_title("Hostnames after cleaning")
    fig.tight_layout(); fig.savefig(fig_dir / "class_balance.png"); plt.close(fig)

    # Distributions of four features by class
    feats = ["host_length", "num_hyphens", "host_entropy", "subdomain_depth"]
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.6), dpi=150)
    ytr = train["is_phish"].to_numpy()
    for ax, f in zip(axes.ravel(), feats):
        lo, hi = X_tr[f].quantile(0.005), X_tr[f].quantile(0.995)
        bins = np.linspace(lo, hi, 30) if X_tr[f].nunique() > 12 else np.arange(lo - .5, hi + 1.5)
        ax.hist(X_tr[f][ytr == 0], bins=bins, alpha=.6, density=True, color=blue, label="Legitimate")
        ax.hist(X_tr[f][ytr == 1], bins=bins, alpha=.6, density=True, color=orange, label="Phishing")
        ax.set_title(f.replace("_", " "))
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Feature distributions in the training data", fontsize=10)
    fig.tight_layout(); fig.savefig(fig_dir / "feature_distributions.png"); plt.close(fig)

    # ROC curves
    fig, ax = plt.subplots(figsize=(5, 4.2), dpi=150)
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax.plot(fpr, tpr, lw=1.4, label=f"{name} (AUC {test_scores[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the held-out test set")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(fig_dir / "roc_curves.png"); plt.close(fig)

    # Model comparison bars
    names = list(test_scores)
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
    x = np.arange(len(names)); w = .27
    for i, (k, c) in enumerate([("precision", blue), ("recall", orange), ("f1", "#54A24B")]):
        ax.bar(x + (i - 1) * w, [test_scores[n][k] * 100 for n in names], w, label=k.capitalize(), color=c)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right")
    lo = min(min(test_scores[n][k] for k in ("precision", "recall", "f1")) for n in names) * 100
    ax.set_ylim(max(0, lo - 5), 100); ax.set_ylabel("%")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_title("Test-set precision, recall and F1 by model")
    fig.tight_layout(); fig.savefig(fig_dir / "model_comparison.png"); plt.close(fig)

    # Confusion matrix of the chosen model
    s = test_scores[chosen]
    cm = np.array([[s["tn"], s["fp"]], [s["fn"], s["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.4), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Legitimate", "Phishing"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Legitimate", "Phishing"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix: {chosen}", fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "confusion_matrix.png"); plt.close(fig)

    # Permutation importance
    top = importance[:12][::-1]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.barh([t[0].replace("_", " ") for t in top], [t[1] for t in top],
            xerr=[t[2] for t in top], color=blue)
    ax.set_xlabel("Drop in F1 when the feature is shuffled")
    ax.set_title("Permutation importance (gradient boosting)")
    fig.tight_layout(); fig.savefig(fig_dir / "feature_importance.png"); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/PhiUSIIL_Phishing_URL_Dataset.csv"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--models", type=Path, default=Path("models"))
    a = p.parse_args()
    r = run(a.data, a.out, a.models)
    print(json.dumps({k: r[k] for k in ("data", "split", "test", "ranking_by_f1",
                                        "mcnemar_best_vs_second", "latency_ms_per_url")}, indent=2, default=float))
