"""Fit group-cross-fitted QA screeners and regenerate manuscript results."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 42
REPS = 2500
COSTS = [2, 4, 8]
ARITH = ["arith_match_found", "arith_match_rel_error", "arith_match_is_pct_op",
         "arith_match_is_diff_op", "arith_match_is_ratio_op"]
EVIDENCE = ["context_len", "evidence_len", "context_num_count", "unsupported_numeric_answer",
            "question_evidence_overlap", "prediction_evidence_overlap", "zscore_vs_context",
            "log_magnitude_gap", "scale_word_mismatch", "tfidf_pred_context_sim",
            "tfidf_question_context_sim"]
META = ["is_english", "is_bengali", "is_bilingual"]
LENGTH = ["prediction_len", "prediction_word_count"]
STRUCTURE = META + LENGTH + [
    "question_len", "question_num_count", "answer_empty", "answer_too_verbose",
    "too_many_numbers", "computed_answer_requires_verification",
    "prediction_question_overlap", "bengali_char_ratio_prediction",
    "english_char_ratio_prediction", "benford_score", "n_pred_nums",
]
FULL = STRUCTURE + EVIDENCE + ARITH


def load_rows():
    meta = pd.read_csv(HERE / "archive_manifest.csv")
    features = pd.read_csv(HERE / "archive_features.csv.gz")
    return features.merge(meta, on="row_id", validate="many_to_one").set_index("row_id").sort_index()


def forest(leaf, seed, trees=300):
    return RandomForestClassifier(n_estimators=trees, min_samples_leaf=leaf,
                                  class_weight="balanced_subsample", random_state=seed, n_jobs=4)


def threshold_f1(y, s):
    thresholds = np.unique(s)
    decisions = s[:, None] >= thresholds
    f1 = 2 * (y[:, None] * decisions).sum(0) / (y.sum() + decisions.sum(0))
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def calibrator(scores, y):
    if len(np.unique(y)) < 2:
        raise ValueError("Calibration requires both labels")
    return LogisticRegression().fit(scores[:, None], y)


def certify(cal, score):
    # Equal weighting of group means targets the risk under uniform draws of a
    # group and then a row. It is separate from the item-weighted descriptive risk.
    counts = cal.groupby("group").size().to_numpy()
    thresholds = np.arange(1, 11) / 11
    r0, delta = 0.20, 0.05
    slack = np.sqrt(np.log(len(thresholds) / delta) / (2 * len(counts)))
    accepted = []
    diagnostics = []
    for threshold in thresholds:
        passed = score < threshold
        signed = passed * (cal.wrong.to_numpy() - r0)
        by_group = pd.Series(signed, index=cal.index).groupby(cal.group).mean()
        upper = float(by_group.mean() + slack)
        diagnostics.append([float(threshold), int(passed.sum()), upper])
        if passed.any() and upper <= 0:
            accepted.append(float(threshold))
    return max(accepted, default=0.0), diagnostics


def runs(rows, primary, seeds):
    views = {
        "Forest": ("full", FULL),
        "Evidence-only input": ("evidence", FULL),
        "Without arithmetic": ("full", STRUCTURE + EVIDENCE),
        "Without context features": ("full", STRUCTURE + ARITH),
        "Without surface features": ("full", EVIDENCE + ARITH),
        "Answer structure only": ("full", STRUCTURE),
    }
    full = rows.query("mode == 'full'")
    evidence = rows.query("mode == 'evidence'")
    features = {
        "full": full[full.variant.eq("Qwen3-8B")],
        "evidence": evidence[evidence.variant.eq("Qwen3-8B")],
    }
    source = pd.get_dummies(primary.dataset, dtype=float)
    variants = [v for v in full.variant.unique() if v != "Qwen3-8B"]
    pred = {key: np.full(len(primary), np.nan) for key in [
        *views, "Guard", "Answer length only", "Source only", "Language only",
        "Raw forest", "Fold prevalence", *variants, *[f"Forest seed {s}" for s in seeds[1:]]
    ]}
    pred["Cross-generator disagreement"] = primary.cross_generator_disagreement.to_numpy()
    decisions = {k: np.zeros(len(primary), dtype=bool) for k in [
        "Forest", "Guard", "Union", "Risk-certified", *[f"Cost {r}" for r in COSTS]
    ]}
    fold_assignment = np.full(len(primary), -1, dtype=int)
    details = []
    outer = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (outer_train, hold) in enumerate(outer.split(primary, groups=primary.group)):
        outer_rows = primary.iloc[outer_train]
        cal_split = GroupKFold(n_splits=4, shuffle=True, random_state=SEED + fold)
        proper_ix, cal_ix = next(cal_split.split(outer_rows, groups=outer_rows.group))
        proper, cal, test = outer_rows.iloc[proper_ix], outer_rows.iloc[cal_ix], primary.iloc[hold]
        assert not set(proper.group) & set(cal.group)
        assert not (set(proper.group) | set(cal.group)) & set(test.group)
        fold_assignment[hold] = fold
        inner = GroupKFold(n_splits=4, shuffle=True, random_state=SEED + fold)
        fit_x = proper[FULL]
        leaf_ap = {}
        for leaf in (2, 5, 10):
            cv_ap = []
            for fit, val in inner.split(proper, groups=proper.group):
                clf = forest(leaf, SEED)
                clf.fit(fit_x.iloc[fit], proper.wrong.iloc[fit])
                cv_ap.append(average_precision_score(
                    proper.wrong.iloc[val], clf.predict_proba(fit_x.iloc[val])[:, 1]
                ))
            leaf_ap[leaf] = float(np.mean(cv_ap))
        leaf = max(leaf_ap, key=lambda x: (leaf_ap[x], x))
        fold_info = {"fold": fold, "fit_rows": len(proper), "cal_rows": len(cal),
                     "cal_groups": int(cal.group.nunique()), "held_rows": len(test),
                     "held_groups": int(test.group.nunique()), "leaf_ap": leaf_ap, "leaf": leaf}
        for key, (mode, cols) in views.items():
            x = features[mode][cols]
            clf = forest(leaf, seeds[0])
            clf.fit(x.loc[proper.index], proper.wrong)
            raw_cal = clf.predict_proba(x.loc[cal.index])[:, 1]
            raw_test = clf.predict_proba(x.loc[test.index])[:, 1]
            cal_model = calibrator(raw_cal, cal.wrong)
            pred[key][hold] = cal_model.predict_proba(raw_test[:, None])[:, 1]
            if key != "Forest":
                continue
            pred["Raw forest"][hold] = raw_test
            pred["Fold prevalence"][hold] = cal.wrong.mean()
            cut = threshold_f1(cal.wrong.to_numpy(), raw_cal)
            decisions["Forest"][hold] = raw_test >= cut
            fold_info["f1_threshold"] = cut
            risk_cut, grid = certify(cal, raw_cal)
            decisions["Risk-certified"][hold] = raw_test >= risk_cut
            fold_info["risk_threshold"] = risk_cut
            fold_info["risk_grid"] = grid
            for r in COSTS:
                decisions[f"Cost {r}"][hold] = pred[key][hold] >= 1 / r
            for variant in variants:
                alternate = full[full.variant.eq(variant)]
                raw_alternate = clf.predict_proba(alternate.loc[test.index, cols])[:, 1]
                pred[variant][hold] = cal_model.predict_proba(raw_alternate[:, None])[:, 1]
            for seed in seeds[1:]:
                seeded = forest(leaf, seed).fit(x.loc[proper.index], proper.wrong)
                s_cal = seeded.predict_proba(x.loc[cal.index])[:, 1]
                s_test = seeded.predict_proba(x.loc[test.index])[:, 1]
                pred[f"Forest seed {seed}"][hold] = calibrator(s_cal, cal.wrong).predict_proba(
                    s_test[:, None]
                )[:, 1]
        for key, matrix in {
            "Answer length only": primary[LENGTH],
            "Source only": source,
            "Language only": primary[META],
        }.items():
            lr = make_pipeline(StandardScaler(), LogisticRegression())
            lr.fit(matrix.loc[proper.index], proper.wrong)
            pred[key][hold] = lr.predict_proba(matrix.loc[test.index])[:, 1]
        pred["Guard"][hold] = test.guard_count
        decisions["Guard"][hold] = test.guard_count > 0
        decisions["Union"][hold] = decisions["Forest"][hold] | decisions["Guard"][hold]
        details.append(fold_info)
    assert all(np.isfinite(x).all() for x in pred.values())
    return pred, decisions, fold_assignment, details


def rankings(y, score):
    order = np.argsort(score, kind="stable")
    y = np.asarray(y)[order]
    ordered = np.asarray(score)[order]
    starts = np.flatnonzero(np.r_[True, np.diff(ordered) != 0])
    lengths = np.diff(np.r_[starts, len(y)])
    # Expected risk under independent uniform tie breaking at each cutoff.
    expected_errors = np.repeat(np.add.reduceat(y, starts) / lengths, lengths)
    coverage = np.arange(1, len(y) + 1)
    return np.cumsum(expected_errors) / coverage


def rank_metrics(y, score):
    return np.array([
        roc_auc_score(y, score) if len(np.unique(y)) == 2 else float("nan"),
        average_precision_score(y, score), rankings(y, score).mean()
    ])


def operation(y, decision):
    tp = int((y * decision).sum())
    fp = int(decision.sum() - tp)
    fn = int(y.sum() - tp)
    tn = len(y) - tp - fp - fn
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": tp / (tp + fn), "review": (tp + fp) / len(y),
        "residual": fn / (tn + fn) if tn + fn else float("nan"),
    }


def samples(groups):
    members = list(pd.Series(np.arange(len(groups))).groupby(np.asarray(groups)).agg(list))
    rng = np.random.default_rng(20260726)
    for _ in range(REPS):
        draw = rng.integers(0, len(members), len(members))
        yield np.concatenate([members[i] for i in draw])


def interval(values):
    return np.nanquantile(values, [0.025, 0.975], axis=0).T.tolist()


def bootstrap(y, groups, pred, decisions):
    forest_ci, guard_ci, ops_ci, budget_ci = [], [], [], []
    raw_rank_ci, raw_budget_ci = [], []
    op_diffs = {"forest_minus_guard": [], "union_minus_forest": []}
    for ix in samples(groups):
        yy = y[ix]
        if len(np.unique(yy)) < 2:
            continue
        f, g, raw = pred["Forest"][ix], pred["Guard"][ix], pred["Raw forest"][ix]
        fr, gr = rank_metrics(yy, f), rank_metrics(yy, g)
        forest_ci.append(fr)
        raw_rank_ci.append(rank_metrics(yy, raw))
        guard_ci.append(fr - gr)
        op = operation(yy, decisions["Forest"][ix])
        ops_ci.append([op["recall"], op["review"], op["residual"]])
        guard = operation(yy, decisions["Guard"][ix])
        union = operation(yy, decisions["Union"][ix])
        for name, a, b in (("forest_minus_guard", op, guard), ("union_minus_forest", union, op)):
            op_diffs[name].append([a[m] - b[m] for m in ("recall", "review", "residual")])
        k = len(yy) - len(yy) // 2
        guard_risk = rankings(yy, g)[k - 1]
        budget_ci.append(rankings(yy, f)[k - 1] - guard_risk)
        raw_budget_ci.append(rankings(yy, raw)[k - 1] - guard_risk)
    return {"forest_rank": interval(forest_ci), "rank_diff_guard": interval(guard_ci),
            "forest_op": interval(ops_ci), "budget_diff_guard": interval(budget_ci),
            "raw_forest_rank": interval(raw_rank_ci), "raw_budget_diff_guard": interval(raw_budget_ci),
            "policy_diff": {key: interval(values) for key, values in op_diffs.items()},
            "valid_bootstrap_reps": len(forest_ci)}


def calibration(y, scores):
    buckets = np.minimum((scores * 10).astype(int), 9)
    points = []
    for k in np.unique(buckets):
        subset = buckets == k
        points.append([scores[subset].mean(), y[subset].mean(), int(subset.sum())])
    ece = sum(n * abs(p - o) for p, o, n in points) / len(y)
    return {"brier": float(np.mean((scores - y) ** 2)), "ece": ece, "points": points}


def summarize(y, primary, rows, pred, decisions):
    props = {
        "n": len(y), "groups": int(primary.group.nunique()), "wrong": int(y.sum()),
        "risk_rank": {}, "operating": {}, "budget": {}, "calibration": {}, "transfer": {},
        "generator": {}, "sources": {}, "perturbation": {}, "cost": {},
    }
    full = rows.query("mode == 'full'")
    alternate = set(full.variant.unique()) - {"Qwen3-8B"}
    for k, score in pred.items():
        if k in alternate:
            r = full[full.variant.eq(k)].loc[primary.index]
            props["transfer"][k] = [float(r.wrong.mean()), *rank_metrics(r.wrong, score).tolist(),
                                    *rank_metrics(r.wrong, r.guard_count).tolist()]
        elif k != "Fold prevalence":
            props["risk_rank"][k] = rank_metrics(y, score).tolist()
    for k, decision in decisions.items():
        props["operating"][k] = operation(y, decision)
    for k in ("Forest", "Raw forest", "Guard", "Answer length only", "Cross-generator disagreement"):
        for p in (0.25, 0.50, 0.75):
            reviewed = int(p * len(y))
            accepted = len(y) - reviewed
            risk = rankings(y, pred[k])[accepted - 1]
            props["budget"].setdefault(k, {})[p] = [
                reviewed, float(y.sum() - risk * accepted), float(risk)
            ]
    props["budget"]["Random"] = {
        p: [int(p * len(y)), float(int(p * len(y)) * y.mean()), float(y.mean())]
        for p in (0.25, 0.50, 0.75)
    }
    for k in ("Forest", "Raw forest", "Fold prevalence"):
        props["calibration"][k] = calibration(y, pred[k])
    for language, grp in primary.groupby("language"):
        ids = primary.index.get_indexer(grp.index)
        props["perturbation"][language] = {
            "n": len(grp), "wrong": int(grp.wrong.sum()),
            "review": int(decisions["Forest"][ids].sum()),
            "caught": int((decisions["Forest"][ids] * y[ids]).sum()),
            "ap": average_precision_score(y[ids], pred["Forest"][ids]),
        }
    for dataset, grp in primary.groupby("dataset"):
        ids = primary.index.get_indexer(grp.index)
        props["sources"][dataset] = [len(grp), float(grp.numeric_match.mean()),
                                      float(grp.wrong.mean()), *rank_metrics(y[ids], pred["Forest"][ids]).tolist()]
    for variant, r in full.groupby("variant"):
        aligned = r.loc[primary.index]
        props["generator"][variant] = aligned[["exact_match", "token_f1", "numeric_match", "wrong"]].mean().to_dict()
    if {"Vanilla-42", "Vanilla-123"}.issubset(alternate):
        a = full[full.variant.eq("Vanilla-42")].loc[primary.index].wrong.to_numpy()
        b = full[full.variant.eq("Vanilla-123")].loc[primary.index].wrong.to_numpy()
        props["seed_label_flips"] = int((a != b).sum())
        props["paired_generator_diffs"] = {}
        for name in ("Vanilla-42", "Vanilla-123"):
            diff = primary.numeric_match.to_numpy() - full[full.variant.eq(name)].loc[
                primary.index
            ].numeric_match.to_numpy()
            props["paired_generator_diffs"][name] = [float(diff.mean()), interval(
                [diff[ix].mean() for ix in samples(primary.group)]
            )]
    for r in COSTS:
        props["cost"][r] = {
            k: float((d.sum() + r * (y * ~d).sum()) / len(y))
            for k, d in {"Calibrated cost policy": decisions[f"Cost {r}"],
                         "Forest F1": decisions["Forest"], "Guard": decisions["Guard"],
                         "Review all": np.ones(len(y), dtype=bool),
                         "Review none": np.zeros(len(y), dtype=bool)}.items()
        }
    alt_y = primary.strict_wrong.to_numpy()
    props["label_sensitivity"] = {
        "disagreements": int(np.count_nonzero(y != alt_y)), "wrong": int(alt_y.sum()),
        "forest_rank": rank_metrics(alt_y, pred["Forest"]).tolist(),
        "guard_rank": rank_metrics(alt_y, pred["Guard"]).tolist(),
        "forest_op": operation(alt_y, decisions["Forest"]),
    }
    return props


def chart(out, y, pred, props):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.45), layout="constrained")
    colors = {"Forest": "#0c696a", "Guard": "#ae6223", "Answer length only": "#585589",
              "Raw forest": "#ae6223", "Fold prevalence": "#585589"}
    coverage = np.arange(1, len(y) + 1) / len(y)
    for key, label, color in (("Forest", "Calibrated forest", colors["Forest"]),
                              ("Guard", "Guard count", colors["Guard"]),
                              ("Raw forest", "Raw forest", "#20578a")):
        ax1.plot(coverage, rankings(y, pred[key]), label=label, color=color, lw=1.6)
    ax1.axhline(y.mean(), ls="--", lw=1, color="#62686d", label="Random review")
    ax1.set(xlim=(0, 1), ylim=(0, 1), xlabel="Coverage", ylabel="Disagreement among passed answers",
            title="Risk and coverage")
    ax1.legend(fontsize=8, loc="best", frameon=False)
    ax2.plot([0, 1], [0, 1], ls="--", color="#62686d", lw=1)
    for key, label in (("Forest", "Calibrated forest"), ("Raw forest", "Raw forest"),
                       ("Fold prevalence", "Fold prevalence")):
        pts = np.asarray(props["calibration"][key]["points"])
        ax2.plot(pts[:, 0], pts[:, 1], marker="o", markersize=3, color=colors[key], label=label)
    ax2.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
            ylabel="Observed disagreement rate", title="Reliability in equal-width bins")
    ax2.legend(fontsize=8, loc="upper left", frameon=False)
    fig.savefig(out, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    rows = load_rows()
    primary = rows.query("variant == 'Qwen3-8B' and mode == 'full'")
    pred, decisions, assignment, folds = runs(rows, primary, [42, 11, 23, 101, 123])
    y = primary.wrong.to_numpy()
    props = summarize(y, primary, rows, pred, decisions)
    props["bootstrap"] = bootstrap(y, primary.group, pred, decisions)
    props["folds"] = folds
    subset = ~primary.group_in_train_pool.to_numpy()
    props["disjoint_subset"] = {
        "n": int(subset.sum()), "groups": int(primary.loc[subset, "group"].nunique()),
        "wrong": int(y[subset].sum()), "forest_rank": rank_metrics(y[subset], pred["Forest"][subset]).tolist(),
        "guard_rank": rank_metrics(y[subset], pred["Guard"][subset]).tolist(),
        "forest_op": operation(y[subset], decisions["Forest"][subset]),
    }
    clean = primary.loc[subset]
    clean_scores, clean_decisions, clean_folds, clean_details = runs(rows, clean, [42])
    props["disjoint_subset_refit"] = {
        "forest_rank": rank_metrics(clean.wrong, clean_scores["Forest"]).tolist(),
        "forest_op": operation(clean.wrong.to_numpy(), clean_decisions["Forest"]),
        "folds": clean_details,
    }
    out = primary[["dataset", "language", "group", "wrong", "strict_wrong"]].copy()
    clean_output = pd.DataFrame(
        {"fold": clean_folds, "score_forest": clean_scores["Forest"],
         "review_forest": clean_decisions["Forest"].astype(int)}, index=clean.index
    )
    clean_output.to_csv(HERE / "disjoint_refit_predictions.csv")
    out["fold"] = assignment
    for key, value in pred.items():
        out[f"score_{key}"] = value
    for key, value in decisions.items():
        out[f"review_{key}"] = value.astype(int)
    out.to_csv(HERE / "review_predictions.csv")
    # JSON represents undefined conditional error by null for zero coverage.
    (HERE / "review_results.json").write_text(
        json.dumps(props, indent=2).replace("NaN", "null") + "\n", encoding="utf-8"
    )
    chart(HERE / "risk_coverage_calibration.pdf", y, pred, props)
    print(json.dumps({k: v for k, v in props.items() if k != "folds"}, indent=2))


if __name__ == "__main__":
    main()
