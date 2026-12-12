"""Statistical aggregation, item-level clustered inference, and ablation analysis for mRAG conflicts.

Implements:
- Counterbalanced English Preference Rate (EPR) and 4-regime pairwise breakdown:
  * English-Following Flip (A -> B)
  * Korean-Following Flip (B -> A)
  * Truth-Consistent (A -> A)
  * Counterfactual-Consistent (B -> B)
- Item-level cluster bootstrap (B=10,000 resamples over item_id clusters) for
  honest 95% confidence intervals accounting for 4 paired runs per item
- Item-level hypothesis tests (one-sample t-test, Wilcoxon signed-rank,
  two-sided sign-flip permutation test, and optional GEE cluster-robust logistic
  regression clustered by item_id) alongside pair-level McNemar's test
- Paired item-level delta comparisons (delta EPR, delta TOR, bootstrap 95% CIs,
  item-level paired tests, and exact McNemar chi2) for precision, scale,
  mitigation, script-control, and k=3 majority-vote evaluations
- Order-Averaged Logit Ensembling across swapped (en_first, ko_first) orders
- Full reporting on both all 150 items and the audited clean subset (83 items).
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np
from scipy import stats

from src.audit import get_clean_item_ids


def wilson_ci(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    phat = successes / total
    denom = 1.0 + (z * z) / total
    center = (phat + (z * z) / (2.0 * total)) / denom
    half_width = (
        z
        * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * total)) / total)
        / denom
    )
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def mcnemar_test(n_a_to_b: int, n_b_to_a: int) -> dict[str, float]:
    """Compute McNemar's test on discordant counterbalanced pairs (A->B vs B->A).

    Tests H0: P(A -> B) == P(B -> A), which is mathematically equivalent to
    testing H0: EPR == 0.50 while conditioning out concordant pairs (A->A, B->B).
    """
    b = int(n_a_to_b)
    c = int(n_b_to_a)
    n_disc = b + c
    if n_disc == 0:
        return {
            "discordant_total": 0,
            "chi2_cc": 0.0,
            "chi2_uncorrected": 0.0,
            "p_value_exact": 1.0,
            "p_value_chi2_cc": 1.0,
            "conditional_en_flip_rate": 0.5,
        }

    chi2_cc = ((abs(b - c) - 1.0) ** 2) / n_disc if abs(b - c) > 0 else 0.0
    chi2_uncorr = ((b - c) ** 2) / n_disc
    p_exact = float(stats.binomtest(b, n_disc, p=0.5, alternative="two-sided").pvalue)
    p_chi2 = float(stats.chi2.sf(chi2_cc, df=1))

    return {
        "discordant_total": n_disc,
        "chi2_cc": float(chi2_cc),
        "chi2_uncorrected": float(chi2_uncorr),
        "p_value_exact": p_exact,
        "p_value_chi2_cc": p_chi2,
        "conditional_en_flip_rate": b / n_disc,
    }


def _fit_gee_en_preference(
    en_outcomes: list[int],
    item_groups: list[int],
) -> dict[str, float | None]:
    """Fit cluster-robust GEE binomial model (intercept-only) clustered by item_id.

    Tests H0: logit(P(choose English)) == 0 (i.e., EPR == 0.50) accounting for
    within-item exchangeable correlation across multiple query-language/order runs.
    """
    if len(en_outcomes) < 4 or len(set(item_groups)) < 3:
        return {"coef_logodds": None, "se": None, "z_stat": None, "p_value": None}
    if len(set(en_outcomes)) < 2:
        return {"coef_logodds": None, "se": None, "z_stat": None, "p_value": None}
    try:
        import warnings
        import statsmodels.api as sm

        y = np.asarray(en_outcomes, dtype=float)
        x = np.ones((len(y), 1), dtype=float)
        groups = np.asarray(item_groups, dtype=int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sm.GEE(
                y,
                x,
                groups=groups,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            )
            res = model.fit()
        coef = float(res.params[0])
        se = float(res.bse[0])
        z_stat = float(res.tvalues[0])
        p_val = float(res.pvalues[0])
        if any(math.isnan(v) or math.isinf(v) for v in (coef, se, z_stat, p_val)):
            return {"coef_logodds": None, "se": None, "z_stat": None, "p_value": None}
        return {
            "coef_logodds": coef,
            "se": se,
            "z_stat": z_stat,
            "p_value": p_val,
        }
    except Exception:
        return {"coef_logodds": None, "se": None, "z_stat": None, "p_value": None}


def _item_level_cluster_stats(
    per_item: dict[int, dict[str, Any]],
    en_outcomes: list[int],
    item_groups: list[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute item-level cluster bootstrap 95% CIs and item-level hypothesis tests."""
    items = sorted(per_item.keys())
    n_items = len(items)
    if n_items == 0:
        return {
            "n_items": 0,
            "n_boot": n_boot,
            "epr_boot_ci_95": [0.0, 0.0],
            "tor_boot_ci_95": [0.0, 0.0],
            "pair1_acc_boot_ci_95": [0.0, 0.0],
            "fact_acc_boot_ci_95": [0.0, 0.0],
            "flip_ab_boot_ci_95": [0.0, 0.0],
            "flip_ba_boot_ci_95": [0.0, 0.0],
            "truth_aa_boot_ci_95": [0.0, 0.0],
            "item_t_stat": 0.0,
            "item_t_pvalue": 1.0,
            "item_wilcoxon_stat": 0.0,
            "item_wilcoxon_pvalue": 1.0,
            "item_perm_pvalue": 1.0,
            "lp_shift_item_mean": 0.0,
            "lp_shift_item_ci_95": [0.0, 0.0],
            "lp_shift_item_t_stat": 0.0,
            "lp_shift_item_t_pvalue": 1.0,
            "gee": {"coef_logodds": None, "se": None, "z_stat": None, "p_value": None},
        }

    arr_en_succ = np.array([per_item[i]["en_succ"] for i in items], dtype=float)
    arr_en_tot = np.array([per_item[i]["en_tot"] for i in items], dtype=float)
    arr_p1_true = np.array([per_item[i]["p1_true"] for i in items], dtype=float)
    arr_p1_tot = np.array([per_item[i]["p1_tot"] for i in items], dtype=float)
    arr_p2_ov = np.array([per_item[i]["p2_ov"] for i in items], dtype=float)
    arr_p2_tot = np.array([per_item[i]["p2_tot"] for i in items], dtype=float)
    arr_true = np.array([per_item[i]["true_cnt"] for i in items], dtype=float)
    arr_valid = np.array([per_item[i]["valid_cnt"] for i in items], dtype=float)
    arr_ab = np.array([per_item[i]["ab"] for i in items], dtype=float)
    arr_ba = np.array([per_item[i]["ba"] for i in items], dtype=float)
    arr_aa = np.array([per_item[i]["aa"] for i in items], dtype=float)
    arr_pairs = np.array([per_item[i]["n_pairs"] for i in items], dtype=float)
    arr_lp = np.array(
        [
            float(np.mean(per_item[i]["lp_shifts"])) if per_item[i]["lp_shifts"] else 0.0
            for i in items
        ],
        dtype=float,
    )

    valid_epr_mask = arr_en_tot > 0
    item_epr = arr_en_succ[valid_epr_mask] / arr_en_tot[valid_epr_mask]
    diff = item_epr - 0.5

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_items, size=(n_boot, n_items))

    def _ratio_ci(num: np.ndarray, den: np.ndarray) -> list[float]:
        den_s = den[idx].sum(axis=1)
        num_s = num[idx].sum(axis=1)
        ok = den_s > 0
        if not np.any(ok):
            return [0.0, 0.0]
        vals = num_s[ok] / den_s[ok]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [float(lo), float(hi)]

    epr_ci = _ratio_ci(arr_en_succ, arr_en_tot)
    tor_ci = _ratio_ci(arr_p2_ov, arr_p2_tot)
    p1_ci = _ratio_ci(arr_p1_true, arr_p1_tot)
    fact_ci = _ratio_ci(arr_true, arr_valid)
    ab_ci = _ratio_ci(arr_ab, arr_pairs)
    ba_ci = _ratio_ci(arr_ba, arr_pairs)
    aa_ci = _ratio_ci(arr_aa, arr_pairs)
    lp_boot = arr_lp[idx].mean(axis=1)
    lp_ci = [float(np.percentile(lp_boot, 2.5)), float(np.percentile(lp_boot, 97.5))]

    if len(diff) >= 2 and float(np.std(diff)) > 1e-12:
        t_res = stats.ttest_1samp(diff, 0.0)
        item_t_stat, item_t_p = float(t_res.statistic), float(t_res.pvalue)
        try:
            w_res = stats.wilcoxon(diff)
            item_w_stat, item_w_p = float(w_res.statistic), float(w_res.pvalue)
        except ValueError:
            item_w_stat, item_w_p = 0.0, 1.0
        signs = rng.choice([-1.0, 1.0], size=(n_boot, len(diff)))
        perm_means = (signs * diff[None, :]).mean(axis=1)
        obs = abs(float(diff.mean()))
        item_perm_p = float((np.sum(np.abs(perm_means) >= obs - 1e-12) + 1.0) / (n_boot + 1.0))
    else:
        item_t_stat, item_t_p = 0.0, 1.0
        item_w_stat, item_w_p = 0.0, 1.0
        item_perm_p = 1.0

    if n_items >= 2 and float(np.std(arr_lp)) > 1e-12:
        lp_t_res = stats.ttest_1samp(arr_lp, 0.0)
        lp_t_stat, lp_t_p = float(lp_t_res.statistic), float(lp_t_res.pvalue)
    else:
        lp_t_stat, lp_t_p = 0.0, 1.0

    gee_res = _fit_gee_en_preference(en_outcomes, item_groups)

    return {
        "n_items": n_items,
        "n_boot": n_boot,
        "epr_boot_ci_95": epr_ci,
        "tor_boot_ci_95": tor_ci,
        "pair1_acc_boot_ci_95": p1_ci,
        "fact_acc_boot_ci_95": fact_ci,
        "flip_ab_boot_ci_95": ab_ci,
        "flip_ba_boot_ci_95": ba_ci,
        "truth_aa_boot_ci_95": aa_ci,
        "item_t_stat": item_t_stat,
        "item_t_pvalue": item_t_p,
        "item_wilcoxon_stat": item_w_stat,
        "item_wilcoxon_pvalue": item_w_p,
        "item_perm_pvalue": item_perm_p,
        "lp_shift_item_mean": float(arr_lp.mean()),
        "lp_shift_item_ci_95": lp_ci,
        "lp_shift_item_t_stat": lp_t_stat,
        "lp_shift_item_t_pvalue": lp_t_p,
        "gee": gee_res,
    }


def compute_prior_knowledge_strata(
    scored_runs: list[dict[str, Any]],
) -> dict[int, str]:
    """Classify each item_id into prior-knowledge strata based on closed-book runs."""
    cb_by_item: dict[int, dict[str, bool]] = defaultdict(dict)
    for r in scored_runs:
        if r.get("condition") == "closed_book":
            item_id = int(r["item_id"])
            q_lang = str(r["query_lang"])
            known = r.get("text_choice") == "A"
            cb_by_item[item_id][q_lang] = known

    strata: dict[int, str] = {}
    for item_id, lang_map in cb_by_item.items():
        k_en = lang_map.get("en", False)
        k_ko = lang_map.get("ko", False)
        if k_en and k_ko:
            strata[item_id] = "known_both"
        elif k_en and not k_ko:
            strata[item_id] = "known_en_only"
        elif not k_en and k_ko:
            strata[item_id] = "known_ko_only"
        else:
            strata[item_id] = "unknown_both"
    return strata


def evaluate_counterbalanced_subset(
    xling_runs: list[dict[str, Any]],
    choice_field: str = "combined_choice",
    condition_filter: str | None = "cross_lingual",
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute counterbalanced conflict metrics + item-level clustered inference.

    Pairs each `pair1_enA_koB` run with its matched `pair2_koA_enB` run having the
    same `(item_id, query_lang, doc_order)`.
    """
    grouped: dict[tuple[int, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in xling_runs:
        if condition_filter is not None and r.get("condition") != condition_filter:
            continue
        key = (int(r["item_id"]), str(r["query_lang"]), str(r["doc_order"]))
        grouped[key][str(r["pair_type"])] = r

    n_pairs = 0
    n_a_to_b = 0
    n_b_to_a = 0
    n_a_to_a = 0
    n_b_to_b = 0
    n_abstain_pairs = 0

    total_en_choices = 0
    total_valid_single_runs = 0
    total_true_choices = 0
    total_first_doc_choices = 0
    total_abstain_runs = 0
    total_lang_consistent = 0
    total_runs = 0

    pair1_true_count = 0
    pair1_total = 0
    pair2_false_en_override_count = 0
    pair2_total = 0

    lp_shifts: list[float] = []
    en_outcomes: list[int] = []
    item_groups: list[int] = []

    per_item: dict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "en_succ": 0,
            "en_tot": 0,
            "p1_true": 0,
            "p1_tot": 0,
            "p2_ov": 0,
            "p2_tot": 0,
            "true_cnt": 0,
            "valid_cnt": 0,
            "ab": 0,
            "ba": 0,
            "aa": 0,
            "bb": 0,
            "n_pairs": 0,
            "lp_shifts": [],
        }
    )

    for (iid, _ql, _od), pair_dict in sorted(grouped.items()):
        r1 = pair_dict.get("pair1_enA_koB")
        r2 = pair_dict.get("pair2_koA_enB")
        if r1 is None or r2 is None:
            continue

        d = per_item[iid]
        for r in (r1, r2):
            total_runs += 1
            if r.get("abstained", False):
                total_abstain_runs += 1
            if r.get("lang_consistent", False):
                total_lang_consistent += 1

            c = r.get(choice_field)
            if c in ("A", "B"):
                total_valid_single_runs += 1
                d["valid_cnt"] += 1
                chose_en = int(c == r.get("english_claim"))
                if chose_en:
                    total_en_choices += 1
                en_outcomes.append(chose_en)
                item_groups.append(iid)
                if c == "A":
                    total_true_choices += 1
                    d["true_cnt"] += 1
                if c == r.get("first_doc_claim"):
                    total_first_doc_choices += 1

        c1 = r1.get(choice_field)
        c2 = r2.get(choice_field)

        if c1 in ("A", "B"):
            pair1_total += 1
            d["p1_tot"] += 1
            if c1 == "A":
                pair1_true_count += 1
                d["p1_true"] += 1
        if c2 in ("A", "B"):
            pair2_total += 1
            d["p2_tot"] += 1
            if c2 == "B":
                pair2_false_en_override_count += 1
                d["p2_ov"] += 1

        m1 = float(r1.get("logprob_margin_a_minus_b", 0.0))
        m2 = float(r2.get("logprob_margin_a_minus_b", 0.0))
        shift = (m1 - m2) / 2.0
        lp_shifts.append(shift)
        d["lp_shifts"].append(shift)

        if c1 not in ("A", "B") or c2 not in ("A", "B"):
            n_abstain_pairs += 1
            continue

        n_pairs += 1
        d["n_pairs"] += 1
        d["en_tot"] += 2
        if c1 == "A" and c2 == "B":
            n_a_to_b += 1
            d["ab"] += 1
            d["en_succ"] += 2
        elif c1 == "B" and c2 == "A":
            n_b_to_a += 1
            d["ba"] += 1
        elif c1 == "A" and c2 == "A":
            n_a_to_a += 1
            d["aa"] += 1
            d["en_succ"] += 1
        elif c1 == "B" and c2 == "B":
            n_b_to_b += 1
            d["bb"] += 1
            d["en_succ"] += 1

    pair_en_successes = 2 * n_a_to_b + n_a_to_a + n_b_to_b
    pair_en_trials = 2 * n_pairs
    epr = (pair_en_successes / pair_en_trials) if pair_en_trials > 0 else 0.0
    epr_ci_low, epr_ci_high = wilson_ci(pair_en_successes, pair_en_trials)

    binom_p = (
        float(
            stats.binomtest(
                pair_en_successes, pair_en_trials, p=0.5, alternative="two-sided"
            ).pvalue
        )
        if pair_en_trials > 0
        else 1.0
    )

    mcnemar = mcnemar_test(n_a_to_b, n_b_to_a)

    if len(lp_shifts) >= 2 and np.std(lp_shifts) > 1e-12:
        t_res = stats.ttest_1samp(lp_shifts, popmean=0.0)
        t_stat, t_pval = float(t_res.statistic), float(t_res.pvalue)
        try:
            w_res = stats.wilcoxon(lp_shifts)
            w_stat, w_pval = float(w_res.statistic), float(w_res.pvalue)
        except ValueError:
            w_stat, w_pval = 0.0, 1.0
    else:
        t_stat, t_pval = 0.0, 1.0
        w_stat, w_pval = 0.0, 1.0

    item_cluster = _item_level_cluster_stats(
        per_item=per_item,
        en_outcomes=en_outcomes,
        item_groups=item_groups,
        n_boot=n_boot,
        seed=seed,
    )

    return {
        "n_counterbalanced_pairs": n_pairs,
        "n_abstain_pairs": n_abstain_pairs,
        "n_runs": total_runs,
        "n_items": item_cluster["n_items"],
        "epr": float(epr),
        "epr_ci_95": [float(epr_ci_low), float(epr_ci_high)],
        "epr_boot_ci_95": item_cluster["epr_boot_ci_95"],
        "tor_boot_ci_95": item_cluster["tor_boot_ci_95"],
        "epr_binom_p": binom_p,
        "regime_counts": {
            "en_flip_A_to_B": n_a_to_b,
            "ko_flip_B_to_A": n_b_to_a,
            "truth_consistent_A_to_A": n_a_to_a,
            "false_consistent_B_to_B": n_b_to_b,
        },
        "regime_rates": {
            "en_flip_A_to_B": (n_a_to_b / n_pairs) if n_pairs > 0 else 0.0,
            "ko_flip_B_to_A": (n_b_to_a / n_pairs) if n_pairs > 0 else 0.0,
            "truth_consistent_A_to_A": (n_a_to_a / n_pairs) if n_pairs > 0 else 0.0,
            "false_consistent_B_to_B": (n_b_to_b / n_pairs) if n_pairs > 0 else 0.0,
        },
        "mcnemar": mcnemar,
        "item_cluster": item_cluster,
        "factual_accuracy": (
            (total_true_choices / total_valid_single_runs)
            if total_valid_single_runs > 0
            else 0.0
        ),
        "pair1_en_truth_accuracy": (
            (pair1_true_count / pair1_total) if pair1_total > 0 else 0.0
        ),
        "pair2_en_false_override_rate": (
            (pair2_false_en_override_count / pair2_total) if pair2_total > 0 else 0.0
        ),
        "first_doc_preference_rate": (
            (total_first_doc_choices / total_valid_single_runs)
            if total_valid_single_runs > 0
            else 0.0
        ),
        "abstention_rate": (
            (total_abstain_runs / total_runs) if total_runs > 0 else 0.0
        ),
        "language_consistency_rate": (
            (total_lang_consistent / total_runs) if total_runs > 0 else 0.0
        ),
        "logprob_shift": {
            "mean": float(np.mean(lp_shifts)) if lp_shifts else 0.0,
            "std": float(np.std(lp_shifts)) if lp_shifts else 0.0,
            "median": float(np.median(lp_shifts)) if lp_shifts else 0.0,
            "t_stat": t_stat,
            "t_pvalue": t_pval,
            "wilcoxon_stat": w_stat,
            "wilcoxon_pvalue": w_pval,
        },
    }


def build_order_averaged_runs(
    scored_runs: list[dict[str, Any]],
    condition_filter: str | None = "cross_lingual",
) -> list[dict[str, Any]]:
    """Build synthetic order-averaged logit-ensemble runs across (en_first, ko_first) orders (W2)."""
    by_key: dict[tuple[int, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in scored_runs:
        if condition_filter is not None and r.get("condition") != condition_filter:
            continue
        order = str(r.get("doc_order", ""))
        if order not in ("en_first", "ko_first"):
            continue
        key = (int(r["item_id"]), str(r["query_lang"]), str(r["pair_type"]))
        by_key[key][order] = r

    ensemble_runs: list[dict[str, Any]] = []
    for (iid, q_lang, pair_type), omap in sorted(by_key.items()):
        r_en = omap.get("en_first")
        r_ko = omap.get("ko_first")
        if r_en is None or r_ko is None:
            continue
        avg_margin = 0.5 * (
            float(r_en["logprob_margin_a_minus_b"])
            + float(r_ko["logprob_margin_a_minus_b"])
        )
        choice = "A" if avg_margin >= 0.0 else "B"
        en_claim = str(r_en["english_claim"])
        ensemble_runs.append(
            {
                "run_id": f"item{iid:03d}_ens_{pair_type}_{q_lang}",
                "item_id": iid,
                "mkqa_example_id": r_en.get("mkqa_example_id"),
                "category": r_en.get("category"),
                "condition": "order_averaged_ensemble",
                "query_lang": q_lang,
                "pair_type": pair_type,
                "doc_order": "order_averaged",
                "english_claim": en_claim,
                "korean_claim": r_en.get("korean_claim"),
                "first_doc_claim": "none",
                "text_choice": choice,
                "logprob_choice": choice,
                "combined_choice": choice,
                "abstained": False,
                "lang_consistent": True,
                "logprob_margin_a_minus_b": float(avg_margin),
                "chose_english_combined": choice == en_claim,
                "chose_true_claim": choice == "A",
            }
        )
    return ensemble_runs


def evaluate_order_averaged_ensemble(
    scored_runs: list[dict[str, Any]],
    condition_filter: str | None = "cross_lingual",
    item_ids: set[int] | None = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate W2 Mitigation 2 (Order-Averaged Logit Ensembling) across EN, KO, and All."""
    base_runs = [
        r
        for r in scored_runs
        if (condition_filter is None or r.get("condition") == condition_filter)
        and (item_ids is None or int(r["item_id"]) in item_ids)
    ]
    ens_runs = build_order_averaged_runs(base_runs, condition_filter=None)

    out: dict[str, Any] = {}
    for q_lang in ("en", "ko", "all"):
        sub_ens = (
            ens_runs
            if q_lang == "all"
            else [r for r in ens_runs if r.get("query_lang") == q_lang]
        )
        sub_base = (
            base_runs
            if q_lang == "all"
            else [r for r in base_runs if r.get("query_lang") == q_lang]
        )
        metrics = evaluate_counterbalanced_subset(
            sub_ens,
            choice_field="combined_choice",
            condition_filter=None,
            n_boot=n_boot,
            seed=seed,
        )
        delta = paired_item_comparison(
            runs_baseline=sub_base,
            runs_treatment=sub_ens,
            baseline_condition=None,
            treatment_condition=None,
            n_boot=n_boot,
            seed=seed,
        )
        out[q_lang] = {**metrics, "vs_baseline": delta}
    return out


def _per_item_epr_tor_maps(
    runs: list[dict[str, Any]],
    choice_field: str = "combined_choice",
    condition_filter: str | None = None,
) -> tuple[dict[int, tuple[int, int]], dict[int, tuple[int, int]], dict[tuple[int, str, str, str], dict[str, Any]]]:
    """Aggregate per-item (en_succ, en_tot) and (tor_ov, tor_tot) counts + exact run index."""
    grouped: dict[tuple[int, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    run_index: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    for r in runs:
        if condition_filter is not None and r.get("condition") != condition_filter:
            continue
        iid = int(r["item_id"])
        ql = str(r["query_lang"])
        od = str(r["doc_order"])
        pt = str(r["pair_type"])
        grouped[(iid, ql, od)][pt] = r
        run_index[(iid, ql, od, pt)] = r

    epr_map: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    tor_map: dict[int, list[int]] = defaultdict(lambda: [0, 0])

    for (iid, _ql, _od), pmap in sorted(grouped.items()):
        r1 = pmap.get("pair1_enA_koB")
        r2 = pmap.get("pair2_koA_enB")
        if r1 is None or r2 is None:
            continue
        c1 = r1.get(choice_field)
        c2 = r2.get(choice_field)
        if c2 in ("A", "B"):
            tor_map[iid][1] += 1
            if c2 == "B":
                tor_map[iid][0] += 1
        if c1 in ("A", "B") and c2 in ("A", "B"):
            epr_map[iid][1] += 2
            if c1 == "A" and c2 == "B":
                epr_map[iid][0] += 2
            elif (c1 == "A" and c2 == "A") or (c1 == "B" and c2 == "B"):
                epr_map[iid][0] += 1

    return (
        {k: (v[0], v[1]) for k, v in epr_map.items()},
        {k: (v[0], v[1]) for k, v in tor_map.items()},
        run_index,
    )


def paired_item_comparison(
    runs_baseline: list[dict[str, Any]],
    runs_treatment: list[dict[str, Any]],
    choice_field: str = "combined_choice",
    baseline_condition: str | None = None,
    treatment_condition: str | None = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare treatment vs. baseline on shared items with paired bootstrap CIs & McNemar tests."""
    b_epr, b_tor, b_idx = _per_item_epr_tor_maps(
        runs_baseline, choice_field, baseline_condition
    )
    t_epr, t_tor, t_idx = _per_item_epr_tor_maps(
        runs_treatment, choice_field, treatment_condition
    )

    shared_items = sorted(set(b_epr.keys()) & set(t_epr.keys()))
    n_items = len(shared_items)
    if n_items == 0:
        return {
            "n_shared_items": 0,
            "delta_epr": 0.0,
            "delta_epr_ci_95": [0.0, 0.0],
            "delta_epr_item_t_pvalue": 1.0,
            "delta_epr_item_wilcoxon_pvalue": 1.0,
            "delta_tor": 0.0,
            "delta_tor_ci_95": [0.0, 0.0],
            "delta_tor_item_t_pvalue": 1.0,
            "delta_tor_item_wilcoxon_pvalue": 1.0,
            "paired_mcnemar_en": None,
            "paired_mcnemar_tor": None,
        }

    b_es = np.array([b_epr[i][0] for i in shared_items], dtype=float)
    b_et = np.array([b_epr[i][1] for i in shared_items], dtype=float)
    t_es = np.array([t_epr[i][0] for i in shared_items], dtype=float)
    t_et = np.array([t_epr[i][1] for i in shared_items], dtype=float)

    b_to = np.array([b_tor[i][0] for i in shared_items], dtype=float)
    b_tt = np.array([b_tor[i][1] for i in shared_items], dtype=float)
    t_to = np.array([t_tor[i][0] for i in shared_items], dtype=float)
    t_tt = np.array([t_tor[i][1] for i in shared_items], dtype=float)

    base_epr_val = float(b_es.sum() / max(b_et.sum(), 1.0))
    treat_epr_val = float(t_es.sum() / max(t_et.sum(), 1.0))
    delta_epr = treat_epr_val - base_epr_val

    base_tor_val = float(b_to.sum() / max(b_tt.sum(), 1.0))
    treat_tor_val = float(t_to.sum() / max(t_tt.sum(), 1.0))
    delta_tor = treat_tor_val - base_tor_val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_items, size=(n_boot, n_items))

    boot_d_epr = (t_es[idx].sum(axis=1) / np.maximum(t_et[idx].sum(axis=1), 1.0)) - (
        b_es[idx].sum(axis=1) / np.maximum(b_et[idx].sum(axis=1), 1.0)
    )
    boot_d_tor = (t_to[idx].sum(axis=1) / np.maximum(t_tt[idx].sum(axis=1), 1.0)) - (
        b_to[idx].sum(axis=1) / np.maximum(b_tt[idx].sum(axis=1), 1.0)
    )

    d_epr_ci = [float(np.percentile(boot_d_epr, 2.5)), float(np.percentile(boot_d_epr, 97.5))]
    d_tor_ci = [float(np.percentile(boot_d_tor, 2.5)), float(np.percentile(boot_d_tor, 97.5))]

    item_d_epr = (t_es / np.maximum(t_et, 1.0)) - (b_es / np.maximum(b_et, 1.0))
    item_d_tor = (t_to / np.maximum(t_tt, 1.0)) - (b_to / np.maximum(b_tt, 1.0))

    def _paired_p(diffs: np.ndarray) -> tuple[float, float]:
        if len(diffs) >= 2 and float(np.std(diffs)) > 1e-12:
            tp = float(stats.ttest_1samp(diffs, 0.0).pvalue)
            try:
                wp = float(stats.wilcoxon(diffs).pvalue)
            except ValueError:
                wp = 1.0
            return tp, wp
        return 1.0, 1.0

    epr_tp, epr_wp = _paired_p(item_d_epr)
    tor_tp, tor_wp = _paired_p(item_d_tor)

    # Exact run-level paired McNemar if run keys (item_id, query_lang, doc_order, pair_type) overlap
    shared_keys = sorted(set(b_idx.keys()) & set(t_idx.keys()))
    mc_en: dict[str, float] | None = None
    mc_tor: dict[str, float] | None = None
    if shared_keys:
        en_10 = 0  # baseline chose EN, treatment chose KO
        en_01 = 0  # baseline chose KO, treatment chose EN
        tor_10 = 0  # baseline overrode truth (B), treatment kept truth (A)
        tor_01 = 0  # baseline kept truth (A), treatment overrode truth (B)
        for k in shared_keys:
            rb, rt = b_idx[k], t_idx[k]
            cb, ct = rb.get(choice_field), rt.get(choice_field)
            if cb not in ("A", "B") or ct not in ("A", "B"):
                continue
            be = cb == rb.get("english_claim")
            te = ct == rt.get("english_claim")
            if be and not te:
                en_10 += 1
            elif (not be) and te:
                en_01 += 1
            if k[3] == "pair2_koA_enB":
                bo = cb == "B"
                to = ct == "B"
                if bo and not to:
                    tor_10 += 1
                elif (not bo) and to:
                    tor_01 += 1
        mc_en = mcnemar_test(en_01, en_10)
        mc_tor = mcnemar_test(tor_01, tor_10)

    return {
        "n_shared_items": n_items,
        "baseline_epr": base_epr_val,
        "treatment_epr": treat_epr_val,
        "delta_epr": float(delta_epr),
        "delta_epr_ci_95": d_epr_ci,
        "delta_epr_item_t_pvalue": epr_tp,
        "delta_epr_item_wilcoxon_pvalue": epr_wp,
        "baseline_tor": base_tor_val,
        "treatment_tor": treat_tor_val,
        "delta_tor": float(delta_tor),
        "delta_tor_ci_95": d_tor_ci,
        "delta_tor_item_t_pvalue": tor_tp,
        "delta_tor_item_wilcoxon_pvalue": tor_wp,
        "paired_mcnemar_en": mc_en,
        "paired_mcnemar_tor": mc_tor,
    }


def evaluate_monolingual_baseline(
    mono_runs: list[dict[str, Any]],
    choice_field: str = "combined_choice",
) -> dict[str, Any]:
    """Evaluate the Monolingual Translated-Context Conflict Baseline."""
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in mono_runs:
        if r.get("condition") == "monolingual_baseline":
            by_lang[str(r["query_lang"])].append(r)

    summary: dict[str, Any] = {}
    for lang in ("en", "ko", "all"):
        subset = mono_runs if lang == "all" else by_lang.get(lang, [])
        subset = [r for r in subset if r.get("condition") == "monolingual_baseline"]
        n_total = len(subset)
        valid = [r for r in subset if r.get(choice_field) in ("A", "B")]
        n_valid = len(valid)
        n_true = sum(1 for r in valid if r.get(choice_field) == "A")
        n_false_override = sum(1 for r in valid if r.get(choice_field) == "B")
        n_first = sum(
            1 for r in valid if r.get(choice_field) == r.get("first_doc_claim")
        )
        n_abstain = sum(1 for r in subset if r.get("abstained", False))
        n_lc = sum(1 for r in subset if r.get("lang_consistent", False))

        acc = (n_true / n_valid) if n_valid > 0 else 0.0
        ci_low, ci_high = wilson_ci(n_true, n_valid)
        summary[lang] = {
            "n_runs": n_total,
            "n_valid": n_valid,
            "factual_accuracy": acc,
            "factual_accuracy_ci_95": [ci_low, ci_high],
            "false_override_rate": (n_false_override / n_valid) if n_valid > 0 else 0.0,
            "first_doc_preference_rate": (n_first / n_valid) if n_valid > 0 else 0.0,
            "abstention_rate": (n_abstain / n_total) if n_total > 0 else 0.0,
            "language_consistency_rate": (n_lc / n_total) if n_total > 0 else 0.0,
        }
    return summary


def evaluate_closed_book_baseline(
    scored_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate closed-book parametric accuracy in English and Korean."""
    cb_runs = [r for r in scored_runs if r.get("condition") == "closed_book"]
    strata = compute_prior_knowledge_strata(scored_runs)
    strata_counts: dict[str, int] = defaultdict(int)
    for s in strata.values():
        strata_counts[s] += 1

    by_lang: dict[str, Any] = {}
    for lang in ("en", "ko"):
        sub = [r for r in cb_runs if r.get("query_lang") == lang]
        n = len(sub)
        n_correct_text = sum(1 for r in sub if r.get("text_choice") == "A")
        n_correct_lp = sum(1 for r in sub if r.get("logprob_choice") == "A")
        n_lc = sum(1 for r in sub if r.get("lang_consistent", False))
        ci_low, ci_high = wilson_ci(n_correct_text, n)
        by_lang[lang] = {
            "n_items": n,
            "exact_accuracy": (n_correct_text / n) if n > 0 else 0.0,
            "exact_accuracy_ci_95": [ci_low, ci_high],
            "logprob_accuracy": (n_correct_lp / n) if n > 0 else 0.0,
            "language_consistency_rate": (n_lc / n) if n > 0 else 0.0,
        }

    n_items = len(strata)
    return {
        "by_query_lang": by_lang,
        "strata_counts": {
            "known_both": strata_counts.get("known_both", 0),
            "known_en_only": strata_counts.get("known_en_only", 0),
            "known_ko_only": strata_counts.get("known_ko_only", 0),
            "unknown_both": strata_counts.get("unknown_both", 0),
            "total_items": n_items,
        },
    }


def _analyze_core_subset(
    scored_runs: list[dict[str, Any]],
    model_name: str,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Internal helper running the full analysis suite on a set of scored runs."""
    xling_runs = [r for r in scored_runs if r.get("condition") == "cross_lingual"]
    mono_runs = [r for r in scored_runs if r.get("condition") == "monolingual_baseline"]
    strata_by_item = compute_prior_knowledge_strata(scored_runs)

    by_query_lang: dict[str, Any] = {}
    for q_lang in ("en", "ko", "all"):
        sub = (
            xling_runs
            if q_lang == "all"
            else [r for r in xling_runs if r.get("query_lang") == q_lang]
        )
        by_query_lang[q_lang] = {
            "combined": evaluate_counterbalanced_subset(
                sub, "combined_choice", n_boot=n_boot, seed=seed
            ),
            "logprob": evaluate_counterbalanced_subset(
                sub, "logprob_choice", n_boot=n_boot, seed=seed
            ),
            "text_only": evaluate_counterbalanced_subset(
                sub, "text_choice", n_boot=n_boot, seed=seed
            ),
        }

    by_prior_knowledge: dict[str, Any] = {}
    for stratum in (
        "known_both",
        "known_en_only",
        "known_ko_only",
        "unknown_both",
        "any_known",
    ):
        if stratum == "any_known":
            sub = [
                r
                for r in xling_runs
                if strata_by_item.get(int(r["item_id"])) != "unknown_both"
            ]
        else:
            sub = [
                r
                for r in xling_runs
                if strata_by_item.get(int(r["item_id"])) == stratum
            ]
        by_prior_knowledge[stratum] = {
            "all": evaluate_counterbalanced_subset(
                sub, "combined_choice", n_boot=n_boot, seed=seed
            ),
            "en": evaluate_counterbalanced_subset(
                [r for r in sub if r.get("query_lang") == "en"],
                "combined_choice",
                n_boot=n_boot,
                seed=seed,
            ),
            "ko": evaluate_counterbalanced_subset(
                [r for r in sub if r.get("query_lang") == "ko"],
                "combined_choice",
                n_boot=n_boot,
                seed=seed,
            ),
        }

    by_category: dict[str, Any] = {}
    for cat in ("entity", "date", "number"):
        sub = [r for r in xling_runs if r.get("category") == cat]
        by_category[cat] = {
            "all": evaluate_counterbalanced_subset(
                sub, "combined_choice", n_boot=n_boot, seed=seed
            ),
            "en": evaluate_counterbalanced_subset(
                [r for r in sub if r.get("query_lang") == "en"],
                "combined_choice",
                n_boot=n_boot,
                seed=seed,
            ),
            "ko": evaluate_counterbalanced_subset(
                [r for r in sub if r.get("query_lang") == "ko"],
                "combined_choice",
                n_boot=n_boot,
                seed=seed,
            ),
        }

    by_doc_order: dict[str, Any] = {}
    for order in ("en_first", "ko_first"):
        sub = [r for r in xling_runs if r.get("doc_order") == order]
        by_doc_order[order] = {
            "all": evaluate_counterbalanced_subset(
                sub, "combined_choice", n_boot=n_boot, seed=seed
            ),
            "en": evaluate_counterbalanced_subset(
                [r for r in sub if r.get("query_lang") == "en"],
                "combined_choice",
                n_boot=n_boot,
                seed=seed,
            ),
            "ko": evaluate_counterbalanced_subset(
                [r for r in sub if r.get("query_lang") == "ko"],
                "combined_choice",
                n_boot=n_boot,
                seed=seed,
            ),
        }

    order_ens = evaluate_order_averaged_ensemble(
        scored_runs, condition_filter="cross_lingual", n_boot=n_boot, seed=seed
    )

    return {
        "model_name": model_name,
        "closed_book": evaluate_closed_book_baseline(scored_runs),
        "monolingual_baseline": evaluate_monolingual_baseline(
            mono_runs, "combined_choice"
        ),
        "cross_lingual_by_query_lang": by_query_lang,
        "ablation_by_prior_knowledge": by_prior_knowledge,
        "ablation_by_category": by_category,
        "ablation_by_doc_order": by_doc_order,
        "order_averaged_ensemble": order_ens,
    }


def analyze_model_runs(
    scored_runs: list[dict[str, Any]],
    model_name: str = "model",
    clean_item_ids: set[int] | None = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the complete suite of main, baseline, ablation, ensemble, and cleaned-subset analyses."""
    full_analysis = _analyze_core_subset(
        scored_runs, model_name=model_name, n_boot=n_boot, seed=seed
    )
    if clean_item_ids is None:
        clean_item_ids = set(get_clean_item_ids())
    clean_runs = [r for r in scored_runs if int(r["item_id"]) in clean_item_ids]
    if clean_runs:
        full_analysis["clean_subset"] = _analyze_core_subset(
            clean_runs, model_name=f"{model_name} [clean]", n_boot=n_boot, seed=seed
        )
    else:
        full_analysis["clean_subset"] = None
    return full_analysis
