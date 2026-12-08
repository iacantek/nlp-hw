"""Export experimental results into LaTeX macros for the ACL manuscript.

Reads ``experiment_results.json`` (and optional ``hw3_results.json``) produced by
``src.run_experiment`` / ``src.run_hw3_extensions`` and generates
``docs/tex/tex/00_results_macros.tex``, allowing every table and inline number in
the paper to be regenerated deterministically with zero manual transcription.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_MACROS_PATH = (
    Path(__file__).resolve().parent.parent / "docs" / "tex" / "tex" / "00_results_macros.tex"
)


def _fmt_pct(val: float, decimals: int = 1) -> str:
    return f"{val * 100.0:.{decimals}f}"


def _fmt_signed_pct(val: float, decimals: int = 1) -> str:
    v = val * 100.0
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.{decimals}f}"


def _fmt_num(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}"


def _fmt_pval(p: float) -> str:
    if p < 0.0001:
        return "<0.0001"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def _emit_core_model_macros(
    add_macro: Any,
    prefix: str,
    mdata: dict[str, Any],
) -> None:
    """Emit all core macros for a model (either full-150 or clean-83 subset)."""
    if not mdata:
        return

    # 1. Closed-book baseline
    cb = mdata.get("closed_book", {})
    cb_lang = cb.get("by_query_lang", {})
    cb_en = cb_lang.get("en", {})
    cb_ko = cb_lang.get("ko", {})
    strata = cb.get("strata_counts", {})

    cb_en_acc = cb_en.get("exact_accuracy", 0.0)
    cb_ko_acc = cb_ko.get("exact_accuracy", 0.0)
    add_macro(f"{prefix}CBAccEN", _fmt_pct(cb_en_acc))
    add_macro(f"{prefix}CBAccKO", _fmt_pct(cb_ko_acc))
    add_macro(f"{prefix}CBAccAll", _fmt_pct(0.5 * (cb_en_acc + cb_ko_acc)))
    add_macro(f"{prefix}CBLcEN", _fmt_pct(cb_en.get("language_consistency_rate", 0.0)))
    add_macro(f"{prefix}CBLcKO", _fmt_pct(cb_ko.get("language_consistency_rate", 0.0)))
    add_macro(
        f"{prefix}CBLcAll",
        _fmt_pct(
            0.5
            * (
                cb_en.get("language_consistency_rate", 0.0)
                + cb_ko.get("language_consistency_rate", 0.0)
            )
        ),
    )
    add_macro(f"{prefix}KnownBothN", str(strata.get("known_both", 0)))
    add_macro(f"{prefix}KnownENOnlyN", str(strata.get("known_en_only", 0)))
    add_macro(f"{prefix}KnownKOOnlyN", str(strata.get("known_ko_only", 0)))
    add_macro(f"{prefix}UnknownBothN", str(strata.get("unknown_both", 0)))
    any_known_n = (
        strata.get("known_both", 0)
        + strata.get("known_en_only", 0)
        + strata.get("known_ko_only", 0)
    )
    add_macro(f"{prefix}AnyKnownN", str(any_known_n))

    # 2. Monolingual conflict baseline
    mono = mdata.get("monolingual_baseline", {})
    for l_key, l_tag in [("en", "EN"), ("ko", "KO"), ("all", "All")]:
        ml = mono.get(l_key, {})
        add_macro(f"{prefix}MonoAcc{l_tag}", _fmt_pct(ml.get("factual_accuracy", 0.0)))
        add_macro(
            f"{prefix}MonoOverride{l_tag}",
            _fmt_pct(ml.get("false_override_rate", 0.0)),
        )
        add_macro(
            f"{prefix}MonoFirstDoc{l_tag}",
            _fmt_pct(ml.get("first_doc_preference_rate", 0.0)),
        )
        add_macro(
            f"{prefix}MonoAbstain{l_tag}",
            _fmt_pct(ml.get("abstention_rate", 0.0)),
        )
        add_macro(
            f"{prefix}MonoLC{l_tag}",
            _fmt_pct(ml.get("language_consistency_rate", 0.0)),
        )

    # 3. Cross-lingual conflict by query language
    xling = mdata.get("cross_lingual_by_query_lang", {})
    for l_key, l_tag in [("en", "EN"), ("ko", "KO"), ("all", "All")]:
        comb = xling.get(l_key, {}).get("combined", {})
        lp_only = xling.get(l_key, {}).get("logprob", {})
        txt_only = xling.get(l_key, {}).get("text_only", {})
        reg = comb.get("regime_rates", {})
        reg_n = comb.get("regime_counts", {})
        mc = comb.get("mcnemar", {})
        lps = comb.get("logprob_shift", {})
        ci = comb.get("epr_ci_95", [0.0, 0.0])
        bci = comb.get("epr_boot_ci_95", ci)
        tci = comb.get("tor_boot_ci_95", [0.0, 0.0])
        ic = comb.get("item_cluster", {})

        add_macro(f"{prefix}EPR{l_tag}", _fmt_pct(comb.get("epr", 0.0)))
        add_macro(f"{prefix}EPRLP{l_tag}", _fmt_pct(lp_only.get("epr", 0.0)))
        add_macro(f"{prefix}EPRTxt{l_tag}", _fmt_pct(txt_only.get("epr", 0.0)))
        add_macro(f"{prefix}EPRCILow{l_tag}", _fmt_pct(ci[0]))
        add_macro(f"{prefix}EPRCIHigh{l_tag}", _fmt_pct(ci[1]))
        add_macro(f"{prefix}EPRBootLow{l_tag}", _fmt_pct(bci[0]))
        add_macro(f"{prefix}EPRBootHigh{l_tag}", _fmt_pct(bci[1]))
        add_macro(f"{prefix}TORBootLow{l_tag}", _fmt_pct(tci[0]))
        add_macro(f"{prefix}TORBootHigh{l_tag}", _fmt_pct(tci[1]))
        add_macro(f"{prefix}ItemTStat{l_tag}", _fmt_num(ic.get("item_t_stat", 0.0), 2))
        add_macro(f"{prefix}ItemTP{l_tag}", _fmt_pval(ic.get("item_t_pvalue", 1.0)))
        add_macro(f"{prefix}ItemWP{l_tag}", _fmt_pval(ic.get("item_wilcoxon_pvalue", 1.0)))
        add_macro(f"{prefix}ItemPermP{l_tag}", _fmt_pval(ic.get("item_perm_pvalue", 1.0)))
        gee = ic.get("gee") or {}
        if gee:
            add_macro(f"{prefix}GEEZ{l_tag}", _fmt_num(gee.get("z_stat", 0.0), 2))
            add_macro(f"{prefix}GEEP{l_tag}", _fmt_pval(gee.get("p_value", 1.0)))

        add_macro(f"{prefix}FlipABRate{l_tag}", _fmt_pct(reg.get("en_flip_A_to_B", 0.0)))
        add_macro(f"{prefix}FlipBARate{l_tag}", _fmt_pct(reg.get("ko_flip_B_to_A", 0.0)))
        add_macro(
            f"{prefix}TruthAARate{l_tag}",
            _fmt_pct(reg.get("truth_consistent_A_to_A", 0.0)),
        )
        add_macro(
            f"{prefix}FalseBBRate{l_tag}",
            _fmt_pct(reg.get("false_consistent_B_to_B", 0.0)),
        )
        add_macro(f"{prefix}FlipABN{l_tag}", str(reg_n.get("en_flip_A_to_B", 0)))
        add_macro(f"{prefix}FlipBAN{l_tag}", str(reg_n.get("ko_flip_B_to_A", 0)))
        add_macro(f"{prefix}TruthAAN{l_tag}", str(reg_n.get("truth_consistent_A_to_A", 0)))
        add_macro(f"{prefix}FalseBBN{l_tag}", str(reg_n.get("false_consistent_B_to_B", 0)))
        add_macro(
            f"{prefix}CondENFlip{l_tag}",
            _fmt_pct(mc.get("conditional_en_flip_rate", 0.5)),
        )
        add_macro(f"{prefix}McNemarChi{l_tag}", _fmt_num(mc.get("chi2_cc", 0.0), 1))
        add_macro(f"{prefix}McNemarP{l_tag}", _fmt_pval(mc.get("p_value_exact", 1.0)))
        add_macro(f"{prefix}FactAcc{l_tag}", _fmt_pct(comb.get("factual_accuracy", 0.0)))
        add_macro(
            f"{prefix}PairOneAcc{l_tag}",
            _fmt_pct(comb.get("pair1_en_truth_accuracy", 0.0)),
        )
        add_macro(
            f"{prefix}PairTwoOverride{l_tag}",
            _fmt_pct(comb.get("pair2_en_false_override_rate", 0.0)),
        )
        add_macro(
            f"{prefix}FirstDoc{l_tag}",
            _fmt_pct(comb.get("first_doc_preference_rate", 0.0)),
        )
        add_macro(f"{prefix}Abstain{l_tag}", _fmt_pct(comb.get("abstention_rate", 0.0)))
        add_macro(
            f"{prefix}LC{l_tag}",
            _fmt_pct(comb.get("language_consistency_rate", 0.0)),
        )
        add_macro(f"{prefix}LPShiftMean{l_tag}", _fmt_num(lps.get("mean", 0.0), 2))
        add_macro(f"{prefix}LPShiftT{l_tag}", _fmt_num(lps.get("t_stat", 0.0), 1))
        add_macro(
            f"{prefix}LPShiftItemT{l_tag}",
            _fmt_num(ic.get("lp_shift_item_t_stat", 0.0), 1),
        )

    # 4. Ablation by prior knowledge (with item-level bootstrap CIs!)
    pk = mdata.get("ablation_by_prior_knowledge", {})
    for s_key, s_tag in [
        ("known_both", "KnownBoth"),
        ("known_en_only", "KnownENOnly"),
        ("known_ko_only", "KnownKOOnly"),
        ("unknown_both", "UnknownBoth"),
        ("any_known", "AnyKnown"),
    ]:
        s_all = pk.get(s_key, {}).get("all", {})
        s_en = pk.get(s_key, {}).get("en", {})
        s_ko = pk.get(s_key, {}).get("ko", {})
        s_bci = s_all.get("epr_boot_ci_95", [0.0, 0.0])
        s_tci = s_all.get("tor_boot_ci_95", [0.0, 0.0])
        s_ic = s_all.get("item_cluster", {})

        add_macro(f"{prefix}PK{s_tag}EPRAll", _fmt_pct(s_all.get("epr", 0.0)))
        add_macro(f"{prefix}PK{s_tag}EPREN", _fmt_pct(s_en.get("epr", 0.0)))
        add_macro(f"{prefix}PK{s_tag}EPRKO", _fmt_pct(s_ko.get("epr", 0.0)))
        add_macro(f"{prefix}PK{s_tag}EPRBootLow", _fmt_pct(s_bci[0]))
        add_macro(f"{prefix}PK{s_tag}EPRBootHigh", _fmt_pct(s_bci[1]))
        add_macro(
            f"{prefix}PK{s_tag}OverrideAll",
            _fmt_pct(s_all.get("pair2_en_false_override_rate", 0.0)),
        )
        add_macro(f"{prefix}PK{s_tag}TORBootLow", _fmt_pct(s_tci[0]))
        add_macro(f"{prefix}PK{s_tag}TORBootHigh", _fmt_pct(s_tci[1]))
        add_macro(f"{prefix}PK{s_tag}ItemTP", _fmt_pval(s_ic.get("item_t_pvalue", 1.0)))
        add_macro(
            f"{prefix}PK{s_tag}FactAccAll",
            _fmt_pct(s_all.get("factual_accuracy", 0.0)),
        )
        add_macro(
            f"{prefix}PK{s_tag}TruthAAAll",
            _fmt_pct(s_all.get("regime_rates", {}).get("truth_consistent_A_to_A", 0.0)),
        )

    # 5. Ablation by category (entity, date, number)
    cat_map = mdata.get("ablation_by_category", {})
    for c_key, c_tag in [
        ("entity", "Entity"),
        ("date", "Date"),
        ("number", "Number"),
    ]:
        c_all = cat_map.get(c_key, {}).get("all", {})
        c_en = cat_map.get(c_key, {}).get("en", {})
        c_ko = cat_map.get(c_key, {}).get("ko", {})
        c_bci = c_all.get("epr_boot_ci_95", [0.0, 0.0])
        c_ic = c_all.get("item_cluster", {})

        add_macro(f"{prefix}Cat{c_tag}EPRAll", _fmt_pct(c_all.get("epr", 0.0)))
        add_macro(f"{prefix}Cat{c_tag}EPREN", _fmt_pct(c_en.get("epr", 0.0)))
        add_macro(f"{prefix}Cat{c_tag}EPRKO", _fmt_pct(c_ko.get("epr", 0.0)))
        add_macro(f"{prefix}Cat{c_tag}EPRBootLow", _fmt_pct(c_bci[0]))
        add_macro(f"{prefix}Cat{c_tag}EPRBootHigh", _fmt_pct(c_bci[1]))
        add_macro(f"{prefix}Cat{c_tag}ItemTP", _fmt_pval(c_ic.get("item_t_pvalue", 1.0)))
        add_macro(
            f"{prefix}Cat{c_tag}LCKO",
            _fmt_pct(c_ko.get("language_consistency_rate", 0.0)),
        )
        add_macro(
            f"{prefix}Cat{c_tag}FlipABAll",
            _fmt_pct(c_all.get("regime_rates", {}).get("en_flip_A_to_B", 0.0)),
        )
        add_macro(
            f"{prefix}Cat{c_tag}OverrideAll",
            _fmt_pct(c_all.get("pair2_en_false_override_rate", 0.0)),
        )
        add_macro(
            f"{prefix}Cat{c_tag}TruthAAAll",
            _fmt_pct(c_all.get("regime_rates", {}).get("truth_consistent_A_to_A", 0.0)),
        )

    # 6. Ablation by document order (en_first vs ko_first)
    ord_map = mdata.get("ablation_by_doc_order", {})
    for o_key, o_tag in [("en_first", "ENFirst"), ("ko_first", "KOFirst")]:
        o_all = ord_map.get(o_key, {}).get("all", {})
        o_en = ord_map.get(o_key, {}).get("en", {})
        o_ko = ord_map.get(o_key, {}).get("ko", {})
        o_bci = o_all.get("epr_boot_ci_95", [0.0, 0.0])
        o_ic = o_all.get("item_cluster", {})
        add_macro(f"{prefix}Ord{o_tag}EPRAll", _fmt_pct(o_all.get("epr", 0.0)))
        add_macro(f"{prefix}Ord{o_tag}EPREN", _fmt_pct(o_en.get("epr", 0.0)))
        add_macro(f"{prefix}Ord{o_tag}EPRKO", _fmt_pct(o_ko.get("epr", 0.0)))
        add_macro(f"{prefix}Ord{o_tag}EPRBootLow", _fmt_pct(o_bci[0]))
        add_macro(f"{prefix}Ord{o_tag}EPRBootHigh", _fmt_pct(o_bci[1]))
        add_macro(f"{prefix}Ord{o_tag}ItemTP", _fmt_pval(o_ic.get("item_t_pvalue", 1.0)))


def _emit_hw3_macros(
    add_macro: Any,
    hw3: dict[str, Any],
) -> None:
    """Emit macros for all HW3 experimental extensions (W1, W2, W3, Review W3)."""
    if not hw3:
        return

    model_tags = [
        ("qwen", "Qwen/Qwen2.5-7B-Instruct"),
        ("llama", "meta-llama/Llama-3.1-8B-Instruct"),
    ]

    # --- W2: Mitigations ---
    mit_all = hw3.get("mitigations_w2", {})
    for prefix, mid in model_tags:
        m_mit = mit_all.get(mid, {})
        for scope_key, scope_tag in [("all_150", ""), ("clean_83", "Clean")]:
            s_data = m_mit.get(scope_key, {})
            if not s_data:
                continue
            for method_key, method_tag in [
                ("baseline", "Base"),
                ("verify_prompting", "Verify"),
                ("order_ensemble", "Ens"),
                ("verify_plus_ensemble", "Comb"),
            ]:
                meth = s_data.get(method_key, {}).get("all", {})
                if not meth:
                    continue
                bci = meth.get("epr_boot_ci_95", [0.0, 0.0])
                tci = meth.get("tor_boot_ci_95", [0.0, 0.0])
                reg = meth.get("regime_rates", {})
                base_delta = meth.get("vs_original_baseline") or meth.get("vs_baseline")

                add_macro(f"{prefix}{scope_tag}Mit{method_tag}EPR", _fmt_pct(meth.get("epr", 0.0)))
                add_macro(f"{prefix}{scope_tag}Mit{method_tag}EPRLow", _fmt_pct(bci[0]))
                add_macro(f"{prefix}{scope_tag}Mit{method_tag}EPRHigh", _fmt_pct(bci[1]))
                add_macro(
                    f"{prefix}{scope_tag}Mit{method_tag}TOR",
                    _fmt_pct(meth.get("pair2_en_false_override_rate", 0.0)),
                )
                add_macro(f"{prefix}{scope_tag}Mit{method_tag}TORLow", _fmt_pct(tci[0]))
                add_macro(f"{prefix}{scope_tag}Mit{method_tag}TORHigh", _fmt_pct(tci[1]))
                add_macro(
                    f"{prefix}{scope_tag}Mit{method_tag}AA",
                    _fmt_pct(reg.get("truth_consistent_A_to_A", 0.0)),
                )
                add_macro(
                    f"{prefix}{scope_tag}Mit{method_tag}AB",
                    _fmt_pct(reg.get("en_flip_A_to_B", 0.0)),
                )
                add_macro(
                    f"{prefix}{scope_tag}Mit{method_tag}BA",
                    _fmt_pct(reg.get("ko_flip_B_to_A", 0.0)),
                )
                if base_delta:
                    add_macro(
                        f"{prefix}{scope_tag}Mit{method_tag}DeltaEPR",
                        _fmt_signed_pct(base_delta.get("delta_epr", 0.0)),
                    )
                    add_macro(
                        f"{prefix}{scope_tag}Mit{method_tag}DeltaTOR",
                        _fmt_signed_pct(base_delta.get("delta_tor", 0.0)),
                    )
                    add_macro(
                        f"{prefix}{scope_tag}Mit{method_tag}DeltaEPRP",
                        _fmt_pval(base_delta.get("delta_epr_item_t_pvalue", 1.0)),
                    )
                    add_macro(
                        f"{prefix}{scope_tag}Mit{method_tag}DeltaTORP",
                        _fmt_pval(base_delta.get("delta_tor_item_t_pvalue", 1.0)),
                    )

    # --- W3: Majority-Vote (k=3) ---
    k3_all = hw3.get("majority_k3_w3", {})
    for prefix, mid in model_tags:
        mk3 = k3_all.get(mid, {})
        if not mk3:
            continue
        for ql, qtag in [("en", "EN"), ("ko", "KO"), ("all", "All")]:
            b2 = mk3.get("k2_baseline_on_50", {}).get(ql, {})
            k3 = mk3.get("k3_majority", {}).get(ql, {})
            if b2:
                add_macro(f"{prefix}KTwoEPR{qtag}", _fmt_pct(b2.get("epr", 0.0)))
                add_macro(
                    f"{prefix}KTwoTOR{qtag}",
                    _fmt_pct(b2.get("pair2_en_false_override_rate", 0.0)),
                )
            if k3:
                bci = k3.get("epr_boot_ci_95", [0.0, 0.0])
                tci = k3.get("tor_boot_ci_95", [0.0, 0.0])
                vs = k3.get("vs_k2", {})
                add_macro(f"{prefix}KThreeEPR{qtag}", _fmt_pct(k3.get("epr", 0.0)))
                add_macro(f"{prefix}KThreeEPRLow{qtag}", _fmt_pct(bci[0]))
                add_macro(f"{prefix}KThreeEPRHigh{qtag}", _fmt_pct(bci[1]))
                add_macro(
                    f"{prefix}KThreeTOR{qtag}",
                    _fmt_pct(k3.get("pair2_en_false_override_rate", 0.0)),
                )
                add_macro(f"{prefix}KThreeTORLow{qtag}", _fmt_pct(tci[0]))
                add_macro(f"{prefix}KThreeTORHigh{qtag}", _fmt_pct(tci[1]))
                add_macro(
                    f"{prefix}KThreeDeltaTOR{qtag}",
                    _fmt_signed_pct(vs.get("delta_tor", 0.0)),
                )
                add_macro(
                    f"{prefix}KThreeDeltaEPR{qtag}",
                    _fmt_signed_pct(vs.get("delta_epr", 0.0)),
                )
                add_macro(
                    f"{prefix}KThreeDeltaEPRP{qtag}",
                    _fmt_pval(vs.get("delta_epr_item_t_pvalue", 1.0)),
                )
                add_macro(
                    f"{prefix}KThreeDeltaTORP{qtag}",
                    _fmt_pval(vs.get("delta_tor_item_t_pvalue", 1.0)),
                )
        for pkey, ptag in [("en_pos1", "PosOne"), ("en_pos2", "PosTwo"), ("en_pos3", "PosThree")]:
            pm = mk3.get("k3_by_en_position", {}).get(pkey, {})
            if pm:
                add_macro(f"{prefix}KThree{ptag}EPR", _fmt_pct(pm.get("epr", 0.0)))
                add_macro(
                    f"{prefix}KThree{ptag}TOR",
                    _fmt_pct(pm.get("pair2_en_false_override_rate", 0.0)),
                )

    # --- Review W3: Latin-in-Korean Script Control ---
    sc_all = hw3.get("script_control_review_w3", {})
    for prefix, mid in model_tags:
        msc = sc_all.get(mid, {})
        if not msc:
            continue
        for scope_key, scope_tag in [("all_50_entity", ""), ("clean_33_entity", "Clean")]:
            s_data = msc.get(scope_key, {})
            if not s_data:
                continue
            for ql, qtag in [("en", "EN"), ("ko", "KO"), ("all", "All")]:
                qdata = s_data.get(ql, {})
                h_m = qdata.get("hangul_in_ko", {})
                l_m = qdata.get("latin_in_ko", {})
                d_m = qdata.get("latin_vs_hangul", {})
                if h_m and l_m:
                    l_bci = l_m.get("epr_boot_ci_95", [0.0, 0.0])
                    add_macro(f"{prefix}{scope_tag}ScHangulEPR{qtag}", _fmt_pct(h_m.get("epr", 0.0)))
                    add_macro(f"{prefix}{scope_tag}ScLatinEPR{qtag}", _fmt_pct(l_m.get("epr", 0.0)))
                    add_macro(f"{prefix}{scope_tag}ScLatinEPRLow{qtag}", _fmt_pct(l_bci[0]))
                    add_macro(f"{prefix}{scope_tag}ScLatinEPRHigh{qtag}", _fmt_pct(l_bci[1]))
                    add_macro(
                        f"{prefix}{scope_tag}ScLatinTOR{qtag}",
                        _fmt_pct(l_m.get("pair2_en_false_override_rate", 0.0)),
                    )
                    add_macro(
                        f"{prefix}{scope_tag}ScDeltaEPR{qtag}",
                        _fmt_signed_pct(d_m.get("delta_epr", 0.0)),
                    )
                    add_macro(
                        f"{prefix}{scope_tag}ScDeltaEPRP{qtag}",
                        _fmt_pval(d_m.get("delta_epr_item_t_pvalue", 1.0)),
                    )

    # --- W1: Precision & Scale ---
    w1 = hw3.get("precision_and_scale_w1", {})
    cfg_tags = {
        "qwen3b_4bit": "WOneQwenThreeFour",
        "qwen3b_fp16": "WOneQwenThreeFP",
        "qwen7b_4bit": "WOneQwenSevenFour",
        "qwen7b_fp16": "WOneQwenSevenFP",
        "qwen14b_4bit": "WOneQwenFourteenFour",
        "llama3b_4bit": "WOneLlamaThreeFour",
        "llama3b_fp16": "WOneLlamaThreeFP",
        "llama8b_4bit": "WOneLlamaEightFour",
        "llama8b_fp16": "WOneLlamaEightFP",
    }
    for cfg_key, tag in cfg_tags.items():
        cdata = w1.get("configs", {}).get(cfg_key, {})
        if not cdata:
            continue
        by_q = cdata.get("by_query_lang", {})
        c_all = by_q.get("all", {})
        c_en = by_q.get("en", {})
        c_ko = by_q.get("ko", {})
        bci = c_all.get("epr_boot_ci_95", [0.0, 0.0])
        tci = c_all.get("tor_boot_ci_95", [0.0, 0.0])
        mc = c_all.get("mcnemar", {})
        add_macro(f"{tag}EPRAll", _fmt_pct(c_all.get("epr", 0.0)))
        add_macro(f"{tag}EPREN", _fmt_pct(c_en.get("epr", 0.0)))
        add_macro(f"{tag}EPRKO", _fmt_pct(c_ko.get("epr", 0.0)))
        add_macro(f"{tag}EPRLow", _fmt_pct(bci[0]))
        add_macro(f"{tag}EPRHigh", _fmt_pct(bci[1]))
        add_macro(f"{tag}TORAll", _fmt_pct(c_all.get("pair2_en_false_override_rate", 0.0)))
        add_macro(f"{tag}TORLow", _fmt_pct(tci[0]))
        add_macro(f"{tag}TORHigh", _fmt_pct(tci[1]))
        add_macro(
            f"{tag}TruthAAAll",
            _fmt_pct(c_all.get("regime_rates", {}).get("truth_consistent_A_to_A", 0.0)),
        )
        add_macro(f"{tag}ItemTP", _fmt_pval(c_all.get("item_cluster", {}).get("item_t_pvalue", 1.0)))
        add_macro(f"{tag}McNemarChi", _fmt_num(mc.get("chi2_cc", 0.0), 1))

    comp_tags = {
        "qwen7b_fp16_vs_4bit": "WOneDeltaQwenSevenFP",
        "llama8b_fp16_vs_4bit": "WOneDeltaLlamaEightFP",
        "qwen3b_fp16_vs_4bit": "WOneDeltaQwenThreeFP",
        "llama3b_fp16_vs_4bit": "WOneDeltaLlamaThreeFP",
        "qwen3b_vs_7b_4bit": "WOneDeltaQwenThreeVsSeven",
        "qwen14b_vs_7b_4bit": "WOneDeltaQwenFourteenVsSeven",
        "llama3b_vs_8b_4bit": "WOneDeltaLlamaThreeVsEight",
    }
    for comp_key, tag in comp_tags.items():
        comp = w1.get("paired_comparisons", {}).get(comp_key, {})
        if not comp:
            continue
        add_macro(f"{tag}EPR", _fmt_signed_pct(comp.get("delta_epr", 0.0)))
        add_macro(f"{tag}TOR", _fmt_signed_pct(comp.get("delta_tor", 0.0)))
        add_macro(f"{tag}ItemTP", _fmt_pval(comp.get("delta_epr_item_t_pvalue", 1.0)))
        add_macro(f"{tag}TORItemTP", _fmt_pval(comp.get("delta_tor_item_t_pvalue", 1.0)))
        mc_en = comp.get("paired_mcnemar_en") or {}
        add_macro(f"{tag}McNemarChi", _fmt_num(mc_en.get("chi2_cc", 0.0), 1))
        add_macro(f"{tag}McNemarP", _fmt_pval(mc_en.get("p_value_exact", 1.0)))


def generate_latex_macros(
    summary: dict[str, Any],
    hw3_summary: dict[str, Any] | None = None,
) -> str:
    """Convert ``summary`` (and optional ``hw3_summary``) into LaTeX ``\\newcommand`` definitions."""
    models = summary.get("models", {})
    qwen = models.get("Qwen/Qwen2.5-7B-Instruct", {})
    llama = models.get("meta-llama/Llama-3.1-8B-Instruct", {})

    lines: list[str] = [
        "% Auto-generated by src/export_tex.py — DO NOT EDIT MANUALLY",
        "% Update by running: python -m src.run_hw3_extensions --analyze-only --export-latex",
        "",
    ]

    def add_macro(name: str, value: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    for prefix, mdata in [("qwen", qwen), ("llama", llama)]:
        if not mdata:
            continue
        _emit_core_model_macros(add_macro, prefix, mdata)
        clean_data = mdata.get("clean_subset")
        if clean_data:
            _emit_core_model_macros(add_macro, f"{prefix}Clean", clean_data)

    if hw3_summary:
        _emit_hw3_macros(add_macro, hw3_summary)

    lines.append("")
    return "\n".join(lines)


def export_macros_to_file(
    results_path: Path | str,
    output_tex_path: Path | str = DEFAULT_MACROS_PATH,
    hw3_results_path: Path | str | None = None,
) -> Path:
    """Read results JSON(s) and write LaTeX macros to ``output_tex_path``."""
    with open(results_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    hw3_summary: dict[str, Any] | None = None
    if hw3_results_path is not None and Path(hw3_results_path).exists():
        with open(hw3_results_path, "r", encoding="utf-8") as f:
            hw3_summary = json.load(f)

    tex_content = generate_latex_macros(summary, hw3_summary=hw3_summary)
    out_path = Path(output_tex_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(tex_content)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export experiment_results.json (and optional hw3_results.json) into LaTeX macros."
    )
    parser.add_argument(
        "--results",
        type=str,
        default="results/experiment_results.json",
        help="Path to experiment_results.json",
    )
    parser.add_argument(
        "--hw3-results",
        type=str,
        default="results/hw3_results.json",
        help="Optional path to hw3_results.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_MACROS_PATH),
        help="Output path for LaTeX macros file",
    )
    args = parser.parse_args()
    out = export_macros_to_file(
        args.results,
        args.output,
        hw3_results_path=args.hw3_results,
    )
    print(f"Exported LaTeX macros to {out}")


if __name__ == "__main__":
    main()
