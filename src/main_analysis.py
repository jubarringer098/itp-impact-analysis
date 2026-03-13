"""
ITP Impact Study: Main Analysis Pipeline

Orchestrates the full analysis by running ITS and DiD modules
and producing a consolidated results summary.

Usage:
    python -m src.main_analysis
"""

import os
import warnings

import pandas as pd

from src.its_analysis import (
    load_and_prepare_data,
    build_subgroups,
    run_single_interrupt_its,
    run_two_interrupt_its,
    IOS14_DATE,
    SAFARI13_DATE,
    ADOPTION_RATE,
    OUTCOMES,
    LABELS,
)
from src.did_analysis import (
    build_main_panel,
    build_ios_browser_panel,
    run_basic_did,
    run_fe_did,
    plot_parallel_trends,
)

warnings.filterwarnings("ignore")

DATA_FILE = "data/ACI Data Pull Browser and OS Combined By WEEK.csv"


def main():
    print("=" * 72)
    print("ITP Impact Analysis Pipeline")
    print("=" * 72)

    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # 1. LOAD DATA
    print("\n[1/4] Loading data …")
    df = load_and_prepare_data(DATA_FILE)
    groups = build_subgroups(df)

    # 2. ITS ANALYSIS
    print("\n[2/4] Running Interrupted Time Series analysis …")

    single_results = {}
    for outcome, label in zip(OUTCOMES, LABELS):
        model = run_single_interrupt_its(
            groups["ios_nonsafari_wk"], outcome, IOS14_DATE
        )
        single_results[outcome] = model
        print(f"   Single ITS - {label}: level={model.params['post_int']:.2f}, "
              f"trend={model.params['post_int:time_since_int']:.2f}")

    two_int_results = {}
    for outcome, label in zip(OUTCOMES, LABELS):
        model = run_two_interrupt_its(
            groups["ios_wk"], outcome, SAFARI13_DATE, IOS14_DATE
        )
        two_int_results[outcome] = model
        print(f"   Two-int ITS - {label}: sept level={model.params['post_sept']:.2f}")

    # 3. DID ANALYSIS
    print("\n[3/4] Running Difference-in-Differences analysis …")

    # Reload with DiD indicators
    from src.did_analysis import load_and_prepare_data as did_load
    df_did = did_load(DATA_FILE)
    panel = build_main_panel(df_did)

    basic_results = {}
    fe_results = {}
    for outcome, label in zip(OUTCOMES, LABELS):
        basic_results[outcome] = run_basic_did(panel, outcome)
        fe_results[outcome] = run_fe_did(panel, outcome)
        b = basic_results[outcome]
        f = fe_results[outcome]
        print(f"   {label}: Basic DiD={b.params['did']:.2f} (p={b.pvalues['did']:.3f}), "
              f"FE DiD={f.params['did']:.2f} (p={f.pvalues['did']:.3f})")

    # Supplementary
    ios_panel = build_ios_browser_panel(df_did)
    print("\n   Supplementary (Safari vs. Non-Safari on iOS):")
    for outcome, label in zip(OUTCOMES, LABELS):
        m = run_basic_did(ios_panel, outcome)
        print(f"     {label}: DiD={m.params['did']:.2f} (p={m.pvalues['did']:.3f})")

    # Parallel trends plot
    fig = plot_parallel_trends(panel)
    fig.savefig("figures/parallel_trends.png", dpi=150)

    #4. SUMMARY TABLES
    print("\n[4/4] Building results summary …")
    rows = []

    # ITS single interruption
    for outcome, label in zip(OUTCOMES, LABELS):
        m = single_results[outcome]
        rows.append({
            "Method": "ITS (Single)",
            "Outcome": label,
            "Effect": "Level Shift",
            "Estimate": m.params["post_int"],
            "P-value": m.pvalues["post_int"],
            "Significant": m.pvalues["post_int"] < 0.05,
        })
        rows.append({
            "Method": "ITS (Single)",
            "Outcome": label,
            "Effect": "Trend Change",
            "Estimate": m.params["post_int:time_since_int"],
            "P-value": m.pvalues["post_int:time_since_int"],
            "Significant": m.pvalues["post_int:time_since_int"] < 0.05,
        })

    # DiD basic
    for outcome, label in zip(OUTCOMES, LABELS):
        m = basic_results[outcome]
        rows.append({
            "Method": "DiD (Basic)",
            "Outcome": label,
            "Effect": "DiD Estimate",
            "Estimate": m.params["did"],
            "P-value": m.pvalues["did"],
            "Significant": m.pvalues["did"] < 0.05,
        })

    # DiD with FE
    for outcome, label in zip(OUTCOMES, LABELS):
        m = fe_results[outcome]
        rows.append({
            "Method": "DiD (Week FE)",
            "Outcome": label,
            "Effect": "DiD Estimate",
            "Estimate": m.params["did"],
            "P-value": m.pvalues["did"],
            "Significant": m.pvalues["did"] < 0.05,
        })

    summary = pd.DataFrame(rows)
    summary.to_csv("results/results_summary.csv", index=False)
    print(f"   Saved: results/results_summary.csv")

    sig = summary[summary["Significant"]]
    print(f"   {len(sig)} of {len(summary)} estimates are significant (p < 0.05)")

    print("\n" + "=" * 72)
    print("Analysis complete. Outputs in results/ and figures/")
    print("=" * 72)


if __name__ == "__main__":
    main()