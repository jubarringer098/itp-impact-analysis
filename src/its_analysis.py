"""
ITP Impact Study: Interrupted Time Series (ITS) Analysis

This module implements single and two interruption ITS models to estimate
the causal effect of Apple's Intelligent Tracking Prevention (ITP) updates
on e-commerce performance metrics.

Intervention dates (policy release weeks):
    - Safari 13.1 (March 2020): 2020-03-24
    - iOS 14 (September 2020):  2020-09-20
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


# Plot configuration
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


# Constants
IOS14_DATE = "2020-09-20"
SAFARI13_DATE = "2020-03-24"
ADOPTION_RATE = 0.3418  # iOS 14 adoption at release week (for TOT scaling)

OUTCOMES = ["pvnew", "pvret", "leadnew", "leadret"]
LABELS = ["New Page Views", "Returning Page Views", "New Leads", "Returning Leads"]


# Data loading and preparation
def load_and_prepare_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["week"] = pd.to_datetime(df["week"])
    df = df.sort_values("week")
    return df


# Build weekly subgroups for analysis
def build_subgroups(df: pd.DataFrame) -> dict:

    # iOS non-Safari: newly treated group
    df_ios_nonsafari = df[
        (df["operating_system"] == "Apple iOS") & (df["browser"] != "Apple")
    ].copy()

    ios_nonsafari_wk = (
        df_ios_nonsafari
        .groupby("week")[["pvnew", "pvret", "leadnew", "leadret"]]
        .sum()
        .reset_index()
        .sort_values("week")
    )

    # All iOS: captures both March and September effects
    df_ios = df[df["operating_system"] == "Apple iOS"].copy()

    ios_wk = (
        df_ios
        .groupby("week")[["pvnew", "pvret", "leadnew", "leadret"]]
        .sum()
        .reset_index()
        .sort_values("week")
    )

    return {"ios_nonsafari_wk": ios_nonsafari_wk, "ios_wk": ios_wk}


# ITS models

# Fit single interruption ITS model
def run_single_interrupt_its(df, outcome_var, interruption_date):

    df = df.copy().sort_values("week").reset_index(drop=True)

    min_date = df["week"].min()
    df["week_index"] = (df["week"] - min_date).dt.days // 7

    interruption_date = pd.to_datetime(interruption_date)
    df["post_int"] = (df["week"] >= interruption_date).astype(int)

    int_index = df.loc[df["week"] >= interruption_date, "week_index"].min()
    df["time_since_int"] = np.where(
        df["week"] < interruption_date, 0,
        df["week_index"] - int_index
    )

    formula = f"{outcome_var} ~ week_index + post_int + post_int:time_since_int"
    model = smf.ols(formula, data=df).fit()
    return model

# Fit two interruption ITS model
def run_two_interrupt_its(df, outcome_var, march_date, sept_date):

    df = df.copy().sort_values("week").reset_index(drop=True)

    min_date = df["week"].min()
    df["week_index"] = (df["week"] - min_date).dt.days // 7

    march_date = pd.to_datetime(march_date)
    sept_date = pd.to_datetime(sept_date)

    df["post_march"] = (df["week"] >= march_date).astype(int)
    df["post_sept"] = (df["week"] >= sept_date).astype(int)

    march_idx = df.loc[df["week"] >= march_date, "week_index"].min()
    sept_idx = df.loc[df["week"] >= sept_date, "week_index"].min()

    df["time_since_march"] = np.where(
        df["week"] < march_date, 0, df["week_index"] - march_idx
    )
    df["time_since_sept"] = np.where(
        df["week"] < sept_date, 0, df["week_index"] - sept_idx
    )

    formula = (
        f"{outcome_var} ~ week_index"
        " + post_march + post_march:time_since_march"
        " + post_sept + post_sept:time_since_sept"
    )
    model = smf.ols(formula, data=df).fit()
    return model


# Standalone execution
if __name__ == "__main__":
    df = load_and_prepare_data("data/ACI Data Pull Browser and OS Combined By WEEK.csv")
    groups = build_subgroups(df)

    # Single interruption: iOS non-Safari
    print("=" * 70)
    print("Single Interruption - iOS Non-Safari")
    print("=" * 70)
    single_results = {}
    for outcome, label in zip(OUTCOMES, LABELS):
        print(f"\n=== {label} ===")
        model = run_single_interrupt_its(groups["ios_nonsafari_wk"], outcome, IOS14_DATE)
        single_results[outcome] = model
        print(model.summary())

    # Two interruptions: All iOS
    print("\n" + "=" * 70)
    print("Two Interuption - All iOS")
    print("=" * 70)
    for outcome, label in zip(OUTCOMES, LABELS):
        print(f"\n=== {label} ===")
        model = run_two_interrupt_its(groups["ios_wk"], outcome, SAFARI13_DATE, IOS14_DATE)
        print(model.summary())

    # TOT scaling
    scale = 1 / ADOPTION_RATE
    print(f"\nTOT scaling factor: 1 / {ADOPTION_RATE} ≈ {scale:.1f}x")
    for outcome, label in zip(OUTCOMES, LABELS):
        m = single_results[outcome]
        print(f"  {label}: ITT level={m.params['post_int']:.2f}, "
              f"TOT level={m.params['post_int'] * scale:.2f}")

    print("\nITS analysis complete.")