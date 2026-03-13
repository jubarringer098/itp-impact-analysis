"""
ITP Impact Study: Difference-in-Differences (DiD) Analysis

This module estimates causal treatment effects by comparing treated groups
(iOS non-Safari) against control groups (non-iOS mobile) before and after
the September 2020 ITP expansion.

Treatment/control definitions:
    - Main DiD: iOS non-Safari (treatment) vs. non-iOS mobile (control)
      iOS Safari excluded (already subject to ITP, not cleanly treated or untreated)
    - Supplementary: Non-Safari on iOS (treatment) vs. Safari on iOS (control)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


# Plot configuration

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


# Constants

INTERVENTION_DATE = pd.to_datetime("2020-09-20")

MOBILE_OS = [
    "Apple iOS", "Google Android", "Microsoft Windows Phone/Mobile",
    "Blackberry", "Samsung", "Nokia", "Symbian",
]

OUTCOMES = ["pvnew", "pvret", "leadnew", "leadret"]
LABELS = ["New Page Views", "Returning Page Views", "New Leads", "Returning Leads"]



# Data loading and preparation
def load_and_prepare_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["week"] = pd.to_datetime(df["week"])
    df = df.sort_values("week")

    df["is_ios"] = df["operating_system"] == "Apple iOS"
    df["is_safari"] = df["browser"] == "Apple"
    df["is_ios_nonsafari"] = df["is_ios"] & ~df["is_safari"]
    df["is_mobile"] = df["operating_system"].isin(MOBILE_OS)

    return df


# Panel construction
# Build main DiD panel
def build_main_panel(df: pd.DataFrame) -> pd.DataFrame:

    mobile_df = df[df["is_mobile"]].copy()

    ios_safari = mobile_df["is_ios"] & mobile_df["is_safari"]
    mobile_df = mobile_df[~ios_safari].copy()

    mobile_df["device_type"] = np.where(
        mobile_df["is_ios_nonsafari"], "iOS Non-Safari", "Non-iOS Mobile"
    )

    panel = (
        mobile_df
        .groupby(["week", "device_type"])[["pvnew", "pvret", "leadnew", "leadret"]]
        .sum()
        .reset_index()
    )

    panel["treatment"] = (panel["device_type"] == "iOS Non-Safari").astype(int)
    panel["intervention"] = (panel["week"] >= INTERVENTION_DATE).astype(int)
    panel["did"] = panel["treatment"] * panel["intervention"]

    return panel

# Build suplementary panel
def build_ios_browser_panel(df: pd.DataFrame) -> pd.DataFrame:

    ios_df = df[df["is_ios"]].copy()

    panel = (
        ios_df
        .groupby(["week", "is_safari"])[["pvnew", "pvret", "leadnew", "leadret"]]
        .sum()
        .reset_index()
    )

    # Non-Safari = treatment (newly exposed), Safari = control (already had ITP)
    panel["treatment"] = (~panel["is_safari"]).astype(int)
    panel["intervention"] = (panel["week"] >= INTERVENTION_DATE).astype(int)
    panel["did"] = panel["treatment"] * panel["intervention"]

    return panel


# DiD estimation
# Basic DiD
def run_basic_did(panel, outcome_var):
    return smf.ols(
        f"{outcome_var} ~ treatment + intervention + did",
        data=panel,
    ).fit(cov_type="HC1")

# DiD with fixed effects
def run_fe_did(panel, outcome_var):
    panel = panel.copy()
    panel["week_str"] = panel["week"].astype(str)
    return smf.ols(
        f"{outcome_var} ~ C(device_type) + C(week_str) + did",
        data=panel,
    ).fit(cov_type="HC1")


# Visualisation
# Plot parallel trends 
def plot_parallel_trends(panel, intervention_date=INTERVENTION_DATE):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, outcome, label in zip(axes.flat, OUTCOMES, LABELS):
        for device, style in [("iOS Non-Safari", "o-"), ("Non-iOS Mobile", "s--")]:
            subset = panel[panel["device_type"] == device]
            ax.plot(subset["week"], subset[outcome], style, markersize=3, label=device)
        ax.axvline(x=intervention_date, color="red", linestyle="--", alpha=0.7, label="iOS 14")
        ax.set_title(label)
        ax.set_ylabel(outcome)
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=8)

    fig.suptitle("Parallel Trends: iOS Non-Safari vs. Non-iOS Mobile", fontsize=14, y=1.02)
    fig.tight_layout()
    return fig



# Standalone execution
if __name__ == "__main__":
    df = load_and_prepare_data("data/ACI Data Pull Browser and OS Combined By WEEK.csv")

    # Main DiD: iOS non-Safari vs. non-iOS mobile
    panel = build_main_panel(df)

    print("=" * 70)
    print("BASIC DiD: iOS Non-Safari vs. Non-iOS Mobile")
    print("=" * 70)
    basic_results = {}
    for outcome, label in zip(OUTCOMES, LABELS):
        print(f"\n=== {label} ===")
        model = run_basic_did(panel, outcome)
        basic_results[outcome] = model
        print(f"  DiD = {model.params['did']:.2f}  (SE={model.bse['did']:.2f}, p={model.pvalues['did']:.3f})")

    print("\n" + "=" * 70)
    print("DiD WITH WEEK FIXED EFFECTS")
    print("=" * 70)
    for outcome, label in zip(OUTCOMES, LABELS):
        model = run_fe_did(panel, outcome)
        print(f"  {label}: DiD = {model.params['did']:.2f}  "
              f"(SE={model.bse['did']:.2f}, p={model.pvalues['did']:.3f})")

    # Supplementary: Safari vs. non-Safari on iOS
    print("\n" + "=" * 70)
    print("SUPPLEMENTARY: Safari vs. Non-Safari on iOS")
    print("=" * 70)
    ios_panel = build_ios_browser_panel(df)
    for outcome, label in zip(OUTCOMES, LABELS):
        model = run_basic_did(ios_panel, outcome)
        sig = "***" if model.pvalues["did"] < 0.01 else "**" if model.pvalues["did"] < 0.05 else ""
        print(f"  {label:30s} DiD = {model.params['did']:>10.2f}  "
              f"(p={model.pvalues['did']:.3f}) {sig}")

    # Parallel trends plot
    fig = plot_parallel_trends(panel)
    fig.savefig("figures/parallel_trends.png", dpi=150)
    plt.close(fig)

    print("\nDiD analysis complete.")