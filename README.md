# The Effect of Apple's Intelligent Tracking Prevention on E-Commerce Performance Metrics

A causal inference study using **Interrupted Time Series (ITS)** and **Difference-in-Differences (DiD)** to estimate how Apple's ITP expansion in September 2020 distorted web analytics metrics for an e-commerce platform.

## Overview

When Apple released iOS 14 in September 2020, it extended Intelligent Tracking Prevention (ITP) from Safari to *all* browsers on iOS. This meant that Chrome, Firefox, and other browsers on iPhones, which were previously unaffected, suddenly had their cookies capped at seven days and cross-site tracking blocked entirely.

This project treats that policy rollout as a **natural experiment** and asks:

> *Did the ITP expansion cause measurable shifts in how new vs. returning visitors and leads are recorded?*

The short answer: **yes**. The DiD analysis identified a statistically significant decline of ~25.6 new leads per week (p < 0.001) among iOS non-Safari users relative to non-iOS mobile users. ITS models revealed an immediate drop in new page views followed by a strong upward rebound, consistent with cookie-expiration-driven misclassification of returning visitors as "new."

## Key Findings

| Method | Outcome | Estimate | p-value |
|--------|---------|----------|---------|
| ITS (iOS non-Safari) | New Page Views - level shift | −328.45 | 0.025 |
| ITS (iOS non-Safari) | New Page Views - trend change | +94.25/wk | < 0.001 |
| ITS (iOS non-Safari) | New Leads - level shift | +5.84 | 0.006 |
| DiD (iOS non-Safari vs. non-iOS) | New Leads | −25.56 | < 0.001 |
| DiD w/ Week FE | New Leads | −25.56 | < 0.001 |

Treatment-on-the-treated estimates (scaled by 34% iOS 14 adoption at intervention) suggest effects were ~2.9× larger among fully exposed users.

## Methods

**Interrupted Time Series (ITS)** 
Two specifications: a single-interruption model for iOS non-Safari browsers (newly exposed group) and a two-interruption model for all iOS users capturing both the March 2020 Safari 13.1 update and the September 2020 iOS 14 release.

**Difference-in-Differences (DiD)** 
Compares iOS non-Safari (treated) to non-iOS mobile users (control) under the parallel trends assumption. iOS Safari users are excluded from the DiD panel since they were already subject to ITP before iOS 14 and are neither cleanly treated nor untreated. Estimated with and without week fixed effects using HC1 robust standard errors.

Intervention dates correspond to policy release weeks (Safari 13.1: March 24, 2020; iOS 14: September 20, 2020). Because iOS 14 adoption was gradual (~34% at launch), ITT estimates are scaled to treatment-on-the-treated (TOT) values.

## Repository Structure

```
├── data/                       # Raw data (not included - see note below)
├── notebooks/
│   ├── 01_interrupted_time_series.ipynb   # ITS walkthrough with commentary
│   └── 02_difference_in_differences.ipynb # DiD walkthrough with commentary
├── src/
│   ├── its_analysis.py         # ITS models and aggregation
│   ├── did_analysis.py         # DiD panel construction and estimation
│   └── main_analysis.py        # End-to-end pipeline orchestration
├── reports/
│   └── ITP Effect Report.pdf   # Full written report with appendix
├── figures/                    # Generated plots (created by running the pipeline)
├── results/                    # Summary tables (created by running the pipeline)
├── requirements.txt
└── README.md
```

> **Data note:** The underlying dataset contains proprietary web analytics data and is not included in this repository. See `data/README.md` for a description of the schema. The analysis code, report, and methodology are fully documented.

## Setup & Reproduction
```bash
# Clone and install dependencies
git clone https://github.com/<your-username>/itp-impact-analysis.git
cd itp-impact-analysis
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Place your data file in data/ and run the full pipeline
python3 -m src.main_analysis

# Or run individual notebooks from the notebooks/ directory
```

## Tools & Libraries

- **Python 3.13**
- Data wrangling: pandas, NumPy
- OLS regression (ITS and DiD): statsmodels
- Visualisation: matplotlib
- Robust standard errors (HC1) for all DiD models

## Limitations

- Pre-intervention trends show non-linearity (likely COVID-19 effects), weakening standalone ITS validity, hence the complementary DiD design
- Misclassification is inferred from metric patterns, not directly observed at the user level
- Partial iOS 14 adoption during rollout dilutes aggregate ITT estimates
- No ad spend or campaign data available to separate measurement distortion from real behavioral effects