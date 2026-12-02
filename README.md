# Marketing Attribution & Causal Uplift Modeling
### Targeting "Persuadables" Over "Sure Things" on a 64,000-Customer Randomized Experiment

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-000000?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6+-000000?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SQLite3](https://img.shields.io/badge/SQLite3-Causal_DB-000000?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Causal ML](https://img.shields.io/badge/X--Learner_AUUC-+43.51-000000?style=for-the-badge)](https://github.com/)

### GitHub Topic Tags
> `causal-inference` • `uplift-modeling` • `marketing-attribution` • `meta-learners` • `qini-curve` • `prescriptive-analytics` • `ab-testing` • `business-analytics` • `python` • `sql`

---

## Executive Summary & Stat Strip

An end-to-end Master of Science in Business Analytics (MSBA) **Causal Machine Learning & Marketing Attribution** engine built on Kevin Hillstrom's 64,000-customer 3-arm Randomized Controlled Trial (`Mens E-Mail`, `Womens E-Mail`, `No E-Mail`).

```
┌─────────────────────────┬─────────────────────────┬─────────────────────────┬─────────────────────────┐
│        64,000           │        +6.09 pp         │        +7.82 pp         │        +43.51           │
│   RCT Customers Audited │  Overall Visit Lift ATE │  Top-30% X-Learner Lift │   Qini AUUC vs Random   │
│   |SMD| < 0.009 Balance │    (p < 1e-16 Sig.)     │  (Beats Propensity)     │  Out-of-Sample Holdout  │
└─────────────────────────┴─────────────────────────┴─────────────────────────┴─────────────────────────┘
```

---

## 1. The Business Problem: Propensity vs. Causal Uplift

Traditional propensity models predict $P(Y=1 \mid X)$ — **who is most likely to buy**. That wastes budget on **Sure Things** who would have converted organically.

**Causal Uplift Modeling** estimates the **Conditional Average Treatment Effect (CATE)**:
$$\tau(x) = P(Y=1 \mid X=x, T=1) - P(Y=1 \mid X=x, T=0)$$

This partitions customers into 4 actionable quadrants: **Persuadables** (target), **Sure Things** (save budget), **Lost Causes** (ignore), and **Low-Lift / Sleeping Dogs** (suppress).

---

## 2. Key Analytical Findings

1. **Randomization Balance Verified:** All 11 pre-treatment covariates passed balance checks ($|\text{SMD}| < 0.009$).
2. **Channel Attribution:** **Multichannel** customers delivered **+0.86 pp** conversion lift and **+$1.18** incremental spend/user—nearly **3x** Phone-only buyers (+$0.40).
3. **Asymmetric Creative Fit:** Sending **Mens E-Mail** to **Dual-Category** buyers generated **+13.45 pp** visit lift and **+$1.83** spend lift, whereas sending **Womens E-Mail** to **Mens-Only** buyers yielded near-zero conversion lift (+0.06 pp).
4. **Causal Meta-Learners:** On a 19,200-customer holdout set, **X-Learner** achieved **+43.51 AUUC** (outperforming S-Learner `+8.66` and T-Learner `+18.16`) and **+7.82 pp** visit lift in the top 30% tier.

---

## 3. Repository Structure

```text
project_2/
├── data/
│   ├── raw/                  <- Hillstrom 64,000-row RCT dataset
│   ├── processed/            <- Cleaned data & X-Learner scored holdout
│   └── marketing_uplift.db   <- Indexed SQLite database
├── sql/
│   ├── 01_channel_attribution_lift.sql
│   ├── 02_category_affinity_uplift.sql
│   └── 03_spend_tier_recency_lift.sql
├── notebooks/
│   ├── 01_ingest_audit_balance.py
│   ├── 02_statistical_causal_tests.py
│   └── 03_uplift_modeling_and_optimization.py
├── dashboard/
│   ├── app.py                <- Minimalist B&W Uplift Simulator (port 5051)
│   └── templates/index.html
└── reports/
    ├── figures/              <- 5 publication-quality monochrome charts
    └── FINAL_EXECUTIVE_REPORT.md
```

---

## 4. Quickstart (Run Locally)

```bash
python3 project_2/dashboard/app.py
# Open http://127.0.0.1:5051
```
