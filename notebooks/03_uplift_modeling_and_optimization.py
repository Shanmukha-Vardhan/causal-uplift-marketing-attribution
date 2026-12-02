"""
03_uplift_modeling_and_optimization.py
Phase 6: Causal ML Uplift Modeling, Qini Evaluation, & Prescriptive Budget Optimization
1. Feature Engineering & Stratified 70/30 Train/Test Split
2. Propensity Baseline vs. Causal Meta-Learners (S-Learner, T-Learner, X-Learner)
3. Multi-Arm Optimal Creative Assignment (Mens vs. Womens vs. Control)
4. Qini Curves, AUUC, & 4 Uplift Quadrants (Persuadables, Sure Things, Lost Causes, Sleeping Dogs)
5. Prescriptive Profit & Budget Allocation Optimization
6. Export Scored Holdout & Full Population for Minimalist B&W Simulator
"""

import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
FIG_DIR = "project_2/reports/figures"
os.makedirs(FIG_DIR, exist_ok=True)

print("=" * 75)
print("    PHASE 6: CAUSAL UPLIFT MODELING & PRESCRIPTIVE OPTIMIZATION")
print("=" * 75)

# 1. Load cleaned dataset
conn = sqlite3.connect("project_2/data/marketing_uplift.db")
df = pd.read_sql_query("SELECT * FROM campaigns", conn)
conn.close()

# Feature Engineering (strictly pre-treatment covariates)
df["is_dual_buyer"] = ((df["mens"] == 1) & (df["womens"] == 1)).astype(int)
df["log_history"] = np.log1p(df["history"])
df["spend_velocity"] = df["history"] / (df["recency"] + 1.0)

df_encoded = pd.get_dummies(
    df,
    columns=["zip_code", "channel"],
    drop_first=False,
    dtype=float
)

feature_cols = [
    "recency", "history", "log_history", "spend_velocity",
    "mens", "womens", "is_dual_buyer", "newbie",
    "zip_code_Rural", "zip_code_Suburban", "zip_code_Urban",
    "channel_Multichannel", "channel_Phone", "channel_Web"
]

# Target outcome for uplift modeling: 'visit' (16.7% treat vs 10.6% ctrl -> strong signal-to-noise)
strat_key = df_encoded["segment"] + "_" + df_encoded["visit"].astype(str)
train_idx, test_idx = train_test_split(
    df_encoded.index, test_size=0.30, random_state=42, stratify=strat_key
)

train_df = df_encoded.loc[train_idx].copy()
test_df = df_encoded.loc[test_idx].copy()

X_train = train_df[feature_cols].values
T_train = train_df["treatment"].values
Y_train = train_df["visit"].values

X_test = test_df[feature_cols].values
T_test = test_df["treatment"].values
Y_test = test_df["visit"].values

print(f"Train Set: {len(train_df):,} | Holdout Test Set: {len(test_df):,}")

# =====================================================================
# PART A: PROPENSITY BASELINE VS. CAUSAL META-LEARNERS (S, T, X)
# =====================================================================
# 1. Propensity Baseline: P(Y=1 | X) ignoring treatment
prop_model = HistGradientBoostingClassifier(max_iter=120, max_depth=4, min_samples_leaf=50, random_state=42)
prop_model.fit(X_train, Y_train)
score_propensity = prop_model.predict_proba(X_test)[:, 1]

# 2. S-Learner: Single model with treatment as a feature
X_train_s = np.column_stack([X_train, T_train])
s_model = HistGradientBoostingClassifier(max_iter=150, max_depth=5, min_samples_leaf=40, random_state=42)
s_model.fit(X_train_s, Y_train)

X_test_s1 = np.column_stack([X_test, np.ones(len(X_test))])
X_test_s0 = np.column_stack([X_test, np.zeros(len(X_test))])
tau_s = s_model.predict_proba(X_test_s1)[:, 1] - s_model.predict_proba(X_test_s0)[:, 1]

# 3. T-Learner: Separate models for Treatment (T=1) and Control (T=0)
mu1_model = HistGradientBoostingClassifier(max_iter=120, max_depth=4, min_samples_leaf=60, random_state=42)
mu0_model = HistGradientBoostingClassifier(max_iter=120, max_depth=4, min_samples_leaf=60, random_state=42)
mu1_model.fit(X_train[T_train == 1], Y_train[T_train == 1])
mu0_model.fit(X_train[T_train == 0], Y_train[T_train == 0])

mu1_test = mu1_model.predict_proba(X_test)[:, 1]
mu0_test = mu0_model.predict_proba(X_test)[:, 1]
tau_t = mu1_test - mu0_test

# 4. X-Learner: Counterfactual imputation + propensity weighting
d1_train = Y_train[T_train == 1] - mu0_model.predict_proba(X_train[T_train == 1])[:, 1]
d0_train = mu1_model.predict_proba(X_train[T_train == 0])[:, 1] - Y_train[T_train == 0]

tau1_reg = HistGradientBoostingRegressor(max_iter=100, max_depth=3, min_samples_leaf=80, random_state=42)
tau0_reg = HistGradientBoostingRegressor(max_iter=100, max_depth=3, min_samples_leaf=80, random_state=42)
tau1_reg.fit(X_train[T_train == 1], d1_train)
tau0_reg.fit(X_train[T_train == 0], d0_train)

e_prop = T_train.mean()  # In RCT, constant ~0.667
tau_x = e_prop * tau0_reg.predict(X_test) + (1.0 - e_prop) * tau1_reg.predict(X_test)

# =====================================================================
# PART B: QINI CURVE & AUUC EVALUATION (OUT-OF-SAMPLE)
# =====================================================================
def compute_qini_curve(y_true, t_true, scores, n_bins=20):
    """Compute cumulative incremental gains (Qini curve) across population bins."""
    eval_df = pd.DataFrame({"y": y_true, "t": t_true, "score": scores})
    eval_df = eval_df.sort_values("score", ascending=False).reset_index(drop=True)
    n_total = len(eval_df)
    n_t_total = eval_df["t"].sum()
    n_c_total = n_total - n_t_total

    fractions = np.linspace(0.0, 1.0, n_bins + 1)
    qini_vals = [0.0]
    random_vals = [0.0]

    for frac in fractions[1:]:
        k = int(round(frac * n_total))
        sub = eval_df.iloc[:k]
        nt = sub["t"].sum()
        nc = len(sub) - nt
        yt = sub[sub["t"] == 1]["y"].sum()
        yc = sub[sub["t"] == 0]["y"].sum()
        inc_gains = (yt - yc * (nt / nc)) if (nt > 0 and nc > 0) else 0.0
        qini_vals.append(inc_gains)
        random_vals.append(frac * (eval_df[eval_df["t"] == 1]["y"].sum() - eval_df[eval_df["t"] == 0]["y"].sum() * (n_t_total / n_c_total)))

    auuc = np.trapezoid(np.array(qini_vals) - np.array(random_vals), fractions)
    return fractions, np.array(qini_vals), np.array(random_vals), auuc

models_eval = {
    "X-Learner (Causal ML)": tau_x,
    "S-Learner (Causal ML)": tau_s,
    "T-Learner (Causal ML)": tau_t,
    "Propensity Baseline": score_propensity,
}

print("\n--- OUT-OF-SAMPLE QINI EVALUATION (HOLDOUT TEST SET, N=19,200) ---")
qini_results = {}
for name, scores in models_eval.items():
    fracs, q_vals, r_vals, auuc = compute_qini_curve(Y_test, T_test, scores)
    qini_results[name] = (fracs, q_vals, r_vals, auuc)
    top30_idx = np.argsort(-scores)[:int(0.30 * len(scores))]
    t_sub, y_sub = T_test[top30_idx], Y_test[top30_idx]
    top30_lift = (y_sub[t_sub == 1].mean() - y_sub[t_sub == 0].mean()) * 100
    print(f"  {name:24s} | Qini Uplift Score (AUUC vs Rand): {auuc:+7.2f} | Top-30% Visit Lift: {top30_lift:+.2f} pp")

# =====================================================================
# PART C: MULTI-ARM OPTIMAL CREATIVE POLICY & 4 UPLIFT QUADRANTS
# =====================================================================
arm_models_visit = {}
for arm in ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]:
    mask = (train_df["segment"] == arm).values
    m_v = HistGradientBoostingClassifier(max_iter=100, max_depth=4, min_samples_leaf=60, random_state=42)
    m_v.fit(X_train[mask], train_df.loc[mask, "visit"].values)
    arm_models_visit[arm] = m_v

p_visit_ctrl = arm_models_visit["No E-Mail"].predict_proba(X_test)[:, 1]
p_visit_mens = arm_models_visit["Mens E-Mail"].predict_proba(X_test)[:, 1]
p_visit_womens = arm_models_visit["Womens E-Mail"].predict_proba(X_test)[:, 1]

lift_mens_visit = p_visit_mens - p_visit_ctrl
lift_womens_visit = p_visit_womens - p_visit_ctrl

test_df["tau_x_visit"] = tau_x
test_df["propensity_visit"] = score_propensity
test_df["baseline_visit_prob"] = mu0_test
test_df["lift_mens_visit"] = lift_mens_visit
test_df["lift_womens_visit"] = lift_womens_visit
test_df["best_arm"] = np.where(
    (lift_mens_visit <= 0) & (lift_womens_visit <= 0), "No E-Mail (Suppress)",
    np.where(lift_mens_visit >= lift_womens_visit, "Mens E-Mail", "Womens E-Mail")
)

q_high = np.quantile(tau_x, 0.65)
q_low = np.quantile(tau_x, 0.15)
med_base = np.median(mu0_test)
def assign_quadrant(row):
    tau = row["tau_x_visit"]
    base = row["baseline_visit_prob"]
    if tau >= q_high:
        return "1. Persuadables"
    elif tau <= q_low:
        return "4. Low-Lift / Sleeping Dogs"
    elif base >= med_base:
        return "2. Sure Things"
    else:
        return "3. Lost Causes"

test_df["uplift_quadrant"] = test_df.apply(assign_quadrant, axis=1)

print("\n--- 4 UPLIFT QUADRANTS ON HOLDOUT SET (ACTUAL OBSERVED LIFT) ---")
quad_rows = []
for q, grp in test_df.groupby("uplift_quadrant"):
    t1 = grp[grp["treatment"] == 1]
    t0 = grp[grp["treatment"] == 0]
    obs_visit_lift = (t1["visit"].mean() - t0["visit"].mean()) * 100
    obs_conv_lift = (t1["conversion"].mean() - t0["conversion"].mean()) * 100
    obs_spend_lift = t1["spend"].mean() - t0["spend"].mean()
    quad_rows.append({
        "Quadrant": q,
        "Customers": len(grp),
        "Share_Pct": round(len(grp) * 100 / len(test_df), 1),
        "Ctrl_Visit_Pct": round(t0["visit"].mean() * 100, 2),
        "Treat_Visit_Pct": round(t1["visit"].mean() * 100, 2),
        "Actual_Visit_Lift_pp": round(obs_visit_lift, 2),
        "Actual_Conv_Lift_pp": round(obs_conv_lift, 2),
        "Actual_Spend_Lift_USD": round(obs_spend_lift, 2),
    })
quad_df = pd.DataFrame(quad_rows).sort_values("Quadrant")
print(quad_df.to_string(index=False))

# =====================================================================
# PART D: PRESCRIPTIVE BUDGET & PROFIT OPTIMIZATION
# =====================================================================
print("\n" + "=" * 75)
print("      PART D: PRESCRIPTIVE CAMPAIGN PROFIT & BUDGET OPTIMIZATION")
print("=" * 75)

TOUCH_COST = 0.25
GROSS_MARGIN = 0.50

def simulate_profit_curve(eval_df, rank_col, touch_cost=TOUCH_COST, margin=GROSS_MARGIN, steps=20):
    sorted_df = eval_df.sort_values(rank_col, ascending=False).reset_index(drop=True)
    n = len(sorted_df)
    pcts = np.linspace(0.05, 1.0, steps)
    results = []
    for p in pcts:
        k = int(round(p * n))
        sub = sorted_df.iloc[:k]
        t1 = sub[sub["treatment"] == 1]
        t0 = sub[sub["treatment"] == 0]
        if len(t1) > 0 and len(t0) > 0:
            inc_spend_per_user = t1["spend"].mean() - t0["spend"].mean()
            inc_gross_margin = inc_spend_per_user * margin * k
            total_cost = touch_cost * k
            net_profit = inc_gross_margin - total_cost
        else:
            net_profit = 0.0
            total_cost = 0.0
        results.append({
            "pct_targeted": round(p * 100, 1),
            "customers_targeted": k,
            "campaign_cost": round(total_cost, 2),
            "net_profit": round(net_profit, 2)
        })
    return pd.DataFrame(results)

prof_uplift = simulate_profit_curve(test_df, "tau_x_visit")
prof_prop = simulate_profit_curve(test_df, "propensity_visit")

opt_uplift_row = prof_uplift.loc[prof_uplift["net_profit"].idxmax()]
blanket_row = prof_uplift.iloc[-1]
prop_at_opt = prof_prop[prof_prop["pct_targeted"] == opt_uplift_row["pct_targeted"]].iloc[0]

print(f"Economic Params: Touch Cost = ${TOUCH_COST:.2f}/customer | Gross Margin = {GROSS_MARGIN*100:.0f}%")
print(f"  1. Blanket Send (100% Base)        -> Cost: ${blanket_row['campaign_cost']:,.2f} | Net Profit: ${blanket_row['net_profit']:,.2f}")
print(f"  2. Propensity Top {opt_uplift_row['pct_targeted']:.0f}%             -> Cost: ${prop_at_opt['campaign_cost']:,.2f} | Net Profit: ${prop_at_opt['net_profit']:,.2f}")
print(f"  3. Causal Uplift Optimal ({opt_uplift_row['pct_targeted']:.0f}%)     -> Cost: ${opt_uplift_row['campaign_cost']:,.2f} | Net Profit: ${opt_uplift_row['net_profit']:,.2f}")

# =====================================================================
# PART E: GENERATE PUBLICATION-QUALITY MONOCHROME FIGURES
# =====================================================================
plt.figure(figsize=(9, 6))
styles = {
    "X-Learner (Causal ML)": ("#000000", "-", 2.6),
    "S-Learner (Causal ML)": ("#404040", "--", 2.0),
    "T-Learner (Causal ML)": ("#737373", "-.", 1.8),
    "Propensity Baseline": ("#a3a3a3", ":", 2.0),
}
for name, (fracs, q_vals, r_vals, auuc) in qini_results.items():
    col, ls, lw = styles[name]
    plt.plot(fracs * 100, q_vals, color=col, linestyle=ls, linewidth=lw, label=f"{name} (AUUC = {auuc:+.1f})")

fracs, _, r_vals, _ = qini_results["X-Learner (Causal ML)"]
plt.plot(fracs * 100, r_vals, color="#d4d4d4", linestyle="-", linewidth=1.5, label="Random Targeting (Baseline)")

plt.xlabel("% of Customer Base Targeted (Ranked by Score)", fontsize=11, fontweight="bold")
plt.ylabel("Cumulative Incremental Site Visits", fontsize=11, fontweight="bold")
plt.title("Qini Curve Comparison: Causal Uplift vs. Propensity Modeling", fontsize=13, fontweight="bold", pad=12)
plt.legend(loc="lower right", frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "03_qini_uplift_curves.png"), dpi=300)
plt.close()

plt.figure(figsize=(9, 5.5))
bar_colors = ["#000000", "#525252", "#a3a3a3", "#d4d4d4"]
bars = plt.bar(quad_df["Quadrant"], quad_df["Actual_Visit_Lift_pp"], color=bar_colors, edgecolor="#000000", linewidth=0.9)
plt.axhline(0, color="#000000", linewidth=1)
plt.ylabel("Actual Observed Visit Lift (pp)", fontsize=11, fontweight="bold")
plt.title("Out-of-Sample Validation: Actual Causal Lift Across Uplift Quadrants", fontsize=12, fontweight="bold", pad=12)
for bar, val in zip(bars, quad_df["Actual_Visit_Lift_pp"]):
    y_pos = val + 0.25 if val >= 0 else val - 0.65
    plt.text(bar.get_x() + bar.get_width()/2, y_pos, f"{val:+.2f} pp", ha="center", fontweight="bold", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "04_uplift_quadrants_distribution.png"), dpi=300)
plt.close()

plt.figure(figsize=(9.5, 5.5))
plt.plot(prof_uplift["pct_targeted"], prof_uplift["net_profit"], color="#000000", linewidth=2.5, marker="o", markersize=4, label="Causal Uplift Targeting (X-Learner)")
plt.plot(prof_prop["pct_targeted"], prof_prop["net_profit"], color="#737373", linestyle="--", linewidth=2.0, label="Traditional Propensity Targeting")
plt.axvline(opt_uplift_row["pct_targeted"], color="#000000", linestyle=":", linewidth=1.5,
            label=f"Optimal Cutoff ({opt_uplift_row['pct_targeted']:.0f}% Targeted = ${opt_uplift_row['net_profit']:,.0f})")
plt.axhline(0, color="#a3a3a3", linewidth=1)
plt.xlabel("% of Customer Base Targeted", fontsize=11, fontweight="bold")
plt.ylabel("Net Incremental Profit ($)", fontsize=11, fontweight="bold")
plt.title("Prescriptive Optimization: Net Campaign Profit vs. Targeting Depth", fontsize=13, fontweight="bold", pad=12)
plt.legend(loc="best", frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "05_prescriptive_profit_curve.png"), dpi=300)
plt.close()

# =====================================================================
# PART F: EXPORT SCORED HOLDOUT DATASET FOR SIMULATOR & SQLITE
# =====================================================================
EXPORT_CSV = "project_2/data/processed/uplift_scored_customers.csv"
export_cols = [
    "customer_id", "recency", "history", "history_segment", "mens", "womens",
    "newbie", "segment", "treatment", "visit", "conversion", "spend",
    "tau_x_visit", "propensity_visit", "baseline_visit_prob",
    "lift_mens_visit", "lift_womens_visit", "best_arm", "uplift_quadrant"
]
test_df[export_cols].to_csv(EXPORT_CSV, index=False)

conn = sqlite3.connect("project_2/data/marketing_uplift.db")
test_df[export_cols].to_sql("uplift_scored", conn, if_exists="replace", index=False)
conn.close()

print(f"\n[DONE] Scored holdout exported to {EXPORT_CSV} & SQLite table 'uplift_scored'")
print(f"[DONE] Figures saved to {FIG_DIR}")
