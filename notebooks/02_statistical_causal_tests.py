"""
02_statistical_causal_tests.py
Phase 5: Statistical & Causal Hypothesis Testing
1. Two-proportion Z-tests for Visit & Conversion Lift (Overall, Mens vs Control, Womens vs Control, Mens vs Womens)
2. Welch's t-test & 95% Confidence Intervals for Incremental Spend
3. Heterogeneous Treatment Effect (HTE) Significance across Channel & Buyer Affinity
4. Generate publication-quality figures in project_2/reports/figures/
"""

import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
FIG_DIR = "project_2/reports/figures"
os.makedirs(FIG_DIR, exist_ok=True)

conn = sqlite3.connect("project_2/data/marketing_uplift.db")
df = pd.read_sql_query("SELECT * FROM campaigns", conn)
conn.close()

# Create buyer_affinity label
def get_affinity(row):
    if row["mens"] == 1 and row["womens"] == 0:
        return "Mens-Only Buyer"
    elif row["mens"] == 0 and row["womens"] == 1:
        return "Womens-Only Buyer"
    elif row["mens"] == 1 and row["womens"] == 1:
        return "Dual-Category Buyer"
    return "Other"

df["buyer_affinity"] = df.apply(get_affinity, axis=1)

def two_prop_ztest(success_a, n_a, success_b, n_b):
    p_a = success_a / n_a
    p_b = success_b / n_b
    p_pool = (success_a + success_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = (p_a - p_b) / se if se > 0 else 0.0
    p_val = 2 * (1 - stats.norm.cdf(abs(z)))
    # 95% CI for difference (unpooled SE)
    se_diff = np.sqrt((p_a * (1 - p_a) / n_a) + (p_b * (1 - p_b) / n_b))
    ci_low = (p_a - p_b) - 1.96 * se_diff
    ci_high = (p_a - p_b) + 1.96 * se_diff
    return p_a, p_b, p_a - p_b, ci_low, ci_high, z, p_val

print("=" * 75)
print("      PHASE 5: STATISTICAL & CAUSAL HYPOTHESIS TESTING (RCT)")
print("=" * 75)

ctrl = df[df["segment"] == "No E-Mail"]
mens = df[df["segment"] == "Mens E-Mail"]
womens = df[df["segment"] == "Womens E-Mail"]
treat = df[df["treatment"] == 1]

comparisons = [
    ("H1: Overall Email vs. Control (Visit)", treat, ctrl, "visit"),
    ("H2: Overall Email vs. Control (Conversion)", treat, ctrl, "conversion"),
    ("H3: Mens E-Mail vs. Control (Conversion)", mens, ctrl, "conversion"),
    ("H4: Womens E-Mail vs. Control (Conversion)", womens, ctrl, "conversion"),
    ("H5: Mens E-Mail vs. Womens E-Mail (Conversion)", mens, womens, "conversion"),
    ("H6: Mens E-Mail vs. Womens E-Mail (Visit)", mens, womens, "visit"),
]

for label, grp_a, grp_b, metric in comparisons:
    p_a, p_b, diff, ci_l, ci_h, z, p_val = two_prop_ztest(
        grp_a[metric].sum(), len(grp_a), grp_b[metric].sum(), len(grp_b)
    )
    print(f"\n{label}")
    print(f"  Group A: {p_a*100:.2f}% | Group B: {p_b*100:.2f}% | Diff: {diff*100:+.2f} pp (95% CI: [{ci_l*100:+.2f}, {ci_h*100:+.2f}] pp)")
    print(f"  Z-stat: {z:.3f} | p-value: {p_val:.4e} -> {'SIGNIFICANT (p < 0.05)' if p_val < 0.05 else 'NOT SIGNIFICANT'}")

# Welch's t-test on Spend
print("\n--- SPEND LIFT HYPOTHESIS TESTS (WELCH'S T-TEST) ---")
for label, grp_a, grp_b in [
    ("H7: Overall Email vs. Control (Spend)", treat, ctrl),
    ("H8: Mens E-Mail vs. Control (Spend)", mens, ctrl),
    ("H9: Mens E-Mail vs. Womens E-Mail (Spend)", mens, womens),
]:
    t_stat, p_val = stats.welch_ttest(grp_a["spend"], grp_b["spend"]) if hasattr(stats, "welch_ttest") else stats.ttest_ind(grp_a["spend"], grp_b["spend"], equal_var=False)
    diff = grp_a["spend"].mean() - grp_b["spend"].mean()
    se = np.sqrt(grp_a["spend"].var(ddof=1)/len(grp_a) + grp_b["spend"].var(ddof=1)/len(grp_b))
    ci_l, ci_h = diff - 1.96 * se, diff + 1.96 * se
    print(f"\n{label}")
    print(f"  Mean A: ${grp_a['spend'].mean():.2f} | Mean B: ${grp_b['spend'].mean():.2f} | Diff: ${diff:+.2f} (95% CI: [${ci_l:+.2f}, ${ci_h:+.2f}])")
    print(f"  t-stat: {t_stat:.3f} | p-value: {p_val:.4e} -> {'SIGNIFICANT' if p_val < 0.05 else 'NOT SIGNIFICANT'}")

# --- FIGURE 1: Treatment Arm Lift with 95% Confidence Intervals ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
arms = ["No E-Mail", "Womens E-Mail", "Mens E-Mail"]
colors = ["#95a5a6", "#555555", "#111111"]

for idx, (col, title, mult) in enumerate([
    ("visit", "Site Visit Rate (%)", 100),
    ("conversion", "Purchase Conversion Rate (%)", 100),
    ("spend", "Mean Spend per Customer ($)", 1),
]):
    means, cis = [], []
    for arm in arms:
        sub = df[df["segment"] == arm][col] * mult
        means.append(sub.mean())
        cis.append(1.96 * sub.std(ddof=1) / np.sqrt(len(sub)))
    bars = axes[idx].bar(arms, means, yerr=cis, capsize=5, color=colors, edgecolor="#000000", linewidth=0.8)
    axes[idx].set_title(title, fontsize=12, fontweight="bold")
    axes[idx].tick_params(axis="x", rotation=12)
    for bar, m in zip(bars, means):
        fmt = f"{m:.2f}%" if mult == 100 else f"${m:.2f}"
        axes[idx].text(bar.get_x() + bar.get_width()/2, m + (max(cis)*1.25), fmt,
                       ha="center", va="bottom", fontsize=10, fontweight="bold")

plt.suptitle("Randomized Experiment Outcomes by Campaign Arm (with 95% CI)", fontsize=14, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_treatment_lift_ci.png"), dpi=300, bbox_inches="tight")
plt.close()

# --- FIGURE 2: Category Affinity x Campaign Arm Uplift Heatmap ---
pivot_conv = df.pivot_table(index="buyer_affinity", columns="segment", values="conversion", aggfunc="mean") * 100
pivot_conv = pivot_conv[["No E-Mail", "Womens E-Mail", "Mens E-Mail"]]

# Compute lift over No E-Mail
lift_matrix = pivot_conv.sub(pivot_conv["No E-Mail"], axis=0)[["Womens E-Mail", "Mens E-Mail"]]
lift_matrix.columns = ["Womens E-Mail Lift (pp)", "Mens E-Mail Lift (pp)"]

plt.figure(figsize=(8, 5))
sns.heatmap(lift_matrix, annot=True, fmt="+.2f", cmap="Greys", linewidths=1, linecolor="#222222",
            annot_kws={"size": 12, "weight": "bold"})
plt.title("Heterogeneous Treatment Effect: Conversion Lift (pp) by Buyer Affinity", fontsize=12, fontweight="bold", pad=12)
plt.ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "02_category_affinity_heatmap.png"), dpi=300, bbox_inches="tight")
plt.close()

print(f"\n[DONE] Figures saved to {FIG_DIR}")
