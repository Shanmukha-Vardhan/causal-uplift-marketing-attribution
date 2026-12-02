"""
01_ingest_audit_balance.py
Phase 2 & 3: Data Ingestion, Cleaning, Randomization Balance Audit (SMD),
and SQLite Database Creation for Causal Uplift Modeling.
"""

import os
import sqlite3
import numpy as np
import pandas as pd

RAW_CSV = "project_2/data/raw/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
CLEAN_CSV = "project_2/data/processed/hillstrom_cleaned.csv"
DB_PATH = "project_2/data/marketing_uplift.db"

print("=" * 70)
print("   PHASE 2 & 3: INGESTION, CLEANING & RANDOMIZATION BALANCE AUDIT")
print("=" * 70)

df = pd.read_csv(RAW_CSV)
print(f"Raw Dataset Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Missing Values:\n{df.isna().sum()[df.isna().sum() > 0]}")
if df.isna().sum().sum() == 0:
    print(" -> Zero missing values detected.")

# Check exact duplicate rows (note: in customer-level data without IDs, identical feature/outcome combos can occur naturally)
dup_count = df.duplicated().sum()
print(f"Identical Feature+Outcome Rows: {dup_count:,} ({dup_count/len(df)*100:.2f}%)")

# Clean spelling quirk in zip_code ('Surburban' -> 'Suburban')
df["zip_code"] = df["zip_code"].replace({"Surburban": "Suburban"})

# Add explicit customer_id surrogate key for SQL & tracking
df.insert(0, "customer_id", np.arange(1, len(df) + 1))

# Create binary treatment indicator: 1 = Received Email (Mens or Womens), 0 = No E-Mail
df["treatment"] = (df["segment"] != "No E-Mail").astype(int)

# Numeric history_segment rank (1 to 7) for clean sorting
df["history_segment_rank"] = df["history_segment"].str.extract(r"^(\d+)\)").astype(int)

print("\n--- TREATMENT ARM DISTRIBUTION ---")
arm_counts = df["segment"].value_counts()
for arm, cnt in arm_counts.items():
    print(f"  {arm:15s}: {cnt:,} ({cnt/len(df)*100:.2f}%)")

# --- COVARIATE BALANCE CHECK (STANDARDIZED MEAN DIFFERENCE) ---
print("\n--- RANDOMIZATION BALANCE AUDIT (TREATMENT vs. CONTROL) ---")
# One-hot encode categoricals for SMD check
df_bal = pd.get_dummies(
    df[["treatment", "recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]],
    columns=["zip_code", "channel"],
    drop_first=False,
)

treated = df_bal[df_bal["treatment"] == 1]
control = df_bal[df_bal["treatment"] == 0]

balance_rows = []
for col in [c for c in df_bal.columns if c != "treatment"]:
    m_t, m_c = treated[col].mean(), control[col].mean()
    s_t, s_c = treated[col].std(), control[col].std()
    pooled_sd = np.sqrt((s_t**2 + s_c**2) / 2)
    smd = (m_t - m_c) / pooled_sd if pooled_sd > 0 else 0.0
    balance_rows.append({
        "Covariate": col,
        "Control Mean": round(m_c, 4),
        "Treatment Mean": round(m_t, 4),
        "SMD": round(smd, 4),
        "Balanced (|SMD|<0.1)": "PASS" if abs(smd) < 0.1 else "FAIL"
    })

bal_df = pd.DataFrame(balance_rows)
print(bal_df.to_string(index=False))

# --- BASELINE AVERAGE TREATMENT EFFECT (ATE) ---
print("\n--- BASELINE AVERAGE TREATMENT EFFECT (ATE) BY ARM ---")
ate_summary = df.groupby("segment").agg(
    customers=("customer_id", "count"),
    visit_rate_pct=("visit", lambda x: round(x.mean() * 100, 2)),
    conversion_rate_pct=("conversion", lambda x: round(x.mean() * 100, 2)),
    avg_spend_all=("spend", lambda x: round(x.mean(), 2)),
    avg_spend_converters=("spend", lambda x: round(x[x > 0].mean(), 2) if (x > 0).any() else 0.0),
    total_revenue=("spend", lambda x: round(x.sum(), 2))
).reset_index()
print(ate_summary.to_string(index=False))

# Export cleaned CSV & SQLite DB
os.makedirs(os.path.dirname(CLEAN_CSV), exist_ok=True)
df.to_csv(CLEAN_CSV, index=False)

conn = sqlite3.connect(DB_PATH)
df.to_sql("campaigns", conn, if_exists="replace", index=False)
cursor = conn.cursor()
cursor.execute("CREATE INDEX IF NOT EXISTS idx_segment ON campaigns(segment);")
cursor.execute("CREATE INDEX IF NOT EXISTS idx_treatment ON campaigns(treatment);")
cursor.execute("CREATE INDEX IF NOT EXISTS idx_channel ON campaigns(channel);")
conn.commit()
conn.close()

print(f"\n[DONE] Saved cleaned data to {CLEAN_CSV}")
print(f"[DONE] SQLite DB ready at {DB_PATH} (table: campaigns)")
