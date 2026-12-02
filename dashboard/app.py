"""
app.py
Minimalist Black & White Causal Uplift & Attribution Simulator
Framework: Flask + Vanilla JS + Chart.js (Monochrome)
Port: 5051
"""

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

DATA_PATH = "project_2/data/processed/uplift_scored_customers.csv"
df = pd.read_csv(DATA_PATH)


@app.route("/")
def index():
    total_holdout = len(df)
    treat_df = df[df["treatment"] == 1]
    ctrl_df = df[df["treatment"] == 0]

    ate_visit_pp = round((treat_df["visit"].mean() - ctrl_df["visit"].mean()) * 100, 2)
    ate_conv_pp = round((treat_df["conversion"].mean() - ctrl_df["conversion"].mean()) * 100, 2)
    ate_spend = round(treat_df["spend"].mean() - ctrl_df["spend"].mean(), 2)

    # Quadrant summary
    quadrants = []
    for q, grp in df.groupby("uplift_quadrant"):
        t1 = grp[grp["treatment"] == 1]
        t0 = grp[grp["treatment"] == 0]
        quadrants.append({
            "name": q,
            "count": int(len(grp)),
            "share": round(len(grp) * 100 / total_holdout, 1),
            "ctrl_visit": round(t0["visit"].mean() * 100, 2),
            "treat_visit": round(t1["visit"].mean() * 100, 2),
            "visit_lift": round((t1["visit"].mean() - t0["visit"].mean()) * 100, 2),
            "spend_lift": round(t1["spend"].mean() - t0["spend"].mean(), 2),
        })
    quadrants = sorted(quadrants, key=lambda x: x["name"])

    # Multi-Arm Creative Policy distribution
    arm_policy = []
    for arm, grp in df.groupby("best_arm"):
        arm_policy.append({
            "arm": arm,
            "count": int(len(grp)),
            "share": round(len(grp) * 100 / total_holdout, 1),
            "avg_mens_lift": round(grp["lift_mens_visit"].mean() * 100, 2),
            "avg_womens_lift": round(grp["lift_womens_visit"].mean() * 100, 2),
        })
    arm_policy = sorted(arm_policy, key=lambda x: x["count"], reverse=True)

    return render_template(
        "index.html",
        total_holdout=f"{total_holdout:,}",
        ate_visit_pp=f"+{ate_visit_pp}",
        ate_conv_pp=f"+{ate_conv_pp}",
        ate_spend=f"+${ate_spend:.2f}",
        quadrants=quadrants,
        arm_policy=arm_policy,
    )


@app.route("/api/simulate", methods=["POST"])
def simulate():
    data = request.json or {}
    touch_cost = float(data.get("touch_cost", 0.25))
    margin_pct = float(data.get("margin_pct", 50.0)) / 100.0
    target_pct = float(data.get("target_pct", 30.0))

    n = len(df)
    pcts = np.linspace(10, 100, 19)

    df_uplift = df.sort_values("tau_x_visit", ascending=False).reset_index(drop=True)
    df_prop = df.sort_values("propensity_visit", ascending=False).reset_index(drop=True)

    curve = []
    for p in pcts:
        k = int(round((p / 100.0) * n))

        # Causal Uplift
        sub_u = df_uplift.iloc[:k]
        u_t1, u_t0 = sub_u[sub_u["treatment"] == 1], sub_u[sub_u["treatment"] == 0]
        u_visit_lift = (u_t1["visit"].mean() - u_t0["visit"].mean()) * 100
        u_spend_lift = u_t1["spend"].mean() - u_t0["spend"].mean()
        u_net = (u_spend_lift * margin_pct * k) - (touch_cost * k)

        # Propensity
        sub_p = df_prop.iloc[:k]
        p_t1, p_t0 = sub_p[sub_p["treatment"] == 1], sub_p[sub_p["treatment"] == 0]
        p_visit_lift = (p_t1["visit"].mean() - p_t0["visit"].mean()) * 100
        p_spend_lift = p_t1["spend"].mean() - p_t0["spend"].mean()
        p_net = (p_spend_lift * margin_pct * k) - (touch_cost * k)

        curve.append({
            "pct": int(p),
            "uplift_net_profit": round(float(u_net), 2),
            "propensity_net_profit": round(float(p_net), 2),
            "uplift_visit_lift": round(float(u_visit_lift), 2),
            "propensity_visit_lift": round(float(p_visit_lift), 2),
        })

    # Active target_pct metrics
    k_act = int(round((target_pct / 100.0) * n))
    sub_u_act = df_uplift.iloc[:k_act]
    u_t1, u_t0 = sub_u_act[sub_u_act["treatment"] == 1], sub_u_act[sub_u_act["treatment"] == 0]
    act_visit_lift = (u_t1["visit"].mean() - u_t0["visit"].mean()) * 100
    act_spend_lift = u_t1["spend"].mean() - u_t0["spend"].mean()
    act_cost = touch_cost * k_act
    act_gross = act_spend_lift * margin_pct * k_act
    act_net = act_gross - act_cost

    # Propensity at same target_pct
    sub_p_act = df_prop.iloc[:k_act]
    p_t1, p_t0 = sub_p_act[sub_p_act["treatment"] == 1], sub_p_act[sub_p_act["treatment"] == 0]
    prop_net = ((p_t1["spend"].mean() - p_t0["spend"].mean()) * margin_pct * k_act) - act_cost

    return jsonify({
        "active": {
            "targeted_count": k_act,
            "target_pct": int(target_pct),
            "visit_lift_pp": round(float(act_visit_lift), 2),
            "campaign_cost": round(float(act_cost), 2),
            "gross_margin": round(float(act_gross), 2),
            "net_profit": round(float(act_net), 2),
            "vs_propensity_delta": round(float(act_net - prop_net), 2),
        },
        "curve": curve,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5051, debug=False)
