-- ====================================================================
-- Query 1: Channel Attribution & Incremental Lift
-- Objective: Measure incremental Visit Rate, Conversion Rate, and Spend
--            across Phone, Web, and Multichannel customers.
-- ====================================================================

WITH channel_arm_metrics AS (
    SELECT
        channel,
        treatment,
        COUNT(*) AS customers,
        AVG(visit) * 100.0 AS visit_rate_pct,
        AVG(conversion) * 100.0 AS conv_rate_pct,
        AVG(spend) AS avg_spend
    FROM campaigns
    GROUP BY channel, treatment
),
pivoted AS (
    SELECT
        channel,
        MAX(CASE WHEN treatment = 0 THEN customers END) AS control_n,
        MAX(CASE WHEN treatment = 1 THEN customers END) AS treat_n,
        ROUND(MAX(CASE WHEN treatment = 0 THEN visit_rate_pct END), 2) AS ctrl_visit_pct,
        ROUND(MAX(CASE WHEN treatment = 1 THEN visit_rate_pct END), 2) AS treat_visit_pct,
        ROUND(MAX(CASE WHEN treatment = 0 THEN conv_rate_pct END), 2) AS ctrl_conv_pct,
        ROUND(MAX(CASE WHEN treatment = 1 THEN conv_rate_pct END), 2) AS treat_conv_pct,
        ROUND(MAX(CASE WHEN treatment = 0 THEN avg_spend END), 2) AS ctrl_spend,
        ROUND(MAX(CASE WHEN treatment = 1 THEN avg_spend END), 2) AS treat_spend
    FROM channel_arm_metrics
    GROUP BY channel
)
SELECT
    channel,
    control_n,
    treat_n,
    ctrl_visit_pct,
    treat_visit_pct,
    ROUND(treat_visit_pct - ctrl_visit_pct, 2) AS visit_lift_pp,
    ctrl_conv_pct,
    treat_conv_pct,
    ROUND(treat_conv_pct - ctrl_conv_pct, 2) AS conv_lift_pp,
    ctrl_spend,
    treat_spend,
    ROUND(treat_spend - ctrl_spend, 2) AS spend_lift_usd
FROM pivoted
ORDER BY spend_lift_usd DESC;
