-- ====================================================================
-- Query 3: Historical Spend Tier & Recency Uplift Matrix
-- Objective: Identify which historical spend tiers are Persuadables
--            vs Sure Things vs Low-Yield targets.
-- ====================================================================

WITH tier_metrics AS (
    SELECT
        history_segment_rank,
        history_segment,
        treatment,
        COUNT(*) AS customers,
        AVG(visit) * 100.0 AS visit_pct,
        AVG(conversion) * 100.0 AS conv_pct,
        AVG(spend) AS avg_spend
    FROM campaigns
    GROUP BY history_segment_rank, history_segment, treatment
)
SELECT
    history_segment,
    MAX(CASE WHEN treatment = 0 THEN customers END) AS ctrl_n,
    MAX(CASE WHEN treatment = 1 THEN customers END) AS treat_n,
    ROUND(MAX(CASE WHEN treatment = 0 THEN visit_pct END), 2) AS ctrl_visit_pct,
    ROUND(MAX(CASE WHEN treatment = 1 THEN visit_pct END), 2) AS treat_visit_pct,
    ROUND(MAX(CASE WHEN treatment = 1 THEN visit_pct END) - MAX(CASE WHEN treatment = 0 THEN visit_pct END), 2) AS visit_lift_pp,
    ROUND(MAX(CASE WHEN treatment = 0 THEN conv_pct END), 2) AS ctrl_conv_pct,
    ROUND(MAX(CASE WHEN treatment = 1 THEN conv_pct END), 2) AS treat_conv_pct,
    ROUND(MAX(CASE WHEN treatment = 1 THEN conv_pct END) - MAX(CASE WHEN treatment = 0 THEN conv_pct END), 2) AS conv_lift_pp,
    ROUND(MAX(CASE WHEN treatment = 1 THEN avg_spend END) - MAX(CASE WHEN treatment = 0 THEN avg_spend END), 2) AS spend_lift_usd
FROM tier_metrics
GROUP BY history_segment_rank, history_segment
ORDER BY history_segment_rank ASC;
