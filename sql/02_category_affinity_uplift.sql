-- ====================================================================
-- Query 2: Category Affinity Cross-Targeting Matrix
-- Objective: Compare Mens E-Mail vs Womens E-Mail vs Control across
--            historical buyer affinities (Mens-Only, Womens-Only, Both).
-- ====================================================================

WITH affinity_base AS (
    SELECT
        CASE
            WHEN mens = 1 AND womens = 0 THEN 'Mens-Only Buyer'
            WHEN mens = 0 AND womens = 1 THEN 'Womens-Only Buyer'
            WHEN mens = 1 AND womens = 1 THEN 'Dual-Category Buyer'
            ELSE 'Other'
        END AS buyer_affinity,
        segment,
        COUNT(*) AS customers,
        ROUND(AVG(visit) * 100.0, 2) AS visit_pct,
        ROUND(AVG(conversion) * 100.0, 2) AS conv_pct,
        ROUND(AVG(spend), 2) AS avg_spend
    FROM campaigns
    GROUP BY buyer_affinity, segment
),
control_baseline AS (
    SELECT
        buyer_affinity,
        visit_pct AS ctrl_visit_pct,
        conv_pct AS ctrl_conv_pct,
        avg_spend AS ctrl_spend
    FROM affinity_base
    WHERE segment = 'No E-Mail'
)
SELECT
    a.buyer_affinity,
    a.segment AS campaign_arm,
    a.customers,
    a.visit_pct,
    ROUND(a.visit_pct - c.ctrl_visit_pct, 2) AS visit_lift_pp,
    a.conv_pct,
    ROUND(a.conv_pct - c.ctrl_conv_pct, 2) AS conv_lift_pp,
    a.avg_spend,
    ROUND(a.avg_spend - c.ctrl_spend, 2) AS spend_lift_usd
FROM affinity_base a
JOIN control_baseline c
  ON a.buyer_affinity = c.buyer_affinity
ORDER BY a.buyer_affinity, a.segment;
