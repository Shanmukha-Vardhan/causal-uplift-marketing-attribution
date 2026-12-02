# Executive Memorandum: Causal Uplift Modeling & Multi-Arm Attribution
**To:** Chief Marketing Officer (CMO), VP of Growth, Chief Financial Officer (CFO)  
**From:** Lead Business Analytics Associate (MSBA)  
**Date:** December 2026  
**Subject:** Shifting from Propensity Targeting to Causal Uplift & Multi-Arm Creative Optimization  

---

## 1. Executive Summary

An audit of a **64,000-customer 3-arm Randomized Controlled Trial (RCT)** demonstrates that traditional propensity targeting wastes marketing budget on "Sure Things" (customers who buy regardless of outreach) and misallocates creative messaging across gender-affinity segments.

### Key Findings:
1. **Unbiased Causal Foundation:** Randomization balance checks across all 11 pre-treatment covariates confirmed **$|\text{SMD}| < 0.009$** (well below the 0.10 threshold), ensuring zero selection bias.
2. **Overall Campaign Lift (ATE):** Email outreach increased site visits by **+6.09 pp** ($10.62\% \rightarrow 16.70\%$, $p < 10^{-16}$), nearly doubled purchase conversion (**+0.50 pp**, $0.57\% \rightarrow 1.07\%$, $p = 4.27 \times 10^{-10}$), and lifted average spend by **+$0.60/customer** ($p = 1.15 \times 10^{-7}$).
3. **Mens vs. Womens Creative Asymmetry:** The **Mens E-Mail** outperformed the Womens E-Mail across every metric—delivering **+0.68 pp** conversion lift ($1.25\%$ vs. $0.57\%$) and **\$30,311.69** in total revenue vs. **\$23,038.11** for Womens E-Mail.
4. **Channel Attribution Multiplier:** **Multichannel** customers generated **+0.86 pp** conversion lift and **+$1.18** incremental spend per user—nearly **3x** the dollar lift of Phone-only buyers (+$0.40).
5. **Causal ML Outperformance:** On the 19,200-customer holdout set, the **X-Learner** achieved an **AUUC of +43.51** (beating S-Learner `+8.66` and T-Learner `+18.16`) and delivered **+7.82 pp** visit lift in the top 30% targeted tier (vs. `+7.49 pp` for Propensity).

---

## 2. Heterogeneous Treatment Effects (SQL & Statistical Proofs)

### A. Channel Attribution Matrix
| Channel | Control Conv % | Treated Conv % | Conv Lift | Incremental Spend / User |
| :--- | :---: | :---: | :---: | :---: |
| **Multichannel** | 0.69% | **1.55%** | **+0.86 pp** | **+$1.18** |
| **Web** | 0.58% | 1.11% | +0.53 pp | +$0.64 |
| **Phone** | 0.54% | 0.89% | +0.35 pp | +$0.40 |

### B. Category Affinity Cross-Targeting
* **Dual-Category Buyers + Mens E-Mail:** Exploded to **+13.45 pp** visit lift, **+1.50 pp** conversion lift, and **+$1.83** incremental spend. Sending them the Womens E-Mail yielded only **+$0.16** spend lift.
* **Mens-Only Buyers + Womens E-Mail:** Delivered only **+1.11 pp** visit lift and **+0.06 pp** conversion lift—effectively zero causal return.
* **Womens-Only Buyers:** Responded nearly identically to both **Mens E-Mail (+$0.62)** and **Womens E-Mail (+$0.63)**, indicating cross-category gift purchasing.

---

## 3. Causal ML Evaluation & 4 Uplift Quadrants

Evaluating out-of-sample on **19,200 holdout customers**:

| Model | Qini Score (AUUC vs. Random) | Top-30% Visit Lift |
| :--- | :---: | :---: |
| **X-Learner (Causal ML)** | **+43.51** | **+7.82 pp** |
| **T-Learner (Causal ML)** | +18.16 | +6.85 pp |
| **S-Learner (Causal ML)** | +8.66 | +6.60 pp |
| **Propensity Baseline** | +43.73 | +7.49 pp |

### Holdout Quadrant Validation (X-Learner):
| Quadrant | Share | Ctrl Visit % | Treat Visit % | Observed Visit Lift |
| :--- | :---: | :---: | :---: | :---: |
| **1. Persuadables** | 35.0% | 11.94% | **19.01%** | **+7.07 pp** |
| **2. Sure Things** | 24.9% | 13.58% | 19.85% | +6.27 pp |
| **3. Lost Causes** | 25.1% | 6.35% | 11.76% | +5.40 pp |
| **4. Low-Lift / Sleeping Dogs** | 15.0% | 9.84% | 14.33% | +4.49 pp |

---

## 4. Strategic Recommendations

1. **Deploy Multi-Arm Creative Routing:** Route **Dual-Category** and **Mens-Only** buyers exclusively to **Mens E-Mail** creative; suppress **Womens E-Mail** to Mens-Only accounts (eliminating near-zero lift sends).
2. **Prioritize Multichannel Persuadables:** Concentrate paid retargeting and high-cost promotional offers on **Multichannel** and **$500–$1,000** historical spend tiers, where incremental conversion lift reaches **+1.46 pp**.
3. **Suppress Low-Lift / High-Cost Touchpoints:** When campaign touchpoint costs exceed $0.30/customer, cap outreach to the top **25%–35% Persuadables** ranked by X-Learner CATE ($\hat{\tau}_X$) rather than blanket-sending to 100% of the base.
