# Monitoring Plan — Churn Scoring API

**Service:** D2C Churn Scoring API  
**Version:** 1.0  
**Owner:** Data/ML Team  

---

## 1. What to Track After Deployment

### Data Drift
| Signal | Metric | Alert Threshold | Frequency |
|---|---|---|---|
| `recency_days` distribution shift | KS-statistic vs training | > 0.20 | Weekly |
| `sessions_30d` mean shift | % change from training mean (5.46) | ±25% | Weekly |
| `monetary_180d` distribution | KS-statistic vs training | > 0.20 | Monthly |
| Categorical feature distribution | Chi-square test (city_tier, age_group) | p < 0.05 | Monthly |

**Action:** If drift detected, log all shifted features and schedule model retraining within 30 days. Do not retrain on drifted data alone without investigating the cause (seasonal pattern vs permanent shift).

---

### Prediction Distribution
| Signal | Metric | Alert Threshold | Frequency |
|---|---|---|---|
| Overall churn rate in predictions | % of requests where predicted_class=1 | Outside 35–60% | Daily |
| High-risk prediction rate | % of requests with risk_level="high" | > 40% or < 10% | Daily |
| Average churn probability | Rolling 7-day mean | ±10% from baseline (0.47) | Daily |

**Action:** Sudden spike in high-risk predictions may indicate a data pipeline issue (e.g., stale features being sent). Validate feature values from the CRM system before assuming model degradation.

---

### Business Outcomes
| Signal | Metric | How to Measure | Frequency |
|---|---|---|---|
| Retention campaign conversion rate | % of predicted churners who purchased within 60d after intervention | CRM order data join | Monthly |
| False negative cost | High-value customers who churned despite being predicted "retained" | LTV of unintervened churners | Monthly |
| Over-spend on FPs | Total campaign cost spent on retained customers | Campaign cost × FP count | Monthly |

**Target:** Retention campaign should achieve ≥15% conversion on predicted churners flagged as high-risk. If below 10%, investigate whether predictions are being used correctly or whether feature freshness is the issue.

---

### API Errors
| Error Type | Metric | Alert Threshold | Action |
|---|---|---|---|
| 422 Validation errors | Count per hour | > 50/hour | Check CRM feature schema — likely a field change |
| 500 Server errors | Count per hour | > 5/hour | Page on-call; check model.pkl loading |
| Response latency | p95 response time | > 500ms | Scale API instances |
| Batch request failures | Failed batch predictions / total | > 5% | Log failed customer IDs for investigation |

---

### Retraining Triggers
Retrain the model when **any one** of the following occurs:
1. Test-set ROC-AUC on a holdout evaluation drops below **0.82**
2. The rolling 30-day actual churn rate (from CRM labels) deviates from model predictions by **more than ±8 percentage points**
3. A major product or business change (new loyalty programme, pricing restructure, new acquisition channels) — retrain within 14 days
4. **Quarterly by default** (every 90 days) even without a trigger — churn patterns evolve with seasons

---

## 2. Responsible Use Note

### How the API Output SHOULD be Used
- **Prioritise** which customers receive retention outreach in a given campaign cycle
- **Inform** the type of intervention (high-probability churners → personal outreach; medium → automated email)
- **Combine with segment labels** from Part 2 (e.g., At-Risk + high churn probability = immediate action; Dormant + high churn probability = low-cost win-back attempt)
- **Trigger escalation** for high-value customers (`monetary_180d > ₹2,000`) predicted to churn — route to human customer success team

### How the API Output SHOULD NOT be Used
- **Not as the sole basis for irreversible decisions** — do not automatically cancel a customer's account, restrict their access, or apply permanent price changes based on a single prediction
- **Not for customers who opted out** — always check `marketing_consent = No` before any outreach. The API does not enforce this; the CRM integration must
- **Not as a ground truth** — a churn probability of 0.72 means "72% likely to churn given historical patterns," not a certainty. Human review is required for high-stakes interventions
- **Not as justification for discriminatory treatment** — do not use predictions to offer systematically worse service, higher prices, or fewer options to any demographic group
- **Not without freshness validation** — if the feature data sent to the API is more than 7 days old, the prediction may be unreliable. Always send features computed from the most recent available data

### Data Privacy
- API request payloads contain behavioural features — do not log raw request bodies to shared or externally accessible systems
- Prediction logs should be stored securely and retained only for model monitoring purposes (max 12 months)
- Do not use churn scores to share customer risk profiles with third-party advertising platforms
