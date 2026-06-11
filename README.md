# Part 4 — FastAPI Churn Scoring Service

## Overview
A production-ready FastAPI service that loads the trained Random Forest churn model and exposes prediction endpoints for use by an internal CRM system.

## Project Structure
```
capstone_part4/
├── app/
│   └── main.py          # FastAPI application
├── tests/
│   ├── test_api.py      # 12 API test cases
├── model.pkl            # Trained Random Forest model
├── monitoring_plan.md   # Post-deployment monitoring & responsible-use note
├── requirements.txt
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
```

## Run the API
```bash
uvicorn app.main:app --reload
```
API will be available at `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

## Run Tests
```bash
pytest tests/test_api.py -v
```
All 12 tests pass (including 5 bug-fix regressions for category/tier validation and sklearn warnings).

## Endpoints

### GET /health
Returns API status.
```json
{"status": "ok", "model": "RandomForestClassifier", "threshold": 0.4, "version": "1.1.0"}
```

### POST /predict
Single customer churn prediction.

**Sample Request:**
```json
{
  "recency_days": 120,
  "frequency_180d": 1,
  "monetary_180d": 450.0,
  "return_rate_180d": 0.0,
  "avg_discount_pct_180d": 0.3,
  "avg_rating_180d": 3.5,
  "category_diversity_180d": 1,
  "ticket_count_90d": 0,
  "negative_ticket_rate_90d": 0.0,
  "avg_resolution_hours_90d": 0.0,
  "days_since_signup": 400,
  "sessions_30d": 2,
  "product_views_30d": 5,
  "cart_adds_30d": 1,
  "wishlist_adds_30d": 0,
  "abandoned_carts_30d": 1,
  "email_opens_30d": 1,
  "campaign_clicks_30d": 0,
  "last_visit_days_ago": 15,
  "city_tier": "Tier 2",
  "age_group": "25-34",
  "acquisition_channel": "Instagram",
  "loyalty_tier": "Not Enrolled",
  "preferred_category": "Skin Care",
  "marketing_consent": "Yes"
}
```

**Sample Response:**
```json
{
  "churn_probability": 0.7341,
  "predicted_class": 1,
  "risk_level": "high",
  "risk_explanation": "Risk drivers: no order in 120 days; very low web activity."
}
```

### POST /batch_predict
Multiple customers in one request (max 500).

**Sample Request:**
```json
{"customers": [ <CustomerFeatures>, <CustomerFeatures>, ... ]}
```

**Sample Response:**
```json
{
  "predictions": [
    {"index": 0, "churn_probability": 0.73, "predicted_class": 1, "risk_level": "high", "risk_explanation": "..."},
    {"index": 1, "churn_probability": 0.12, "predicted_class": 0, "risk_level": "low", "risk_explanation": "..."}
  ],
  "count": 2
}
```

## Model Notes
- **Model:** RandomForestClassifier (300 trees, max_depth=8, balanced classes)
- **Threshold:** 0.40 (tuned for high recall — catching churners is prioritised)
- **Test ROC-AUC:** 0.885 | **Recall:** 0.881 | **Precision:** 0.779
- **Source data:** `rfm_modeling_snapshot.csv` — snapshot date 2025-09-30
- **Leakage:** No post-snapshot features used. `churn_next_60d` excluded from feature set.

## Docker (Optional)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]
```
```bash
docker build -t churn-api .
docker run -p 80:80 churn-api
```
