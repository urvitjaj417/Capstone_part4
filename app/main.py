"""
Part 4: FastAPI Churn Scoring Service
Run: uvicorn app.main:app --reload
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from typing import Optional, List
import joblib, numpy as np, pandas as pd, os

app = FastAPI(title="Churn Scoring API", version="1.1.0",
              description="D2C Customer Churn Prediction Service")

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model.pkl')
model = joblib.load(MODEL_PATH)

THRESHOLD = 0.40

FEATURE_ORDER = [
    'recency_days','frequency_180d','monetary_180d','return_rate_180d',
    'avg_discount_pct_180d','avg_rating_180d','category_diversity_180d',
    'ticket_count_90d','negative_ticket_rate_90d','avg_resolution_hours_90d',
    'days_since_signup','sessions_30d','product_views_30d','cart_adds_30d',
    'wishlist_adds_30d','abandoned_carts_30d','email_opens_30d',
    'campaign_clicks_30d','last_visit_days_ago',
    'city_tier','age_group','acquisition_channel','loyalty_tier',
    'preferred_category','marketing_consent'
]

# FIX 4: Correct encoding maps matching training LabelEncoder output exactly
CAT_ENCODINGS = {
    'city_tier':            {'Tier 1': 0, 'Tier 2': 1, 'Tier 3': 2},
    'age_group':            {'18-24': 0, '25-34': 1, '35-44': 2, '45+': 3},
    'acquisition_channel':  {'Google Search': 0, 'Influencer': 1, 'Instagram': 2,
                             'Marketplace': 3, 'Organic': 4, 'Referral': 5},
    # FIX 4: was {'Gold':0,'Not Enrolled':1,'Platinum':2,'Silver':3,'None':1} — 'None' removed, only valid values kept
    'loyalty_tier':         {'Gold': 0, 'Not Enrolled': 1, 'Platinum': 2, 'Silver': 3},
    # FIX 5: preferred_category was entirely absent from old CAT_ENCODINGS
    'preferred_category':   {'Baby Care': 0, 'Fragrance': 1, 'Hair Care': 2,
                             'Makeup': 3, 'Skin Care': 4, 'Wellness': 5},
    'marketing_consent':    {'No': 0, 'Yes': 1}
}

# ── Input Schema ──────────────────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    recency_days:              int   = Field(..., ge=0, le=1000)
    frequency_180d:            int   = Field(..., ge=0, le=20)
    monetary_180d:             float = Field(..., ge=0)
    return_rate_180d:          float = Field(..., ge=0.0, le=1.0)
    avg_discount_pct_180d:     float = Field(..., ge=0.0, le=1.0)
    avg_rating_180d:           float = Field(3.0, ge=1.0, le=5.0)   # default median if no ratings
    category_diversity_180d:   int   = Field(..., ge=0, le=10)
    ticket_count_90d:          int   = Field(..., ge=0, le=20)
    negative_ticket_rate_90d:  float = Field(0.0, ge=0.0, le=1.0)
    avg_resolution_hours_90d:  float = Field(0.0, ge=0.0)
    days_since_signup:         int   = Field(..., ge=0)
    sessions_30d:              int   = Field(..., ge=0)
    product_views_30d:         int   = Field(..., ge=0)
    cart_adds_30d:             int   = Field(..., ge=0)
    wishlist_adds_30d:         int   = Field(..., ge=0)
    abandoned_carts_30d:       int   = Field(..., ge=0)
    email_opens_30d:           int   = Field(..., ge=0)
    campaign_clicks_30d:       int   = Field(..., ge=0)
    last_visit_days_ago:       int   = Field(..., ge=0)
    city_tier:           str = Field(..., description="Tier 1 | Tier 2 | Tier 3")
    age_group:           str = Field(..., description="18-24 | 25-34 | 35-44 | 45+")
    acquisition_channel: str = Field(..., description="Google Search | Instagram | Influencer | Referral | Marketplace | Organic")
    loyalty_tier:        str = Field("Not Enrolled", description="Gold | Platinum | Silver | Not Enrolled")
    preferred_category:  str = Field(..., description="Skin Care | Hair Care | Makeup | Fragrance | Wellness | Baby Care")
    marketing_consent:   str = Field(..., description="Yes | No")

    # FIX 2 & 3: Add validators for ALL categorical fields that were previously unvalidated
    @field_validator('city_tier')
    @classmethod
    def validate_city_tier(cls, v):
        valid = list(CAT_ENCODINGS['city_tier'].keys())
        if v not in valid:
            raise ValueError(f"city_tier must be one of {valid}, got '{v}'")
        return v

    @field_validator('age_group')
    @classmethod
    def validate_age_group(cls, v):
        valid = list(CAT_ENCODINGS['age_group'].keys())
        if v not in valid:
            raise ValueError(f"age_group must be one of {valid}, got '{v}'")
        return v

    @field_validator('acquisition_channel')
    @classmethod
    def validate_acquisition_channel(cls, v):
        valid = list(CAT_ENCODINGS['acquisition_channel'].keys())
        if v not in valid:
            raise ValueError(f"acquisition_channel must be one of {valid}, got '{v}'")
        return v

    @field_validator('loyalty_tier')
    @classmethod
    def validate_loyalty_tier(cls, v):
        valid = list(CAT_ENCODINGS['loyalty_tier'].keys())
        if v not in valid:
            raise ValueError(f"loyalty_tier must be one of {valid}, got '{v}'. Use 'Not Enrolled' for unenrolled customers.")
        return v

    # FIX 2: preferred_category was completely missing a validator
    @field_validator('preferred_category')
    @classmethod
    def validate_preferred_category(cls, v):
        valid = list(CAT_ENCODINGS['preferred_category'].keys())
        if v not in valid:
            raise ValueError(f"preferred_category must be one of {valid}, got '{v}'")
        return v

    @field_validator('marketing_consent')
    @classmethod
    def validate_marketing_consent(cls, v):
        if v not in ['Yes', 'No']:
            raise ValueError(f"marketing_consent must be 'Yes' or 'No', got '{v}'")
        return v


class BatchRequest(BaseModel):
    customers: List[CustomerFeatures]


# ── Prediction Logic ──────────────────────────────────────────────────────────
def build_feature_df(c: CustomerFeatures) -> pd.DataFrame:
    # FIX 1: Pass a named DataFrame so sklearn doesn't warn about missing feature names
    row = {
        'recency_days':             c.recency_days,
        'frequency_180d':           c.frequency_180d,
        'monetary_180d':            c.monetary_180d,
        'return_rate_180d':         c.return_rate_180d,
        'avg_discount_pct_180d':    c.avg_discount_pct_180d,
        'avg_rating_180d':          c.avg_rating_180d,
        'category_diversity_180d':  c.category_diversity_180d,
        'ticket_count_90d':         c.ticket_count_90d,
        'negative_ticket_rate_90d': c.negative_ticket_rate_90d,
        'avg_resolution_hours_90d': c.avg_resolution_hours_90d,
        'days_since_signup':        c.days_since_signup,
        'sessions_30d':             c.sessions_30d,
        'product_views_30d':        c.product_views_30d,
        'cart_adds_30d':            c.cart_adds_30d,
        'wishlist_adds_30d':        c.wishlist_adds_30d,
        'abandoned_carts_30d':      c.abandoned_carts_30d,
        'email_opens_30d':          c.email_opens_30d,
        'campaign_clicks_30d':      c.campaign_clicks_30d,
        'last_visit_days_ago':      c.last_visit_days_ago,
        'city_tier':            CAT_ENCODINGS['city_tier'][c.city_tier],
        'age_group':            CAT_ENCODINGS['age_group'][c.age_group],
        'acquisition_channel':  CAT_ENCODINGS['acquisition_channel'][c.acquisition_channel],
        'loyalty_tier':         CAT_ENCODINGS['loyalty_tier'][c.loyalty_tier],
        'preferred_category':   CAT_ENCODINGS['preferred_category'][c.preferred_category],
        'marketing_consent':    CAT_ENCODINGS['marketing_consent'][c.marketing_consent],
    }
    return pd.DataFrame([row], columns=FEATURE_ORDER)

def make_explanation(c: CustomerFeatures) -> str:
    signals = []
    if c.recency_days > 90:      signals.append(f"no order in {c.recency_days} days")
    if c.sessions_30d <= 1:      signals.append("very low web activity")
    if c.return_rate_180d > 0.5: signals.append(f"high return rate ({c.return_rate_180d*100:.0f}%)")
    if c.ticket_count_90d > 1:   signals.append(f"{c.ticket_count_90d} recent support tickets")
    if c.frequency_180d == 0:    signals.append("zero orders in last 180 days")
    if c.avg_discount_pct_180d > 0.4: signals.append("high discount dependency")
    if c.last_visit_days_ago > 14:    signals.append(f"last web visit {c.last_visit_days_ago} days ago")
    if not signals:
        signals.append("none of the predefined rules matched")
    return "Risk drivers: " + "; ".join(signals[:3]) + ". These are rule-based signals, not model attributions."

def risk_level(prob: float) -> str:
    if prob >= 0.70: return "high"
    if prob >= 0.40: return "medium"
    return "low"

def predict_one(c: CustomerFeatures) -> dict:
    feat_df = build_feature_df(c)
    prob = float(model.predict_proba(feat_df)[0][1])
    return {
        "churn_probability": prob,
        "predicted_class":   int(prob >= THRESHOLD),
        "risk_level":        risk_level(prob),
        "risk_explanation":  make_explanation(c)
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": "RandomForestClassifier", "threshold": THRESHOLD, "version": "1.1.0"}


@app.post("/predict")
def predict(customer: CustomerFeatures):
    try:
        return predict_one(customer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch_predict")
def batch_predict(request: BatchRequest):
    if len(request.customers) > 500:
        raise HTTPException(status_code=400, detail="Batch size limited to 500 customers per request.")
    results = []
    for i, c in enumerate(request.customers):
        try:
            results.append({"index": i, **predict_one(c)})
        except Exception as e:
            results.append({"index": i, "error": str(e),
                            "churn_probability": None, "predicted_class": None})
    return {"predictions": results, "count": len(results)}
