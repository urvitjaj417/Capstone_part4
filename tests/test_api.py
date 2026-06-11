"""
API Test Cases — Part 4  (v1.1 — includes bug-fix regression tests)
Run: pytest tests/test_api.py -v
"""
from fastapi.testclient import TestClient
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from app.main import app

client = TestClient(app)

BASE_CUSTOMER = {
    "recency_days": 30, "frequency_180d": 3, "monetary_180d": 1500.0,
    "return_rate_180d": 0.0, "avg_discount_pct_180d": 0.2, "avg_rating_180d": 4.0,
    "category_diversity_180d": 2, "ticket_count_90d": 0, "negative_ticket_rate_90d": 0.0,
    "avg_resolution_hours_90d": 0.0, "days_since_signup": 300, "sessions_30d": 8,
    "product_views_30d": 20, "cart_adds_30d": 3, "wishlist_adds_30d": 2,
    "abandoned_carts_30d": 1, "email_opens_30d": 5, "campaign_clicks_30d": 2,
    "last_visit_days_ago": 2, "city_tier": "Tier 1", "age_group": "25-34",
    "acquisition_channel": "Instagram", "loyalty_tier": "Silver",
    "preferred_category": "Skin Care", "marketing_consent": "Yes"
}

# ── Test 1: Health check ──────────────────────────────────────────────────────
def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model" in body
    assert "threshold" in body

# ── Test 2: Low-risk customer predicts class 0 ───────────────────────────────
def test_predict_low_risk():
    payload = {**BASE_CUSTOMER, "recency_days": 5, "sessions_30d": 15,
               "frequency_180d": 5, "loyalty_tier": "Platinum"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] == 0
    assert body["risk_level"] == "low"
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert len(body["risk_explanation"]) > 5

# ── Test 3: High-risk customer predicts class 1 ──────────────────────────────
def test_predict_high_risk():
    payload = {**BASE_CUSTOMER, "recency_days": 200, "sessions_30d": 0,
               "frequency_180d": 0, "monetary_180d": 0,
               "last_visit_days_ago": 45, "loyalty_tier": "Not Enrolled"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] == 1
    assert body["risk_level"] in ["high", "medium"]

# ── Test 4: Batch predict returns correct count ───────────────────────────────
def test_batch_predict():
    payload = {"customers": [
        BASE_CUSTOMER,
        {**BASE_CUSTOMER, "recency_days": 300, "sessions_30d": 0},
        {**BASE_CUSTOMER, "recency_days": 10, "frequency_180d": 6}
    ]}
    r = client.post("/batch_predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3
    assert len(body["predictions"]) == 3
    for pred in body["predictions"]:
        assert "churn_probability" in pred
        assert "predicted_class" in pred

# ── Test 5: Invalid city_tier returns 422 ────────────────────────────────────
def test_invalid_city_tier():
    r = client.post("/predict", json={**BASE_CUSTOMER, "city_tier": "Tier 99"})
    assert r.status_code == 422

# ── Test 6: Missing required field returns 422 ───────────────────────────────
def test_missing_required_field():
    incomplete = {k: v for k, v in BASE_CUSTOMER.items() if k != "recency_days"}
    r = client.post("/predict", json=incomplete)
    assert r.status_code == 422

# ── Test 7: Risk explanation is meaningful ────────────────────────────────────
def test_risk_explanation_content():
    payload = {**BASE_CUSTOMER, "recency_days": 150, "sessions_30d": 0,
               "return_rate_180d": 0.8}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert "Risk drivers:" in body["risk_explanation"]

# ── BUG-FIX REGRESSION TEST 1: invalid preferred_category must now return 422 ─
def test_invalid_preferred_category_rejected():
    """Bug fix: previously 'GARBAGE' was silently mapped to Baby Care (index 0)."""
    r = client.post("/predict", json={**BASE_CUSTOMER, "preferred_category": "GARBAGE"})
    assert r.status_code == 422, (
        f"Expected 422 for invalid preferred_category, got {r.status_code}. "
        "Bug: invalid category was silently mapped to index 0 (Baby Care)."
    )

# ── BUG-FIX REGRESSION TEST 2: invalid loyalty_tier must now return 422 ──────
def test_invalid_loyalty_tier_rejected():
    """Bug fix: previously 'Diamond' was silently accepted and mapped to wrong index."""
    r = client.post("/predict", json={**BASE_CUSTOMER, "loyalty_tier": "Diamond"})
    assert r.status_code == 422, (
        f"Expected 422 for invalid loyalty_tier 'Diamond', got {r.status_code}. "
        "Bug: unknown tier was silently passed through."
    )

# ── BUG-FIX REGRESSION TEST 3: no sklearn feature-name warning (named DataFrame) ─
def test_no_feature_name_warning():
    """Bug fix: model was called with raw numpy array; now uses named DataFrame."""
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = client.post("/predict", json=BASE_CUSTOMER)
        assert r.status_code == 200
        sklearn_warnings = [x for x in w if "feature names" in str(x.message).lower()]
        assert len(sklearn_warnings) == 0, (
            f"Got sklearn feature-name warning — model should be called with a named DataFrame, not a raw array. "
            f"Warnings: {[str(x.message) for x in sklearn_warnings]}"
        )

# ── BUG-FIX REGRESSION TEST 4: all valid categories produce consistent results ─
def test_all_preferred_categories_valid():
    """Ensure all 6 valid preferred_category values are accepted and return distinct results."""
    categories = ["Skin Care", "Hair Care", "Makeup", "Fragrance", "Wellness", "Baby Care"]
    probs = []
    for cat in categories:
        r = client.post("/predict", json={**BASE_CUSTOMER, "preferred_category": cat})
        assert r.status_code == 200, f"Valid category '{cat}' returned {r.status_code}"
        probs.append(r.json()["churn_probability"])
    # All 6 should be accepted; not all identical (different encodings → different predictions)
    assert len(set(probs)) > 1, "All categories returned identical probability — encoding may be broken"

# ── BUG-FIX REGRESSION TEST 5: all valid loyalty tiers accepted ──────────────
def test_all_loyalty_tiers_valid():
    """Ensure all 4 valid loyalty_tier values are accepted."""
    tiers = ["Gold", "Platinum", "Silver", "Not Enrolled"]
    for tier in tiers:
        r = client.post("/predict", json={**BASE_CUSTOMER, "loyalty_tier": tier})
        assert r.status_code == 200, f"Valid loyalty tier '{tier}' returned {r.status_code}"

if __name__ == "__main__":
    tests = [
        test_health, test_predict_low_risk, test_predict_high_risk,
        test_batch_predict, test_invalid_city_tier, test_missing_required_field,
        test_risk_explanation_content,
        test_invalid_preferred_category_rejected,
        test_invalid_loyalty_tier_rejected,
        test_no_feature_name_warning,
        test_all_preferred_categories_valid,
        test_all_loyalty_tiers_valid,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"  ✓ {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  ✗ {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed}/{passed+failed} tests passed")
    if failed: exit(1)
