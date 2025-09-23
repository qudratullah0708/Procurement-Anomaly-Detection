## Anomaly Detection: How This Project Works (Quick Glimpse)

This is a practical, label-free anomaly detection system for procurement data. It blends unsupervised models with domain heuristics and exposes a simple API.

### 1) Data → Features
- **Input**: CSV or JSON records with fields like `tender_estimatedprice`, `tender_finalprice`, `tender_recordedbidscount`, `tender_proceduretype`, `buyer_id`, `bidder_id`.
- **Feature engineering** (examples):
  - Price deviations: `price_ratio = final/estimated`, `price_diff_percentage`, flags for extreme deviation and suspiciously close to estimate.
  - Competition: flags for single/low/high bidders and a `bidder_count_risk` score.
  - Procedure risk: map `tender_proceduretype` to a risk score + high-risk flag.
  - Relationship hints: placeholders for buyer–bidder frequency indicators.

Why: good features make unsupervised models more sensitive to meaningful patterns.

### 2) Models (Unsupervised)
- We train three complementary models on scaled features:
  - Isolation Forest
  - LOF (Local Outlier Factor)
  - One-Class SVM

Each model outputs an anomaly score. We calibrate scores to a comparable scale using **ECDF (rank) normalization** → values in [0,1].

### 3) Ensemble + Stability Weighting
- Base model weights default to equal thirds.
- Optionally reweight by **stability**: models that agree with others under bootstrap get higher weight (more reliable without labels).
- Final ensemble score = weighted average of rank-normalized scores.

Why: spreads risk across different detectors and rewards consistent signals.

### 4) Domain Heuristics (Explainable Signals)
We compute a simple **composite_risk** (0–1) from explainable rules:
- Examples: `single_bidder`, `high_risk_procedure`, `extreme_price_deviation`, `suspicious_estimate_match`, frequent buyer–bidder pairs.

Why: domain red flags catch obvious issues and improve interpretability.

### 5) Final Risk Scoring
We combine models and heuristics into a single score (0–100):

```
risk_score = 100 * (w_m * ensemble_score + w_d * composite_risk)
```

Defaults: `w_m=0.45`, `w_d=0.55` (slight bias toward heuristics). Tunable via `output/ensemble_weights.json`.

### 6) Thresholding and Neutral Handling
- Anomaly threshold comes from the historical distribution of ensemble scores (default: top 3% = 97th percentile). Configurable.
- We treat 0.5 as **neutral** for single-record predictions; neutrality does not count as model agreement.
- A case is anomalous if the ensemble score is strictly greater than the threshold or strong heuristics push the risk high.

### 7) Configuration
Edit `output/ensemble_weights.json` to tweak behavior without code changes:

```json
{
  "isolation_forest": 0.3333,
  "lof": 0.3333,
  "ocsvm": 0.3334,
  "w_m": 0.45,
  "w_d": 0.55,
  "use_stability_weights": true,
  "neutral_cutoff": 0.55,
  "anomaly_percentile": 97
}
```

### 8) API Usage (Short Examples)

Run the API:
```bash
uvicorn api:app --reload
```

Detect anomalies (single record):
```bash
curl -X POST "http://127.0.0.1:8000/detect?include_debug=true" \
  -H "accept: application/json" -H "Content-Type: application/json" \
  -d '{
    "records": [{
      "tender_id": "6688",
      "tender_title": "Road Construction Project",
      "tender_proceduretype": "OPEN",
      "tender_finalprice": 1000000,
      "tender_estimatedprice": 1000000,
      "tender_recordedbidscount": 8,
      "buyer_id": "B001",
      "bidder_id": "C001"
    }] 
  }'
```

Upload CSV:
```bash
curl -X POST "http://127.0.0.1:8000/upload?include_debug=false" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@AT_DIB_2023.csv;type=text/csv"
```

Response fields (high-level):
- `risk_score` (0–100), `risk_level`: overall prioritization
- Model scores: `isolation_forest_score`, `lof_score`, `ocsvm_score`
- `ensemble_anomaly_score`: combined model score
- `composite_risk`, `risk_factors`: explainability
- Debug (if requested): effective weights and thresholds

### 9) How to Think About Tuning (No Labels)
- Start with equal model weights; keep stability weighting on.
- Bias heuristics slightly higher (`w_d > w_m`).
- If too many alerts: raise `anomaly_percentile` (e.g., 97 → 98) and/or `neutral_cutoff` (0.55 → 0.6).
- If models align with heuristics over time, gently increase `w_m` toward 0.5.

---
This setup gives you a robust, explainable starting point under label scarcity while keeping knobs to adapt as you learn more.


