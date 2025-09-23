import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.cluster import DBSCAN

print('=' * 80)
print('MODEL TRAINING FOR PROCUREMENT ANOMALY DETECTION')
print('=' * 80)

if not os.path.exists('output'):
    os.makedirs('output')

print('\n1. LOADING PREPARED DATA')
print('-' * 40)
if not os.path.exists('output/processed_data.csv'):
    raise FileNotFoundError('Missing output/processed_data.csv. Run data_preparation.py first.')
if not os.path.exists('output/model_features.pkl') or not os.path.exists('output/model_scaler.pkl'):
    raise FileNotFoundError('Missing model_features.pkl or model_scaler.pkl. Run data_preparation.py first.')

df_clean = pd.read_csv('output/processed_data.csv')
model_features = joblib.load('output/model_features.pkl')
scaler = joblib.load('output/model_scaler.pkl')

X = df_clean[model_features].copy()
for col in X.columns:
    if X[col].isnull().sum() > 0:
        X[col] = X[col].fillna(X[col].median() if len(X[col].dropna()) > 0 else 0)
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())
X_scaled = scaler.transform(X)

print('\n2. TRAINING DETECTION MODELS')
print('-' * 40)

print('2.1 Isolation Forest')
iso_forest = IsolationForest(contamination=0.05, random_state=42, n_estimators=200, max_samples='auto', max_features=1.0)
iso_forest.fit(X_scaled)
iso_scores = -iso_forest.decision_function(X_scaled)

print('2.2 Local Outlier Factor')
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=True)
lof.fit(X_scaled)
lof_scores = -lof.decision_function(X_scaled)

print('2.3 One-Class SVM')
ocsvm = OneClassSVM(nu=0.05, kernel='rbf', gamma='scale')
ocsvm.fit(X_scaled)
ocsvm_scores = -ocsvm.decision_function(X_scaled)

print('2.4 DBSCAN (labels to scores)')
dbscan = DBSCAN(eps=0.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(X_scaled)
dbscan_scores = np.where(dbscan_labels == -1, 1.0, 0.0)

print('\n3. ENSEMBLE AND RISK COMPUTATION')
print('-' * 40)

def normalize_scores(scores):
    min_val = np.min(scores)
    max_val = np.max(scores)
    if max_val > min_val:
        return (scores - min_val) / (max_val - min_val)
    else:
        return np.zeros_like(scores)

iso_scores_norm = normalize_scores(iso_scores)
lof_scores_norm = normalize_scores(lof_scores)
ocsvm_scores_norm = normalize_scores(ocsvm_scores)
dbscan_scores_norm = dbscan_scores

ensemble_weights = {
    'isolation_forest': 0.4,
    'lof': 0.3,
    'ocsvm': 0.2,
    'dbscan': 0.1
}

ensemble_scores = (
    iso_scores_norm * ensemble_weights['isolation_forest'] +
    lof_scores_norm * ensemble_weights['lof'] +
    ocsvm_scores_norm * ensemble_weights['ocsvm'] +
    dbscan_scores_norm * ensemble_weights['dbscan']
)

df_clean['isolation_forest_score'] = iso_scores_norm
df_clean['lof_score'] = lof_scores_norm
df_clean['ocsvm_score'] = ocsvm_scores_norm
df_clean['dbscan_score'] = dbscan_scores_norm
df_clean['ensemble_anomaly_score'] = ensemble_scores

df_clean['risk_factors'] = [[] for _ in range(len(df_clean))]
domain_risk_factors_count = np.zeros(len(df_clean))

anomaly_threshold = np.percentile(ensemble_scores, 95)
df_clean['ensemble_anomaly'] = np.where(ensemble_scores >= anomaly_threshold, 1, 0)

# Domain rules
if 'price_ratio' in df_clean.columns:
    over_budget_mask = df_clean['price_ratio'] > 1.1
    df_clean.loc[over_budget_mask, 'risk_factors'] = df_clean.loc[over_budget_mask, 'risk_factors'].apply(lambda x: x + ['over_budget'])
    domain_risk_factors_count[over_budget_mask] += 1
    under_budget_mask = df_clean['price_ratio'] < 0.9
    df_clean.loc[under_budget_mask, 'risk_factors'] = df_clean.loc[under_budget_mask, 'risk_factors'].apply(lambda x: x + ['under_budget'])
    domain_risk_factors_count[under_budget_mask] += 1

if 'single_bidder' in df_clean.columns:
    single_bidder_mask = df_clean['single_bidder'] == 1
    df_clean.loc[single_bidder_mask, 'risk_factors'] = df_clean.loc[single_bidder_mask, 'risk_factors'].apply(lambda x: x + ['single_bidder'])
    domain_risk_factors_count[single_bidder_mask] += 1

if 'high_risk_procedure' in df_clean.columns:
    high_risk_proc_mask = df_clean['high_risk_procedure'] == 1
    df_clean.loc[high_risk_proc_mask, 'risk_factors'] = df_clean.loc[high_risk_proc_mask, 'risk_factors'].apply(lambda x: x + ['negotiated_procedure'])
    domain_risk_factors_count[high_risk_proc_mask] += 1

if 'extreme_price_deviation' in df_clean.columns:
    price_dev_mask = df_clean['extreme_price_deviation'] == 1
    df_clean.loc[price_dev_mask, 'risk_factors'] = df_clean.loc[price_dev_mask, 'risk_factors'].apply(lambda x: x + ['price_deviation'])
    domain_risk_factors_count[price_dev_mask] += 1

composite_risk = np.minimum(domain_risk_factors_count / 3.0, 1.0)
df_clean['composite_risk'] = composite_risk
df_clean['risk_score'] = (ensemble_scores * 50) + (composite_risk * 50)
df_clean['anomaly'] = np.where((df_clean['ensemble_anomaly'] == 1) | (domain_risk_factors_count > 0), True, False)
df_clean['risk_factor_count'] = [len(factors) for factors in df_clean['risk_factors']]

df_clean['risk_level'] = pd.cut(
    df_clean['risk_score'], bins=[0, 20, 40, 70, 100], labels=['Low', 'Medium', 'High', 'Very High'], include_lowest=True
)

print('\n4. SAVING ARTIFACTS')
print('-' * 40)

joblib.dump(iso_forest, 'output/isolation_forest.pkl')
joblib.dump(lof, 'output/lof.pkl')
joblib.dump(ocsvm, 'output/ocsvm.pkl')
joblib.dump(dbscan, 'output/dbscan.pkl')

with open('output/ensemble_weights.json', 'w') as f:
    json.dump({'isolation_forest': 0.4, 'lof': 0.3, 'ocsvm': 0.2}, f)

df_clean.to_csv('output/anomaly_results.csv', index=False)

key_columns = [
    'tender_id', 'tender_title', 'tender_proceduretype', 'tender_finalprice',
    'tender_estimatedprice', 'tender_recordedbidscount', 'buyer_name', 'bidder_name',
    'isolation_forest_score', 'lof_score', 'ocsvm_score', 'dbscan_score',
    'ensemble_anomaly_score', 'ensemble_anomaly', 'risk_score', 'risk_level',
    'composite_risk', 'risk_factor_count', 'anomaly', 'risk_factors'
]
available_key_columns = [col for col in key_columns if col in df_clean.columns]
df_clean[available_key_columns].to_csv('output/api_data.csv', index=False)

print('\n' + '=' * 80)
print('MODEL TRAINING COMPLETE!')
print('=' * 80)


