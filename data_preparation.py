import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings('ignore')

pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 1000)

def load_raw_dataset(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Loaded raw dataset: {df.shape}")
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()

    # 1) Price deviation features
    if 'tender_finalprice' in df_clean.columns and 'tender_estimatedprice' in df_clean.columns:
        df_clean['price_ratio'] = np.where(
            (df_clean['tender_estimatedprice'] > 0) & (df_clean['tender_finalprice'].notna()),
            df_clean['tender_finalprice'] / df_clean['tender_estimatedprice'],
            np.nan
        )
        df_clean['price_difference'] = df_clean['tender_finalprice'] - df_clean['tender_estimatedprice']
        df_clean['price_diff_percentage'] = np.where(
            df_clean['tender_estimatedprice'] > 0,
            (df_clean['price_difference'] / df_clean['tender_estimatedprice']) * 100,
            np.nan
        )
        df_clean['extreme_price_deviation'] = np.where(
            abs(df_clean['price_diff_percentage']) > 50, 1, 0
        )
        df_clean['suspiciously_close_estimate'] = np.where(
            abs(df_clean['price_diff_percentage']) < 1, 1, 0
        )

    # 2) Competition features
    if 'tender_recordedbidscount' in df_clean.columns:
        df_clean['single_bidder'] = (df_clean['tender_recordedbidscount'] == 1).astype(int)
        df_clean['low_competition'] = (df_clean['tender_recordedbidscount'] <= 2).astype(int)
        df_clean['high_competition'] = (df_clean['tender_recordedbidscount'] >= 5).astype(int)
        df_clean['bidder_count_risk'] = 1.0 / np.maximum(df_clean['tender_recordedbidscount'], 1)
        df_clean['bidder_count_risk'] = df_clean['bidder_count_risk'].clip(upper=1.0)

    # 3) Procedure features
    if 'tender_proceduretype' in df_clean.columns:
        procedure_risk_mapping = {
            'OPEN': 1,
            'RESTRICTED': 2,
            'NEGOTIATED_WITH_PUBLICATION': 3,
            'NEGOTIATED_WITHOUT_PUBLICATION': 4,
            'COMPETITIVE_DIALOGUE': 2,
            'INNOVATION_PARTNERSHIP': 3
        }
        df_clean['procedure_risk_score'] = df_clean['tender_proceduretype'].map(procedure_risk_mapping)
        df_clean['procedure_risk_score'] = df_clean['procedure_risk_score'].fillna(2)
        df_clean['high_risk_procedure'] = np.where(df_clean['procedure_risk_score'] >= 3, 1, 0)

    # 4) Buyer-Bidder relationship features
    if 'bidder_id' in df_clean.columns and 'buyer_id' in df_clean.columns:
        df_clean['buyer_bidder_pair'] = df_clean['buyer_id'].astype(str) + '_' + df_clean['bidder_id'].astype(str)
        pair_counts = df_clean['buyer_bidder_pair'].value_counts().to_dict()
        df_clean['buyer_bidder_frequency'] = df_clean['buyer_bidder_pair'].map(pair_counts)
        df_clean['frequent_relationship'] = np.where(df_clean['buyer_bidder_frequency'] > 3, 1, 0)

    # 5) Composite risk
    risk_columns = []
    if 'single_bidder' in df_clean.columns:
        risk_columns.append('single_bidder')
    if 'high_risk_procedure' in df_clean.columns:
        risk_columns.append('high_risk_procedure')
    if 'extreme_price_deviation' in df_clean.columns:
        risk_columns.append('extreme_price_deviation')
    if 'cri' in df_clean.columns:
        risk_columns.append('cri')
    if 'frequent_relationship' in df_clean.columns:
        risk_columns.append('frequent_relationship')
    if risk_columns:
        df_clean['risk_factor_count'] = df_clean[risk_columns].sum(axis=1)
        weights = {
            'single_bidder': 0.25,
            'high_risk_procedure': 0.20,
            'extreme_price_deviation': 0.25,
            'cri': 0.20,
            'frequent_relationship': 0.10
        }
        df_clean['composite_risk'] = 0.0
        for col in risk_columns:
            if col in weights:
                if col == 'cri':
                    df_clean['composite_risk'] += df_clean[col].fillna(0) * weights[col]
                else:
                    df_clean['composite_risk'] += df_clean[col] * weights[col]

    return df_clean

def select_model_features(df_clean: pd.DataFrame) -> list:
    model_features = []
    model_features.extend([f for f in [
        'price_ratio', 'price_diff_percentage', 'extreme_price_deviation', 'suspiciously_close_estimate'
    ] if f in df_clean.columns])
    model_features.extend([f for f in [
        'tender_recordedbidscount', 'single_bidder', 'low_competition', 'bidder_count_risk'
    ] if f in df_clean.columns])
    model_features.extend([f for f in [
        'procedure_risk_score', 'high_risk_procedure'
    ] if f in df_clean.columns])
    model_features.extend([f for f in [
        'corr_singleb', 'corr_proc', 'corr_nocft', 'cri'
    ] if f in df_clean.columns])
    model_features.extend([f for f in [
        'buyer_bidder_frequency', 'frequent_relationship'
    ] if f in df_clean.columns])
    model_features.extend([f for f in [
        'risk_factor_count', 'composite_risk'
    ] if f in df_clean.columns])
    return model_features

def prepare_features(df_clean: pd.DataFrame, model_features: list) -> pd.DataFrame:
    X = df_clean[model_features].copy()
    for col in X.columns:
        if X[col].isnull().sum() > 0:
            if X[col].dtype in ['float64', 'int64']:
                X[col] = X[col].fillna(X[col].median())
            else:
                X[col] = X[col].fillna(X[col].mode()[0] if len(X[col].mode()) > 0 else 0)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    return X

def main():
    print('=' * 80)
    print('DATA PREPARATION FOR PROCUREMENT ANOMALY DETECTION')
    print('=' * 80)

    if not os.path.exists('output'):
        os.makedirs('output')

    print('\n1. LOADING DATASET')
    print('-' * 40)
    df = load_raw_dataset('AT_DIB_2023.csv')

    print('\n2. FEATURE ENGINEERING')
    print('-' * 40)
    df_clean = engineer_features(df)
    print(f'Feature engineered dataset: {df_clean.shape}')

    print('\n3. SELECTING FEATURES')
    print('-' * 40)
    model_features = select_model_features(df_clean)
    print(f'Selected {len(model_features)} features')

    print('\n4. PREPARING FEATURE MATRIX')
    print('-' * 40)
    X = prepare_features(df_clean, model_features)
    print(f'Final dataset shape: {X.shape}')

    print('\n5. SCALING AND SAVING ARTIFACTS')
    print('-' * 40)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(model_features, 'output/model_features.pkl')
    joblib.dump(scaler, 'output/model_scaler.pkl')
    df_clean.to_csv('output/processed_data.csv', index=False)
    # Save scaled features if needed for quick reuse
    joblib.dump(X_scaled, 'output/X_scaled.joblib')

    print('\nArtifacts saved to output/:')
    print(' - model_features.pkl')
    print(' - model_scaler.pkl')
    print(' - processed_data.csv')
    print(' - X_scaled.joblib')

    print('\n' + '=' * 80)
    print('DATA PREPARATION COMPLETE!')
    print('=' * 80)

if __name__ == '__main__':
    main()


