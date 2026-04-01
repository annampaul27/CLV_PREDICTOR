# clv_model.py

import pandas as pd
import numpy as np
from datetime import timedelta

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier

from imblearn.over_sampling import SMOTE


# -----------------------------
# DATA LOADING & CLEANING
# -----------------------------
def load_data(file):
    df = pd.read_excel(file)
    return clean_retail_data(df)


def clean_retail_data(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

    df = df.dropna(subset=['customerid'])
    df['customerid'] = df['customerid'].astype(int)

    df = df[~df['invoiceno'].astype(str).str.startswith('C')]
    df = df[(df['quantity'] > 0) & (df['unitprice'] > 0)]

    df['revenue'] = df['quantity'] * df['unitprice']
    df['invoicedate'] = pd.to_datetime(df['invoicedate'])

    df['day_of_week'] = df['invoicedate'].dt.dayofweek
    df['hour'] = df['invoicedate'].dt.hour

    return df


# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
def create_clv_features(df, prediction_days=90):

    split_date = df['invoicedate'].min() + \
        (df['invoicedate'].max() - df['invoicedate'].min()) * 0.75

    pred_end = split_date + timedelta(days=prediction_days)

    obs_df = df[df['invoicedate'] <= split_date]
    pred_df = df[(df['invoicedate'] > split_date) &
                 (df['invoicedate'] <= pred_end)]

    snapshot_date = split_date

    rfm = obs_df.groupby('customerid').agg({
        'invoicedate': [
            lambda x: (snapshot_date - x.max()).days,
            lambda x: (snapshot_date - x.min()).days
        ],
        'invoiceno': 'nunique',
        'revenue': ['sum', 'mean', 'std'],
        'quantity': ['sum', 'mean'],
        'stockcode': 'nunique'
    }).reset_index()

    rfm.columns = ['customerid', 'recency', 'tenure', 'frequency',
                   'monetary', 'avg_order_value', 'std_order_value',
                   'total_quantity', 'avg_quantity', 'unique_products']

    rfm['std_order_value'] = rfm['std_order_value'].fillna(0)

    behavior = obs_df.groupby('customerid').agg({
        'day_of_week': lambda x: x.mode()[0] if len(x.mode()) > 0 else 0,
        'hour': lambda x: x.mode()[0] if len(x.mode()) > 0 else 12,
        'invoicedate': lambda x: x.diff().mean().days if len(x) > 1 else 0
    }).reset_index()

    behavior.columns = ['customerid', 'preferred_day', 'preferred_hour',
                        'avg_days_between_orders']

    behavior['avg_days_between_orders'] = behavior['avg_days_between_orders'].fillna(0)

    features = rfm.merge(behavior, on='customerid', how='left')

    future = pred_df.groupby('customerid')['revenue'].sum().reset_index()
    future.columns = ['customerid', 'future_clv']

    features = features.merge(future, on='customerid', how='left')
    features['future_clv'] = features['future_clv'].fillna(0)

    features['churned'] = (features['future_clv'] == 0).astype(int)

    return features


# -----------------------------
# DATA PREPARATION
# -----------------------------
def prepare_data(features):

    feature_cols = ['recency', 'frequency', 'monetary', 'tenure',
                    'avg_order_value', 'std_order_value',
                    'total_quantity', 'avg_quantity',
                    'unique_products', 'preferred_day',
                    'preferred_hour', 'avg_days_between_orders']

    X = features[feature_cols]
    y_clv = features['future_clv']
    y_churn = features['churned']

    X_train, X_test, y_train_clv, y_test_clv, y_train_churn, y_test_churn = train_test_split(
        X, y_clv, y_churn, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    return X_train_s, X_test_s, y_train_clv, y_test_clv, y_train_churn, y_test_churn, scaler, feature_cols


# -----------------------------
# MODEL TRAINING
# -----------------------------
def train_models(X_train, X_test, y_train_clv, y_test_clv, y_train_churn, y_test_churn):

    clv_model = LGBMRegressor(n_estimators=100, random_state=42)
    clv_model.fit(X_train, y_train_clv)

    smote = SMOTE(random_state=42)
    X_bal, y_bal = smote.fit_resample(X_train, y_train_churn)

    churn_model = LGBMClassifier(n_estimators=100, random_state=42)
    churn_model.fit(X_bal, y_bal)

    return clv_model, churn_model


# -----------------------------
# PIPELINE (MAIN FUNCTION)
# -----------------------------
def train_pipeline(df):

    features = create_clv_features(df)

    X_train, X_test, y_train_clv, y_test_clv, y_train_churn, y_test_churn, scaler, feature_cols = prepare_data(features)

    clv_model, churn_model = train_models(
        X_train, X_test,
        y_train_clv, y_test_clv,
        y_train_churn, y_test_churn
    )

    return clv_model, churn_model, scaler, feature_cols


# -----------------------------
# PREDICTION
# -----------------------------
def predict_customer(customer_data, clv_model, churn_model, scaler, feature_cols):

    X = np.array([[customer_data[col] for col in feature_cols]])
    X_scaled = scaler.transform(X)

    clv_pred = max(0, clv_model.predict(X_scaled)[0])
    churn_prob = churn_model.predict_proba(X_scaled)[0][1]

    return {
        "predicted_clv": round(clv_pred, 2),
        "churn_probability": round(churn_prob, 4),
        "churn_risk": "High" if churn_prob > 0.7 else "Medium" if churn_prob > 0.4 else "Low"
    }