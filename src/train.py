import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import xgboost as xgb
import joblib
import os
from utils import create_preprocessor, load_data 
from sklearn.metrics import roc_auc_score, average_precision_score

# --- ΡΥΘΜΙΣΗ ΔΙΑΔΡΟΜΩΝ (ΔΙΟΡΘΩΜΕΝΗ) ---
DATA_PATH = 'data/WA_Fn-UseC_-HR-Employee-Attrition (2).csv'
MODEL_PATH = '../models/final_xgboost_pipeline.joblib'

if __name__ == "__main__":
    # Δημιουργία φακέλου models/ αν δεν υπάρχει
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    
    X, y, df_processed = load_data(DATA_PATH)
    
    # Stratified split για διατήρηση της ανισοζυγίας
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    preprocessor, _, _ = create_preprocessor(X)
    
    # Υπολογισμός scale_pos_weight για αντιμετώπιση ανισοζυγίας
    scale_pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()

    # Ορισμός του Advanced Model Pipeline
    advanced_model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='aucpr',
            use_label_encoder=False,
            random_state=42,
            n_estimators=100,
            scale_pos_weight=scale_pos_weight
        ))
    ])

    print("\n--- 1. Εκπαίδευση Advanced Model (XGBoost) ---")
    advanced_model.fit(X_train, y_train)

    # --- 2. Αποθήκευση του Εκπαιδευμένου Pipeline (Joblib) ---
    joblib.dump(advanced_model, MODEL_PATH)
    print(f"Το εκπαιδευμένο μοντέλο (Pipeline) αποθηκεύτηκε επιτυχώς στο: {MODEL_PATH}")

    # --- 3. Βασική Αξιολόγηση ---
    y_prob_adv = advanced_model.predict_proba(X_test)[:, 1]
    print(f"ROC-AUC (Train Check): {roc_auc_score(y_test, y_prob_adv):.4f}")
    print(f"PR-AUC (Train Check): {average_precision_score(y_test, y_prob_adv):.4f}")