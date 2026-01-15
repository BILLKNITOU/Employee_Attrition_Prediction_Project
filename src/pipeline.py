import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from utils import create_preprocessor, load_data
import xgboost as xgb 

# --- ΡΥΘΜΙΣΗ ΔΙΑΔΡΟΜΩΝ (ΔΙΟΡΘΩΜΕΝΗ) ---
DATA_PATH = 'data/WA_Fn-UseC_-HR-Employee-Attrition (2).csv'
MODEL_PATH = '../models/final_xgboost_pipeline.joblib'

if __name__ == "__main__":
    X, y, df_processed = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    preprocessor, _, _ = create_preprocessor(X)
    
    # --- 1. Baseline Model (Εκπαίδευση για σύγκριση) ---
    baseline_model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(random_state=42, class_weight='balanced', solver='liblinear'))
    ])
    print("\n--- 1. Εκπαίδευση Baseline Model (LogReg) ---")
    baseline_model.fit(X_train, y_train)
    y_prob_baseline = baseline_model.predict_proba(X_test)[:, 1]
    
    # --- 2. Advanced Model (Φόρτωση του ήδη εκπαιδευμένου) ---
    try:
        advanced_model = joblib.load(MODEL_PATH)
        y_prob_adv = advanced_model.predict_proba(X_test)[:, 1]
    except FileNotFoundError:
        print("\nΣΦΑΛΜΑ: Το εκπαιδευμένο μοντέλο δεν βρέθηκε. Εκτελέστε πρώτα το train.py!")
        exit()

    # --- 3. Υπολογισμός Μετρικών (ΕΡΩΤΗΜΑ 1) ---
    
    roc_auc_baseline = roc_auc_score(y_test, y_prob_baseline)
    pr_auc_baseline = average_precision_score(y_test, y_prob_baseline)

    roc_auc_adv = roc_auc_score(y_test, y_prob_adv)
    pr_auc_adv = average_precision_score(y_test, y_prob_adv)
    
    print("\n--- 3. ΣΥΓΚΡΙΤΙΚΗ ΑΞΙΟΛΟΓΗΣΗ (ΕΡΩΤΗΜΑ 1) ---")
    
    print("| Μοντέλο | ROC-AUC | PR-AUC (Κρίσιμο) |")
    print("| :--- | :--- | :--- |")
    print(f"| Baseline (LogReg) | {roc_auc_baseline:.4f} | {pr_auc_baseline:.4f} |")
    print(f"| Advanced (XGBoost) | {roc_auc_adv:.4f} | {pr_auc_adv:.4f} |")