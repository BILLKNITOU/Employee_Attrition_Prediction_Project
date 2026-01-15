import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split
from utils import create_preprocessor, load_data 
import xgboost as xgb
import shap
import warnings

warnings.filterwarnings('ignore')

# --- ΡΥΘΜΙΣΗ ΔΙΑΔΡΟΜΩΝ (ΔΙΟΡΘΩΜΕΝΗ) ---
DATA_PATH = 'data/WA_Fn-UseC_-HR-Employee-Attrition (2).csv'
MODEL_PATH = '../models/final_xgboost_pipeline.joblib'

if __name__ == "__main__":
    X, y, df_processed = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    preprocessor, numerical_features, categorical_features = create_preprocessor(X)
    
    try:
        advanced_model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("ΣΦΑΛΜΑ: Το μοντέλο δεν βρέθηκε. Παρακαλώ, εκτελέστε πρώτα το train.py!")
        exit()
        
    # --- 1. ΕΡΜΗΝΕΥΣΙΜΟΤΗΤΑ ΜΕ SHAP (ΕΡΩΤΗΜΑ 2) ---

    print("="*50)
    print("Ανάλυση Ερμηνευσιμότητας (SHAP) - ΕΡΩΤΗΜΑ 2")
    print("="*50)

    # Προετοιμασία δεδομένων για το SHAP
    xgb_classifier = advanced_model.named_steps['classifier']
    preprocessor_trained = advanced_model.named_steps['preprocessor']
    X_test_processed = preprocessor_trained.transform(X_test)
    
    # Λήψη ονομάτων χαρακτηριστικών μετά το preprocessing
    feature_names = numerical_features + list(preprocessor_trained.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_features))
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)

    # Εκτέλεση SHAP Explainer
    explainer = shap.TreeExplainer(xgb_classifier)
    shap_values = explainer.shap_values(X_test_df)

    # Παγκόσμια Σημαντικότητα (Global Feature Importance - SHAP Mean Absolute Value)
    print("\nTop 10 Χαρακτηριστικά (Συνολική Σημαντικότητα - SHAP):")
    shap_summary_df = pd.DataFrame({
        'Feature': X_test_df.columns,
        'SHAP_Value': np.abs(shap_values).mean(axis=0)
    }).sort_values(by='SHAP_Value', ascending=False)
    print(shap_summary_df.head(10).to_markdown(index=False))

    # --- 2. ΑΝΑΛΥΣΗ ΔΙΚΑΙΟΣΥΝΗΣ (FAIRNESS) (ΕΡΩΤΗΜΑ 4) ---

    print("\n="*50)
    print("Ανάλυση Δικαιοσύνης (Fairness) - ΕΡΩΤΗΜΑ 4")
    print("="*50)

    X_test_fairness = X_test.copy()
    X_test_fairness['Prediction'] = advanced_model.predict(X_test)
    X_test_fairness['True_Label'] = y_test

    # Υπολογισμός Recall (Equal Opportunity) ανά φύλο
    recall_male = recall_score(
        X_test_fairness[X_test_fairness['Gender'] == 'Male']['True_Label'],
        X_test_fairness[X_test_fairness['Gender'] == 'Male']['Prediction']
    )

    recall_female = recall_score(
        X_test_fairness[X_test_fairness['Gender'] == 'Female']['True_Label'],
        X_test_fairness[X_test_fairness['Gender'] == 'Female']['Prediction']
    )

    print(f"Recall (Άνδρες):   {recall_male:.4f} (Ποσοστό εντοπισμού κινδύνου)")
    print(f"Recall (Γυναίκες): {recall_female:.4f} (Ποσοστό εντοπισμού κινδύνου)")

    difference = abs(recall_male - recall_female)
    print(f"\nΔιαφορά στο Recall (Fairness Gap): {difference:.2%}")