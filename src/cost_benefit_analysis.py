import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from utils import load_data 
import xgboost as xgb
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# --- ΡΥΘΜΙΣΗ ΚΟΣΤΟΥΣ (ΔΕΔΟΜΕΝΑ ΕΡΩΤΗΜΑΤΟΣ 8) ---
C_FN = 10000  # Κόστος False Negative (Απώλεια εργαζομένου)
C_FP = 500    # Κόστος False Positive (Άσκοπη παρέμβαση)
C_TP = - (C_FN - C_FP) # Όφελος από επιτυχή παρέμβαση

# --- ΡΥΘΜΙΣΗ ΔΙΑΔΡΟΜΩΝ (ΔΙΟΡΘΩΜΕΝΗ) ---
DATA_PATH = 'data/WA_Fn-UseC_-HR-Employee-Attrition (2).csv'
MODEL_PATH = '../models/final_xgboost_pipeline.joblib'

if __name__ == "__main__":
    X, y, df_processed = load_data(DATA_PATH)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    try:
        advanced_model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("ΣΦΑΛΜΑ: Το μοντέλο δεν βρέθηκε. Παρακαλώ, εκτελέστε πρώτα το train.py!")
        exit()
        
    y_prob = advanced_model.predict_proba(X_test)[:, 1]

    # --- 1. ΥΠΟΛΟΓΙΣΜΟΣ ΚΟΣΤΟΥΣ ΑΝΑ ΚΑΤΩΦΛΙ ---
    thresholds = np.linspace(0.01, 0.99, 100)
    total_costs = []

    for T in thresholds:
        y_pred = (y_prob >= T).astype(int)
        # [[TN, FP], [FN, TP]]
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        # Total Cost = (C_FP * FP) + (C_FN * FN) + (C_TP * TP)
        current_cost = (C_FP * fp) + (C_FN * fn) + (C_TP * tp)
        total_costs.append(current_cost)

    # 2. Εύρεση του βέλτιστου κατωφλίου
    min_cost_index = np.argmin(total_costs)
    optimal_threshold_cost = thresholds[min_cost_index]
    min_cost = total_costs[min_cost_index]

    # 3. Υπολογισμός μετρικών στο βέλτιστο κατώφλι
    y_pred_optimal_cost = (y_prob >= optimal_threshold_cost).astype(int)
    tn_opt, fp_opt, fn_opt, tp_opt = confusion_matrix(y_test, y_pred_optimal_cost).ravel()
    
    recall_opt = tp_opt / (tp_opt + fn_opt)
    precision_opt = tp_opt / (tp_opt + fp_opt)

    # --- 4. ΠΑΡΟΥΣΙΑΣΗ ΑΠΟΤΕΛΕΣΜΑΤΩΝ (ΕΡΩΤΗΜΑ 8) ---
    print("="*60)
    print(f"ΑΝΑΛΥΣΗ ΚΟΣΤΟΥΣ-ΟΦΕΛΟΥΣ (ΕΡΩΤΗΜΑ 8) - ΒΕΛΤΙΣΤΟΠΟΙΗΣΗ ΚΟΣΤΟΥΣ")
    print("="*60)
    print(f"Βέλτιστο Κατώφλι για Ελαχιστοποίηση Κόστους: {optimal_threshold_cost:.4f}")
    print(f"Ελαχιστοποιημένο Αναμενόμενο Συνολικό Κόστος: {min_cost:,.2f} EUR")
    print(f"Recall στο βέλτιστο T: {recall_opt:.2%} (Ποσοστό εντοπισμού κινδύνου)")
    print(f"Precision στο βέλτιστο T: {precision_opt:.2%} (Ακρίβεια παρέμβασης)")
    
    # 5. Δημιουργία Διαγράμματος
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, total_costs, marker='.', linestyle='-', markersize=5, label='Συνολικό Αναμενόμενο Κόστος')
    plt.axvline(x=optimal_threshold_cost, color='r', linestyle='--', label=f'Βέλτιστο Κατώφλι ({optimal_threshold_cost:.2f})')
    plt.xlabel('Κατώφλι Πρόβλεψης (T)')
    plt.ylabel(f'Αναμενόμενο Συνολικό Κόστος (€, C_FN={C_FN:,.0f}, C_FP={C_FP:,.0f})')
    plt.title('Ανάλυση Καμπύλης Κόστους: Εύρεση Βέλτιστου Κατωφλίου')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()