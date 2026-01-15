import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np

def create_preprocessor(X):
    """
    Δημιουργεί τον ColumnTransformer για προεπεξεργασία αριθμητικών και κατηγορικών χαρακτηριστικών.
    """
    numerical_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )
    return preprocessor, numerical_features, categorical_features

def load_data(data_path):
    """
    Φορτώνει και κάνει αρχική προεπεξεργασία στα δεδομένα.
    """
    df = pd.read_csv(data_path)
    df['Attrition'] = df['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)
    
    # Αφαίρεση μη σχετικών στηλών (όπως ορίστηκε στο πλάνο)
    columns_to_drop = ['EmployeeCount', 'StandardHours', 'EmployeeNumber', 'Over18']
    df_processed = df.drop(columns=columns_to_drop, errors='ignore')
    
    X = df_processed.drop('Attrition', axis=1)
    y = df_processed['Attrition']
    
    return X, y, df_processed