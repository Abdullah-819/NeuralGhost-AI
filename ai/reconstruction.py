import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.ensemble import RandomForestRegressor
from ai.preprocessing import DataPreprocessor

class DataReconstructor:
    """
    Handles the reconstruction of missing data using advanced machine learning
    techniques such as K-Nearest Neighbors and Random Forest imputation.
    """
    def __init__(self, method='knn'):
        self.method = method
        self.preprocessor = DataPreprocessor()

    def reconstruct(self, df):
        # Identify numeric and categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object']).columns

        # Preprocess categorical columns for imputer (must be numeric)
        df_encoded = self.preprocessor.encode_categorical(df)

        if self.method == 'knn':
            imputer = KNNImputer(n_neighbors=5)
            reconstructed_data = imputer.fit_transform(df_encoded)
        elif self.method == 'random_forest':
            # Simplified RF imputer logic: iterate through columns with missing values
            reconstructed_data = self._rf_impute(df_encoded)
        else:
            raise ValueError("Method must be 'knn' or 'random_forest'")

        reconstructed_df = pd.DataFrame(reconstructed_data, columns=df_encoded.columns)
        
        # Decode categorical columns back
        for col in categorical_cols:
            if col in self.preprocessor.encoders:
                reconstructed_df[col] = self.preprocessor.encoders[col].inverse_transform(
                    reconstructed_df[col].round().astype(int)
                )
        
        return reconstructed_df

    def _rf_impute(self, df):
        # Basic implementation of iterative forest imputation
        df_imputed = df.copy()
        # Initial fill with mean for RF to work
        df_imputed = df_imputed.fillna(df_imputed.mean())
        
        for col in df.columns[df.isnull().any()]:
            # Use other columns to predict the missing values in 'col'
            X = df_imputed.drop(columns=[col])
            y = df_imputed[col]
            
            # Rows where col was originally missing
            missing_mask = df[col].isnull()
            
            if missing_mask.any():
                rf = RandomForestRegressor(n_estimators=100, random_state=42)
                rf.fit(X[~missing_mask], y[~missing_mask])
                df_imputed.loc[missing_mask, col] = rf.predict(X[missing_mask])
        
        return df_imputed
