import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

class DataPreprocessor:
    def __init__(self):
        self.scalers = {}
        self.encoders = {}

    def handle_missing_values(self, df):
        """Initial cleaning before advanced reconstruction."""
        # For very high percentage of missing values, we might drop columns
        # but for this project, we'll keep them for the reconstruction module
        return df

    def encode_categorical(self, df):
        df_encoded = df.copy()
        for col in df_encoded.select_dtypes(include=['object']).columns:
            if col not in self.encoders:
                self.encoders[col] = LabelEncoder()
                # Fill na with 'Missing' to allow encoding
                df_encoded[col] = df_encoded[col].fillna('Unknown')
                df_encoded[col] = self.encoders[col].fit_transform(df_encoded[col].astype(str))
            else:
                df_encoded[col] = self.encoders[col].transform(df_encoded[col].astype(str))
        return df_encoded

    def scale_numerical(self, df, columns=None):
        df_scaled = df.copy()
        if columns is None:
            columns = df_scaled.select_dtypes(include=[np.number]).columns
        
        for col in columns:
            if col not in self.scalers:
                self.scalers[col] = StandardScaler()
                df_scaled[col] = self.scalers[col].fit_transform(df_scaled[[col]])
            else:
                df_scaled[col] = self.scalers[col].transform(df_scaled[[col]])
        return df_scaled

    def get_summary_stats(self, df):
        return {
            "total_rows": len(df),
            "total_cols": len(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "total_missing": int(df.isnull().sum().sum()),
            "dtypes": df.dtypes.astype(str).to_dict()
        }
