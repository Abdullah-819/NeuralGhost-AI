import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import pandas as pd
import numpy as np

class Visualizer:
    @staticmethod
    def plot_missing_heatmap(df):
        plt.figure(figsize=(10, 6))
        sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap='viridis')
        plt.title('Missing Value Heatmap')
        return Visualizer._to_base64()

    @staticmethod
    def plot_correlation_matrix(df):
        # Only numeric for correlation
        numeric_df = df.select_dtypes(include=[np.number])
        plt.figure(figsize=(12, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
        plt.title('Correlation Matrix')
        return Visualizer._to_base64()

    @staticmethod
    def plot_trend(df, column):
        plt.figure(figsize=(10, 6))
        if df[column].dtype in [np.float64, np.int64]:
            plt.plot(df[column])
            plt.title(f'Trend Analysis for {column}')
        else:
            df[column].value_counts().plot(kind='bar')
            plt.title(f'Distribution for {column}')
        return Visualizer._to_base64()

    @staticmethod
    def plot_prediction_comparison(y_true, y_pred):
        plt.figure(figsize=(10, 6))
        plt.scatter(range(len(y_true)), y_true, color='blue', label='Actual', alpha=0.5)
        plt.scatter(range(len(y_pred)), y_pred, color='red', label='Predicted', alpha=0.5)
        plt.legend()
        plt.title('Actual vs Predicted')
        return Visualizer._to_base64()

    @staticmethod
    def _to_base64():
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close()
        return base64.b64encode(buf.getvalue()).decode('utf-8')
