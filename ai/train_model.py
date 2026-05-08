from ai.prediction import PatternPredictor
from ai.reconstruction import DataReconstructor
import pandas as pd

class ModelTrainer:
    def __init__(self, df):
        self.df = df
        self.reconstructor = DataReconstructor()
        self.predictor = None

    def auto_train(self, target_column):
        # 1. Reconstruct missing data first
        df_clean = self.reconstructor.reconstruct(self.df)
        
        # 2. Determine task type
        if self.df[target_column].dtype == 'object' or self.df[target_column].nunique() < 10:
            task_type = 'classification'
        else:
            task_type = 'regression'
            
        # 3. Train predictor
        self.predictor = PatternPredictor(task_type=task_type)
        metrics = self.predictor.train_and_evaluate(df_clean, target_column)
        
        # 4. Save model
        self.predictor.save_model()
        
        return df_clean, metrics
