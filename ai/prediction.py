import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score
import joblib

class PatternPredictor:
    def __init__(self, task_type='regression'):
        self.task_type = task_type
        self.model = None
        self.metrics = {}

    def train_and_evaluate(self, df, target_column):
        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Handle non-numeric features in X for model training
        X = pd.get_dummies(X)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        if self.task_type == 'regression':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
            self.model.fit(X_train, y_train)
            preds = self.model.predict(X_test)
            self.metrics['mse'] = mean_squared_error(y_test, preds)
            self.metrics['rmse'] = np.sqrt(self.metrics['mse'])
            self.metrics['score'] = self.model.score(X_test, y_test)
        else:
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.model.fit(X_train, y_train)
            preds = self.model.predict(X_test)
            self.metrics['accuracy'] = accuracy_score(y_test, preds)
            self.metrics['score'] = self.metrics['accuracy']

        return self.metrics

    def predict(self, input_data):
        if self.model is None:
            raise ValueError("Model not trained yet.")
        # Ensure input_data matches X columns (dummies etc.)
        return self.model.predict(input_data)

    def save_model(self, path="models/trained_model.pkl"):
        joblib.dump(self.model, path)

    def load_model(self, path="models/trained_model.pkl"):
        self.model = joblib.load(path)
