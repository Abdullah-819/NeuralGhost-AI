import os
import pandas as pd
import json

class FileHandler:
    @staticmethod
    def save_uploaded_file(file_content, filename, upload_dir="datasets/uploaded/"):
        if not os.path.exists(upload_dir):
            os.makedirs(upload_dir)
        
        file_path = os.path.join(upload_dir, filename)
        with open(file_path, "wb") as f:
            f.write(file_content)
        return file_path

    @staticmethod
    def load_dataset(file_path):
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        elif file_path.endswith('.json'):
            return pd.read_json(file_path)
        else:
            raise ValueError("Unsupported file format. Use CSV or JSON.")

    @staticmethod
    def save_processed_dataset(df, filename, processed_dir="datasets/processed/"):
        if not os.path.exists(processed_dir):
            os.makedirs(processed_dir)
        
        file_path = os.path.join(processed_dir, filename)
        df.to_csv(file_path, index=False)
        return file_path

    @staticmethod
    def save_report(report_data, filename, reports_dir="reports/"):
        if not os.path.exists(reports_dir):
            os.makedirs(reports_dir)
        
        file_path = os.path.join(reports_dir, filename)
        with open(file_path, "w") as f:
            json.dump(report_data, f, indent=4)
        return file_path
