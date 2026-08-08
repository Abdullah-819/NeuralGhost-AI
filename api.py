from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
from ai.reconstruction import DataReconstructor
from ai.train_model import ModelTrainer
from utils.file_handler import FileHandler
from utils.visualization import Visualizer
#fastapi configuration below
app = FastAPI(title="NeuralGhost API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    content = await file.read()
    file_path = FileHandler.save_uploaded_file(content, file.filename)
    df = pd.read_csv(io.BytesIO(content))
    
    return {
        "filename": file.filename,
        "rows": len(df),
        "columns": list(df.columns),
        "missing_count": int(df.isnull().sum().sum())
    }

@app.post("/reconstruct")
async def reconstruct_data(filename: str = Form(...), method: str = Form("knn")):
    file_path = f"datasets/uploaded/{filename}"
    df = pd.read_csv(file_path)
    
    reconstructor = DataReconstructor(method=method)
    df_reconstructed = reconstructor.reconstruct(df)
    
    processed_filename = f"reconstructed_{filename}"
    FileHandler.save_processed_dataset(df_reconstructed, processed_filename)
    
    return {
        "status": "success",
        "processed_file": processed_filename,
        "message": "Data reconstructed and saved."
    }

@app.post("/predict")
async def train_and_predict(filename: str = Form(...), target_column: str = Form(...)):
    file_path = f"datasets/uploaded/{filename}"
    df = pd.read_csv(file_path)
    
    trainer = ModelTrainer(df)
    df_clean, metrics = trainer.auto_train(target_column)
    
    return {
        "metrics": metrics,
        "message": "Model trained successfully."
    }

@app.get("/report/{filename}")
async def get_report(filename: str):
    # Logic to generate or fetch a report
    return {"message": f"Report for {filename} is being generated."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
