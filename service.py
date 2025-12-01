import torch
import torch.nn as nn
import numpy as np
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

# 1. Load scaler
scaler = joblib.load("scaler.pkl")
n_features = len(scaler.mean_)  

# 2. Define the SAME architecture as in the notebook
model = nn.Sequential(
    nn.Linear(n_features, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)

# 3. Load the weights
state_dict = torch.load("baseline_model.pt", map_location="cpu")
model.load_state_dict(state_dict)
model.eval()

# 4. Define input schema
class ConcreteInput(BaseModel):
    cement: float
    blast_furnace_slag: float
    fly_ash: float
    water: float
    superplasticizer: float
    coarse_aggregate: float
    fine_aggregate: float
    age: float

app = FastAPI(title="Concrete Strength Prediction Service")

@app.get("/")
def root():
    return {"message": "Concrete strength prediction service is running."}

@app.post("/predict")
def predict_strength(data: ConcreteInput):
    x = np.array([[
        data.cement,
        data.blast_furnace_slag,
        data.fly_ash,
        data.water,
        data.superplasticizer,
        data.coarse_aggregate,
        data.fine_aggregate,
        data.age
    ]], dtype=np.float32)

    x_scaled = scaler.transform(x)
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)

    with torch.no_grad():
        y_pred = model(x_tensor).item()

    return {"predicted_strength_mpa": y_pred}
