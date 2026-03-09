from fastapi import FastAPI
from pydantic import BaseModel

from src.predict import predict

app = FastAPI()

class Customer(BaseModel):

    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    SeniorCitizen: int

    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    Dependents: str
    InternetService: str
    TechSupport: str
    Contract: str
    PaperlessBilling: str

@app.get("/")
def root():
    return {"message": "Customer Churn Prediction API"}


@app.post("/predict")
def churn_prediction(customer: Customer):

    result = predict(customer.dict())

    return result