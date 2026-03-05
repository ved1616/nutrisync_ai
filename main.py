from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="NutriSync AI Backend")


# Load trained model and encoders
model = joblib.load("nutrisync_model.pkl")
sleep_encoder = joblib.load("sleep_encoder.pkl")
cuisine_encoder = joblib.load("cuisine_encoder.pkl")


# Input schema
class HealthInput(BaseModel):
    age: int
    sleep_duration: float
    sleep_disorder: str
    bmi: float
    blood_pressure: int
    heart_rate: int
    daily_steps: int
    calories: float
    protein: float
    fat: float
    carbohydrates: float
    fibre: float
    freesugar: float
    calcium: float
    iron: float
    vitamins: float


@app.get("/")
def home():
    return {"message": "NutriSync AI Backend Running"}


@app.post("/predict")
def predict(data: HealthInput):

    # Encode sleep disorder
    sleep_disorder_encoded = sleep_encoder.transform([data.sleep_disorder])[0]

    # Convert input to dataframe
    input_df = pd.DataFrame([[
        data.age,
        data.sleep_duration,
        sleep_disorder_encoded,
        data.bmi,
        data.blood_pressure,
        data.heart_rate,
        data.daily_steps,
        data.calories,
        data.protein,
        data.fat,
        data.carbohydrates,
        data.fibre,
        data.freesugar,
        data.calcium,
        data.iron,
        data.vitamins
    ]], columns=[
        "Age",
        "Sleep_Duration",
        "Sleep_Disorder",
        "BMI",
        "Blood_Pressure",
        "Heart_Rate",
        "Daily_Steps",
        "Calories",
        "Protein_%",
        "Fat_%",
        "Carbohydrates_%",
        "Fibre_%",
        "FreeSugar_%",
        "Calcium_%",
        "Iron_%",
        "Vitamins_%"
    ])


    # Predict cuisine
    prediction = model.predict(input_df)[0]

    cuisine = cuisine_encoder.inverse_transform([prediction])[0]


    return {
        "recommended_cuisine": cuisine
    }