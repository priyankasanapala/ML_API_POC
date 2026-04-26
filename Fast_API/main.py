from fastapi import FastAPI
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder

from pathlib import Path
from pydantic import BaseModel

from typing import Annotated
import joblib
import pandas as pd
import sys 
import importlib
import logging

## add parent directory to sys.path to import from ML_Training
# to access another folder files in the same project inside this  folder file- Fast_API/main.py

from ML_Training.Preprocessing import Features as F
PROJECT_ROOT=Path(__file__).resolve().parents[1]  # Assuming this file is in the Fast_API folder, and ML_Training is a sibling folder to Fast_API
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0,str(PROJECT_ROOT))
print('root',PROJECT_ROOT)  # to verify the path
print('sys.path[0]',sys.path[0])  # to verify the path added to sys.path
print('contents',list(PROJECT_ROOT.iterdir()))  # to verify the contents of the root directory

PICKLE_PATH=PROJECT_ROOT/'Output'/'xgb_model.pkl'
import ML_Training.Preprocessing.Features  ## to access user defined functions in the same module as it was during joblib.dump() and avoid error while joblib.load()


## Model1.ipynb ---> joblib.dump()---> 
## while saving---Accessed user defined functions inside pipeline as
## module name + function name (Preprocessing.Features.to_datetime_2d) 
## while joblib.load()---> it tries to access the same function from the same module (Preprocessing.Features.to_datetime_2d) and if it doesn't find it, it throws error.
## here path mismatch while joblib.dump() vs joblib.load() can also cause error.
## file path in joblib.dump() should be same as file path in joblib.load() to avoid error.

#Add a module alias before joblib.load(), so that it can find the user defined functions in the same module as it was during joblib.dump() and avoid error.
try:
    sys.modules['Preprocessing'] = importlib.import_module('ML_Training.Preprocessing')
except ModuleNotFoundError as e:
    logging.error(f"Module not found: {e}")
    raise HTTPException(status_code=500, detail=f"Module not found: {e}")

#load the model pipeline
try:
    model_pipeline=joblib.load(PICKLE_PATH) 
except FileNotFoundError as e:
    logging.error(f"Model file not found: {e}")
    raise HTTPException(status_code=500, detail=f"Model file not found: {e}")

class UserInput(BaseModel):
    Store: int
    Date: str
    Holiday_Flag: int
    Temperature: float
    Fuel_Price: float
    CPI: float
    Unemployment: float
 
app=FastAPI()

@app.get("/")
async def root():
    return {"message": "Welcome to the Sales Prediction API. Use the /predict endpoint to get sales predictions."}


@app.post("/predict")
async def predict(input_data: UserInput):
    try:
        # Convert input data to DataFrame
        input_df = pd.DataFrame([{
            'Store': input_data.Store,
            'Date': input_data.Date,
            'Holiday_Flag': input_data.Holiday_Flag,
            'Temperature': input_data.Temperature,
            'Fuel_Price': input_data.Fuel_Price,
            'CPI': input_data.CPI,
            'Unemployment': input_data.Unemployment
        }])
        
        # Make prediction using the loaded model pipeline
        prediction = model_pipeline.predict(input_df)
        
        # Return the prediction as JSON response
        return JSONResponse(content=jsonable_encoder({"prediction": float(prediction[0])}))
    
    except Exception as e:
        logging.error(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Error during prediction: {e}")
    
## To run the API, use the command: uvicorn Fast_API.main:app --reload