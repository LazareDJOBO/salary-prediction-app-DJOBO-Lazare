from fastapi import FastAPI, Request,Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn
import pandas as pd
import pickle
import numpy as np
from pydantic import BaseModel
app=FastAPI()
templates=Jinja2Templates(directory="templates")
regmodel=pickle.load(open('mydjobo.pkl','rb'))
scaler=pickle.load(open('scaler.pkl','rb'))
@app.get("/",response_class=HTMLResponse)
def read_root(request: Request):
    return templates.TemplateResponse("index.html",{"request":request})


@app.post("/predict")
def predict_salary(request: Request,YearsExperience: float = Form(...)):
    input_data=np.array([[YearsExperience]])
    input_data_scaled=scaler.transform(input_data)
    prediction=regmodel.predict(input_data_scaled)
    predicted_salary=round(prediction[0],2)
    return templates.TemplateResponse("index.html",{"request":request,"predicted_salary":predicted_salary,"years_experience": YearsExperience})
if __name__=="__main__":
    uvicorn.run(app)






