import uvicorn
from fastapi import FastAPI
import pandas as pd
from pydantic import BaseModel
from typing import Literal, List, Union
import mlflow
import os
from dotenv import load_dotenv

load_dotenv(override=True)
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

##REGISTERED_MODEL_NAME = "sleepy-smart-sleep-screener"
##MODEL_ALIAS = "champion"
##MODEL_URI = f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"

##MODEL = mlflow.sklearn.load_model(MODEL_URI)


###
# Here you can define some configurations
###

app = FastAPI()

###
# Here you define enpoints
###

@app.get("/hello")
async def hi():
    return "Hello there 🤗"

