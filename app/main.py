"""Web demo and API. Run from the repository root: python -m uvicorn app.main:app --port 8010"""
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predictor import META, features, predict  # noqa: E402

app = FastAPI(title="IT salary forecast, Kazakhstan")


class Vacancy(BaseModel):
    title: str = Field(min_length=2, max_length=200)
    description: str = Field(default="", max_length=20_000)
    role: str = Field(default="Программист, разработчик", max_length=100)
    city: str = Field(default="Алматы", max_length=100)
    experience: Literal["noExperience", "between1And3", "between3And6", "moreThan6"] = "between1And3"
    employment: Literal["full", "part", "project", "probation"] = "full"
    schedule: Literal["fullDay", "remote"] = "fullDay"


@app.get("/")
def page():
    return FileResponse(ROOT / "app" / "index.html")


@app.get("/api/options")
def options():
    return {"roles": list(META["onehot"]["role"]), "cities": list(META["onehot"]["city"]), "test": META["test"]}


@app.post("/api/predict")
def forecast(v: Vacancy):
    return predict(features(**v.model_dump()))
