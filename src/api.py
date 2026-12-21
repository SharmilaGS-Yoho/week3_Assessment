
import torch

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

app = FastAPI(
    title="Customer Support Ticket Classifier",
    description="DistilBERT-based ticket classification API",
    version="1.0"
)

base_path = Path(__file__).resolve().parent.parent

model_path = base_path / "results" / "distilbert_ticket_classifier"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForSequenceClassification.from_pretrained(
    model_path
)

model.to(device)
model.eval()


class PredictionRequest(BaseModel):

    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):

        if not value.strip():
            raise ValueError("Text cannot be empty")

        return value.strip()


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": "DistilBERT"
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    label_id = predicted_class.item()

    label = model.config.id2label[label_id]

    return {
        "text": request.text,
        "predicted_category": label,
        "confidence": round(confidence.item(), 4)
    }
