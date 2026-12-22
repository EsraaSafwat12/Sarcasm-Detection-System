from functools import lru_cache
from pathlib import Path
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Each value is the folder name created by the matching model notebook.
MODEL_FOLDERS = {
    "DistilBERT": "distilbert_best",
    "ALBERT": "albert_best",
    "MiniLM": "minilm_best",
    "ELECTRA-small": "electra_small_best",
    "RoBERTa-base": "roberta_base_best",
    "BERT-base": "bert_base_best",
}

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "models"

app = FastAPI(
    title="Sarcasm Detection API",
    description="Predict whether a news headline is sarcastic.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    headline: str = Field(..., min_length=1, description="Headline to classify")
    model_name: str = Field(..., description="Name from the available model list")


class PredictionResponse(BaseModel):
    predicted_label: str
    confidence: float
    model_name: str


@lru_cache(maxsize=1)
def load_selected_model(model_name: str):
    """Load the selected model once and keep one model in memory."""
    model_folder = MODEL_FOLDERS[model_name]
    model_path = MODELS_DIR / model_folder

    if not (model_path / "config.json").exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {model_path}. Copy the trained checkpoint folder from Google Drive."
        )

    print(f"Loading {model_name} checkpoint from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), local_files_only=True
    )
    model.to("cpu")
    model.eval()
    return tokenizer, model


@app.get("/health")
def health():
    """Check that the API is running and show model choices."""
    return {
        "status": "ok",
        "available_models": list(MODEL_FOLDERS.keys()),
        "model_cache": "one model is kept in memory at a time",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Return a label and confidence for one headline."""
    headline = request.headline.strip()
    if not headline:
        raise HTTPException(status_code=422, detail="Headline text cannot be empty.")

    if request.model_name not in MODEL_FOLDERS:
        choices = ", ".join(MODEL_FOLDERS.keys())
        raise HTTPException(
            status_code=422,
            detail=f"Unknown model_name. Choose one of: {choices}",
        )

    try:
        tokenizer, model = load_selected_model(request.model_name)
    except (FileNotFoundError, OSError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    inputs = tokenizer(
        headline,
        return_tensors="pt",
        truncation=True,
        max_length=64,
    )

    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits[0], dim=-1)

    predicted_id = int(torch.argmax(probabilities).item())
    label = "Sarcastic" if predicted_id == 1 else "Not Sarcastic"
    confidence = float(probabilities[predicted_id].item())

    return PredictionResponse(
        predicted_label=label,
        confidence=confidence,
        model_name=request.model_name,
    )
