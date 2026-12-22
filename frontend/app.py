import os

import gradio as gr
import requests

# Start the API first. Change this address if the API runs elsewhere.
API_URL = os.getenv("SARCASM_API_URL", "http://127.0.0.1:8000")
MODEL_NAMES = [
    "DistilBERT",
    "ALBERT",
    "MiniLM",
    "ELECTRA-small",
    "RoBERTa-base",
    "BERT-base",
]


def get_prediction(headline, model_name):
    """Send the headline to FastAPI and show its response."""
    if not headline or not headline.strip():
        return "Type a headline to see a prediction.", ""

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={"headline": headline, "model_name": model_name},
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as error:
        return f"API error: {error}", ""

    confidence = f"{result['confidence'] * 100:.1f}%"
    return result["predicted_label"], confidence


with gr.Blocks(title="Sarcasm Detection System") as demo:
    gr.Markdown("# Sarcasm Detection System")
    gr.Markdown("Type a news headline. The result updates as you type.")

    headline = gr.Textbox(
        label="Headline",
        placeholder="Type a headline here...",
        lines=3,
    )
    model_name = gr.Dropdown(
        choices=MODEL_NAMES,
        value="RoBERTa-base",
        label="Select a trained model",
    )
    prediction = gr.Textbox(label="Prediction", interactive=False)
    confidence = gr.Textbox(label="Confidence", interactive=False)

    # Run a prediction after each text edit and whenever the model changes.
    headline.input(
        fn=get_prediction,
        inputs=[headline, model_name],
        outputs=[prediction, confidence],
    )
    model_name.change(
        fn=get_prediction,
        inputs=[headline, model_name],
        outputs=[prediction, confidence],
    )


if __name__ == "__main__":
    demo.launch()
