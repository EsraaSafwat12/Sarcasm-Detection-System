# Sarcasm Detection System

A Machine Learning project for detecting sarcasm in news headlines using traditional Machine Learning and Transformer-based Deep Learning models.

## Project Overview

Sarcasm is difficult to detect automatically because its meaning often depends on context, word choice, and the difference between literal and intended meaning.

This project aims to build and evaluate a Sarcasm Detection System that classifies news headlines into two categories:

- **Sarcastic**
- **Not Sarcastic**

The project explores traditional Machine Learning techniques and multiple Transformer architectures, compares their performance, and provides a prediction interface through an API and a web-based frontend.

## Project Objectives

- Prepare and analyze the news headlines dataset.
- Build a traditional Machine Learning baseline.
- Fine-tune and evaluate multiple Transformer models.
- Compare model performance using standard evaluation metrics.
- Apply Explainable AI techniques to understand model predictions.
- Develop a FastAPI backend for model inference.
- Build a simple interactive frontend.
- Explore real-time prediction and model optimization techniques.

## Dataset

**News Headlines Dataset for Sarcasm Detection**

The project uses the dataset from Kaggle:

[News Headlines Dataset for Sarcasm Detection](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection)

The dataset contains news headlines labeled as sarcastic or non-sarcastic.

### Data Preparation

The preprocessing workflow includes:

- Dataset inspection.
- Data cleaning and duplicate handling.
- Missing-value inspection.
- Label distribution analysis.
- Train, validation, and test splitting.
- Text preprocessing and tokenization.

The shared processed dataset and splits are used to ensure a fair comparison between models.

## Models

The project includes a traditional Machine Learning baseline and six Transformer-based models.

### 1. Traditional Machine Learning

- TF-IDF for text feature extraction.
- Logistic Regression as the baseline classifier.

### 2. Transformer Models

| Model | Architecture |
|---|---|
| DistilBERT | Lightweight BERT |
| ALBERT | A Lite BERT |
| MiniLM | Lightweight Transformer |
| ELECTRA-small | Efficiently Learning an Encoder |
| RoBERTa-base | Robustly Optimized BERT |
| BERT-base | Bidirectional Encoder Representations from Transformers |

Each model is trained and evaluated using the project's shared data splits and evaluation setup.

## Project Workflow

1. **Data Preparation:** Inspect, clean, and prepare the dataset.
2. **Exploratory Data Analysis:** Analyze the dataset and class distribution.
3. **Baseline Development:** Build a TF-IDF and Logistic Regression baseline.
4. **Transformer Fine-Tuning:** Train and fine-tune the selected Transformer models.
5. **Model Evaluation:** Evaluate models on the test set.
6. **Model Comparison:** Compare the performance of the different approaches.
7. **Explainability:** Interpret predictions using Explainable AI techniques.
8. **Deployment:** Provide prediction functionality through FastAPI and an interactive frontend.

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Additional performance measurements include model size and inference time.

A comparison between the baseline and Transformer models is used to analyze their performance (full details and charts are in [`results/`](results/)).

| Model | Accuracy | Precision | Recall | F1-score | Size (MiB) | ms/Sample |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression (baseline) | 0.8478 | 0.8276 | 0.8240 | 0.8258 | 0.44 | 0.061 |
| DistilBERT | 0.9241 | 0.9198 | 0.9056 | 0.9126 | 256.10 | 2.265 |
| ALBERT | 0.9290 | 0.9200 | 0.9176 | 0.9188 | 46.75 | 4.627 |
| MiniLM | 0.9098 | 0.9061 | 0.8858 | 0.8958 | 87.34 | 0.665 |
| ELECTRA-small | 0.9068 | 0.9164 | 0.8661 | 0.8906 | 52.39 | 0.721 |
| **RoBERTa-base** | **0.9387** | 0.9168 | **0.9459** | **0.9311** | 478.91 | 3.753 |
| BERT-base | 0.9263 | **0.9353** | 0.8936 | 0.9140 | 418.35 | 4.120 |

## Explainable AI

The project uses Explainable AI techniques to help understand model predictions.

The implemented approaches include:

- **LIME:** Local Interpretable Model-Agnostic Explanations.
- **Token Attribution:** Identifying tokens that contribute to a model's prediction.

These techniques help interpret why a headline is classified as sarcastic or non-sarcastic.

## Bonus Features

The project includes additional implementation work beyond the core model development.

### Real-Time Prediction

Prediction functionality that updates when the headline input or selected model changes.

### FastAPI Backend

A REST API that provides model predictions.

Main endpoints:

- `GET /health` – Check API status and available models.
- `POST /predict` – Predict whether a headline is sarcastic.

### Interactive Frontend

A Gradio-based interface that allows users to:

- Enter a news headline.
- Select a trained model.
- View the predicted label.
- View prediction confidence.

### LoRA / Quantization

Model optimization techniques explored as an additional project feature. Implementation details and results are documented in the corresponding project folder.

## Technologies & Tools

- Python
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- Pandas
- NumPy
- NLTK
- LIME
- FastAPI
- Gradio
- Google Colab
- Google Drive
- Git & GitHub

## Repository Structure

```text
Sarcasm-Detection-System/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── DataSet/
│   └── Sarcasm_Headlines_Dataset_v2.json
│
├── notebooks/
│   ├── Sarcasm_Detection_Data_Preparation_Baseline_All_In_One.ipynb
│   ├── DistilBERT_Sarcasm_Detection.ipynb
│   ├── ALBERT_Sarcasm_Detection.ipynb
│   ├── MiniLM_Sarcasm_Detection.ipynb
│   ├── ELECTRA_Small_Sarcasm_Detection.ipynb
│   ├── BERT_Base_Sarcasm_Detection.ipynb
│   └── Quantization_Comparison.ipynb
│
├── results/
│   ├── Compare_Sarcasm_Models.ipynb
│   ├── comparison_table.csv
│   ├── README.md
│   ├── *.json
│   └── *.svg
│
├── api/
│   ├── __init__.py
│   └── app.py
│
└── frontend/
    └── app.py
```

## How to Run

The notebooks are designed to run in Google Colab.

1. Clone or download this repository.
2. Open the required notebook in Google Colab.
3. Install the required dependencies specified in the notebook.
4. Mount Google Drive if the notebook requires shared datasets or saved model checkpoints.
5. Make sure the required dataset and model files are available in the expected paths.
6. Run the notebook cells in order.

**Note:** Dataset files and large trained model checkpoints are stored separately in Google Drive and are not necessarily included in this GitHub repository.

### Running the API

Install the required dependencies and run the FastAPI application from the repository root using Uvicorn:

```bash
pip install -r requirements.txt
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open the API documentation at:

```text
http://127.0.0.1:8000/docs
```

### Running the Frontend

Run the Gradio application from the repository root:

```bash
python frontend/app.py
```

Make sure the FastAPI backend is running and accessible before requesting predictions from the frontend.

## Team Members

This project was developed collaboratively by:

1. Mohamed Mahmoud Ibrahim
2. Mohamed Mahmoud Mabrouk
3. Mohamed Ali Azazi
4. Abdullah Mohamed Ali
5. Esraa Safwat Mohamed
6. Marina Bassem Amin

## Project Status

The project combines traditional Machine Learning, Transformer-based models, model evaluation, explainability, and deployment components.

Individual notebooks, implementation details, and results are maintained in their corresponding repository folders.
