# Week 3 – Deep Learning and NLP Assessment

This repository contains my Week 3 assessment work covering Deep Learning, Natural Language Processing (NLP), Transformer models, DistilBERT fine-tuning, and FastAPI deployment.

## Project Overview

The assessment explores neural networks, PyTorch, text preprocessing, word embeddings, Transformer architectures, and model deployment through a REST API.

## Project Structure

```text
weekly_Assessment/
│
├── data/
│   ├── breast_cancer.csv
│   └── nlp_dataset.csv
│
├── results/
│   ├── breast_cancer_model.pth
│   ├── scaler.joblib
│   ├── training_history.csv
│   ├── training_loss.png
│   ├── model_comparison.csv
│   ├── tfidf_confusion_matrix.png
│   ├── top_10_words.csv
│   ├── nlp_model_comparison.csv
│   ├── nlp_predictions.csv
│   ├── distilbert_ticket_classifier/
│   ├── distilbert_confusion_matrix.png
│   ├── distilbert_predictions.csv
│   └── task4_model_comparison.csv
│
└── src/
    ├── Task1.py
    ├── Task2.py
    ├── Task3.py
    ├── Task4.py
    └── api.py
```

## Tasks Completed

### Task 1 – Neural Networks from Scratch

- Implemented activation functions using NumPy.
- Implemented loss functions including MSE and Binary Cross Entropy.
- Built a neural network to solve the XOR problem.
- Implemented forward propagation and backpropagation.
- Compared manual gradients with PyTorch autograd.
- Experimented with different learning rates and regularization.

### Task 2 – Deep Learning with PyTorch

- Loaded and prepared the Breast Cancer dataset.
- Performed training, validation, and testing splits.
- Applied feature scaling.
- Implemented a custom PyTorch Dataset and DataLoader.
- Built a Multi-Layer Perceptron (MLP).
- Trained the model using Adam optimizer and Cross Entropy Loss.
- Implemented early stopping.
- Saved and reloaded the trained model.
- Compared the neural network with Logistic Regression.

**Dataset:** Breast Cancer Wisconsin Dataset

**Final PyTorch test results:**

| Metric | Result |
|---|---:|
| Accuracy | 0.9651 |
| Macro F1 | 0.9624 |
| Test Loss | 0.0949 |

### Task 3 – Natural Language Processing

- Created a synthetic customer support ticket dataset containing 300 samples.
- Implemented text cleaning and preprocessing.
- Performed tokenization.
- Built a TF-IDF text classification model using Logistic Regression.
- Explored pretrained GloVe word embeddings.
- Performed word similarity and word analogy experiments.
- Generated averaged sentence embeddings.
- Compared TF-IDF and GloVe-based classification models.

**Classification categories:**
- Account
- Billing
- Delivery
- Subscription
- Technical

**Model comparison:**

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 0.7333 | 0.7109 |
| GloVe Average Embeddings | 0.8167 | 0.7433 |

### Task 4 – Transformer Models and DistilBERT

- Explored DistilBERT tokenization.
- Examined tokens, input IDs, and attention masks.
- Implemented sentiment analysis using a pretrained Transformer pipeline.
- Implemented Named Entity Recognition (NER).
- Fine-tuned `distilbert-base-uncased` for customer support ticket classification.
- Evaluated the model using accuracy and Macro F1.
- Generated a confusion matrix and prediction results.
- Compared DistilBERT with the TF-IDF baseline.
- Developed a FastAPI application for model inference.

**Model:** `distilbert-base-uncased`

**Training configuration:**
- Epochs: 3
- Batch size: 8
- Learning rate: 0.00002
- Maximum sequence length: 128
- Optimizer: AdamW

The trained model and evaluation results are saved in the `results/` directory.

## FastAPI Deployment

The DistilBERT model is deployed through a FastAPI REST API.

### Start the API

From the project root, run:

```bash
uvicorn src.api:app --reload
```

### API Documentation

Open:

```text
http://127.0.0.1:8000/docs
```

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API health |
| POST | `/predict` | Predicts a customer support ticket category |

### Prediction Request

```json
{
  "text": "I was charged twice for my monthly subscription."
}
```

### Example Response

```json
{
  "text": "I was charged twice for my monthly subscription.",
  "predicted_category": "Subscription",
  "confidence": 0.329
}
```

The prediction above is an example from an API test run. Actual predictions and confidence scores may vary.

Empty or whitespace-only text is rejected with HTTP 422 validation error.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- GloVe Word Embeddings
- FastAPI
- Uvicorn
- Git and Git LFS

## Installation

Clone the repository:

```bash
git clone https://github.com/SharmilaGS-Yoho/week3_Assessment.git
cd week3_Assessment
```

Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn
pip install torch transformers datasets accelerate
pip install gensim fastapi uvicorn
```

## Run the Tasks

Execute each Python script from the project root:

```bash
python src/Task1.py
python src/Task2.py
python src/Task3.py
python src/Task4.py
```

Run the API separately after generating the fine-tuned DistilBERT model:

```bash
uvicorn src.api:app --reload
```

**Note:** The first execution may download pretrained models and datasets. Model training time depends on the hardware available.

## Model Storage

Large pretrained and fine-tuned model files are tracked using Git LFS where configured.

To retrieve LFS-managed files after cloning:

```bash
git lfs install
git lfs pull
```

## Learning Outcomes

- Understanding neural network fundamentals.
- Implementing forward propagation and backpropagation.
- Training deep learning models using PyTorch.
- Working with text preprocessing and word embeddings.
- Understanding Transformer-based NLP models.
- Fine-tuning pretrained language models.
- Evaluating classification models.
- Building and testing REST APIs using FastAPI.
- Managing projects with Git and GitHub.
