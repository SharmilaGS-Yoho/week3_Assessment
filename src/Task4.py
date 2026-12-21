
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from datasets import Dataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    pipeline
)

base_path = Path(__file__).resolve().parent.parent
data_path = base_path / "data"
results_path = base_path / "results"

results_path.mkdir(exist_ok=True)

model_name = "distilbert-base-uncased"
model_path = results_path / "distilbert_ticket_classifier"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)



print("\n========== DISTILBERT TOKENIZATION ==========")

tokenizer = AutoTokenizer.from_pretrained(model_name)

sentences = [
    "I am learning Natural Language Processing.",
    "The customer wants a refund for the payment."
]

for sentence in sentences:

    tokens = tokenizer.tokenize(sentence)

    encoded = tokenizer(
        sentence,
        padding="max_length",
        truncation=True,
        max_length=20,
        return_tensors="pt"
    )

    print("\nSentence:", sentence)
    print("Tokens:", tokens)
    print("Input IDs:", encoded["input_ids"])
    print("Attention Mask:", encoded["attention_mask"])




print("\n========== SENTIMENT ANALYSIS ==========")

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

sentiment_sentences = [
    "I am very happy with the service.",
    "The product is terrible and disappointing.",
    "The delivery was completed today."
]

for sentence in sentiment_sentences:

    result = sentiment_pipeline(sentence)

    print("\nSentence:", sentence)
    print("Result:", result)



print("\n========== NAMED ENTITY RECOGNITION ==========")

ner_pipeline = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

ner_sentences = [
    "Google was founded in California.",
    "Elon Musk works at Tesla.",
    "Apple is headquartered in the United States."
]

for sentence in ner_sentences:

    result = ner_pipeline(sentence)

    print("\nSentence:", sentence)
    print("Entities:", result)



print("\n========== DATASET PREPARATION ==========")

df = pd.read_csv(data_path / "nlp_dataset.csv")

df = df.dropna(subset=["text", "category", "group"]).copy()

df["text"] = df["text"].astype(str)

labels = sorted(df["category"].unique())

label2id = {label: index for index, label in enumerate(labels)}
id2label = {index: label for label, index in label2id.items()}

df["label"] = df["category"].map(label2id)

print("Dataset shape:", df.shape)
print("Categories:", labels)
print("Category distribution:")
print(df["category"].value_counts())




print("\n========== TRAIN TEST SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(df, groups=df["group"])
)

train_df = df.iloc[train_indices].copy().reset_index(drop=True)
test_df = df.iloc[test_indices].copy().reset_index(drop=True)

print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))

overlap = set(train_df["group"]) & set(test_df["group"])

print("Overlapping groups:", len(overlap))




print("\n========== TOKENIZING DATASET ==========")

train_dataset = Dataset.from_pandas(
    train_df[["text", "label"]]
)

test_dataset = Dataset.from_pandas(
    test_df[["text", "label"]]
)


def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )


train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

test_dataset = test_dataset.map(
    tokenize_function,
    batched=True
)

train_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)

test_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)

print("Tokenization completed.")



print("\n========== LOADING DISTILBERT MODEL ==========")

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)

print("Number of labels:", len(labels))


training_args = TrainingArguments(
    output_dir=str(results_path / "distilbert_training"),
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    logging_steps=10,
    save_strategy="no",
    report_to="none"
)


def compute_metrics(eval_pred):

    logits, actual_labels = eval_pred

    predictions = np.argmax(logits, axis=1)

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    processing_class=tokenizer,
    compute_metrics=compute_metrics
)



print("\n========== DISTILBERT TRAINING ==========")

start_time = time.time()

trainer.train()

training_time = time.time() - start_time

print("Training time:", round(training_time, 4), "seconds")



print("\n========== SAVING MODEL ==========")

trainer.save_model(str(model_path))
tokenizer.save_pretrained(str(model_path))

print("Model saved at:", model_path)



print("\n========== DISTILBERT EVALUATION ==========")

evaluation = trainer.predict(test_dataset)

predictions = np.argmax(
    evaluation.predictions,
    axis=1
)

actual_labels = np.array(test_df["label"])

accuracy = accuracy_score(
    actual_labels,
    predictions
)

macro_f1 = f1_score(
    actual_labels,
    predictions,
    average="macro",
    zero_division=0
)

print("Test Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predictions,
        labels=list(range(len(labels))),
        target_names=labels,
        zero_division=0
    )
)




cm = confusion_matrix(
    actual_labels,
    predictions,
    labels=list(range(len(labels)))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    cmap="Blues",
    xticks_rotation=45
)

plt.title("DistilBERT Confusion Matrix")
plt.tight_layout()

plt.savefig(
    results_path / "distilbert_confusion_matrix.png"
)

plt.show()




print("\n========== INFERENCE TIME ==========")

model = trainer.model
model.to(device)
model.eval()

start_time = time.perf_counter()

for text in test_df["text"]:

    inputs = tokenizer(
        text,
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
        model(**inputs)

total_inference_time = time.perf_counter() - start_time

inference_per_sample = (
    total_inference_time / len(test_df)
)

print(
    "Inference time per sample:",
    round(inference_per_sample, 6),
    "seconds"
)



prediction_df = pd.DataFrame({
    "text": test_df["text"],
    "actual_category": [
        id2label[int(label)]
        for label in actual_labels
    ],
    "predicted_category": [
        id2label[int(label)]
        for label in predictions
    ]
})

prediction_df.to_csv(
    results_path / "distilbert_predictions.csv",
    index=False
)




print("\n========== MODEL COMPARISON ==========")

baseline_path = results_path / "nlp_model_comparison.csv"

baseline_df = pd.read_csv(baseline_path)

model_column = next(
    column for column in baseline_df.columns
    if "model" in column.lower()
)

accuracy_column = next(
    column for column in baseline_df.columns
    if "accuracy" in column.lower()
)

f1_column = next(
    column for column in baseline_df.columns
    if "f1" in column.lower()
)

training_column = next(
    column for column in baseline_df.columns
    if "training" in column.lower()
)

inference_column = next(
    column for column in baseline_df.columns
    if "inference" in column.lower()
)

tfidf_row = baseline_df[
    baseline_df[model_column].astype(str).str.contains(
        "TF-IDF",
        case=False,
        na=False
    )
].iloc[0]

comparison = pd.DataFrame([
    {
        "Model": tfidf_row[model_column],
        "Accuracy": tfidf_row[accuracy_column],
        "Macro F1": tfidf_row[f1_column],
        "Training Time": tfidf_row[training_column],
        "Inference Time Per Sample": tfidf_row[inference_column]
    },
    {
        "Model": "DistilBERT",
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Training Time": training_time,
        "Inference Time Per Sample": inference_per_sample
    }
])

print(comparison.to_string(index=False))

comparison.to_csv(
    results_path / "task4_model_comparison.csv",
    index=False
)



print("\n========== TASK 4 COMPLETED ==========")

print("Model:", model_name)
print("Training epochs:", 3)
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nSaved files:")
print("1. DistilBERT model")
print("2. DistilBERT tokenizer")
print("3. Confusion matrix")
print("4. Predictions")
print("5. Model comparison")


# 1. BERT uses an encoder-only Transformer architecture, while GPT uses a decoder-only architecture.
# 2. BERT understands context from both left and right sides of a word.
# 3. GPT predicts the next token using the previous tokens.
# 4. BERT is commonly used for classification, sentiment analysis, and question answering.
# 5. GPT is commonly used for text generation, conversation, and content completion.