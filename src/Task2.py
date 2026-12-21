
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import copy
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


base_path = Path(__file__).resolve().parent.parent
data_path = base_path / "data"
results_path = base_path / "results"

data_path.mkdir(exist_ok=True)
results_path.mkdir(exist_ok=True)

csv_path = data_path / "breast_cancer.csv"
model_path = results_path / "breast_cancer_model.pth"
scaler_path = results_path / "scaler.joblib"

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# 1. LOAD AND SAVE DATASET

dataset = load_breast_cancer()

df = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

df["target"] = dataset.target

df.to_csv(csv_path, index=False)

print("\n========== DATASET ==========")
print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["target"].value_counts())


# 2. SPLIT DATASET

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\n========== DATA SPLIT ==========")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# 3. FEATURE SCALING

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, scaler_path)

print("\nFeature scaling completed")


# 4. CUSTOM PYTORCH DATASET

class CsvDataset(Dataset):

    def __init__(self, features, labels):

        self.features = torch.tensor(
            np.asarray(features),
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            np.asarray(labels),
            dtype=torch.long
        )

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):

        return self.features[index], self.labels[index]


train_dataset = CsvDataset(
    X_train_scaled,
    y_train.to_numpy()
)

val_dataset = CsvDataset(
    X_val_scaled,
    y_val.to_numpy()
)

test_dataset = CsvDataset(
    X_test_scaled,
    y_test.to_numpy()
)


# 5. DATALOADERS

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

print("\n========== DATALOADERS ==========")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))


# 6. BUILD NEURAL NETWORK

class MLP(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 2)
        )

    def forward(self, x):

        return self.network(x)


model = MLP(input_size=X_train.shape[1]).to(device)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\n========== MODEL ==========")
print(model)
print("\nTotal trainable parameters:", total_parameters)


# 7. LOSS AND OPTIMIZER

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# 8. VALIDATION FUNCTION

def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0
    total_loss = 0

    with torch.no_grad():

        for features, labels in loader:

            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    accuracy = correct / total
    average_loss = total_loss / total

    return average_loss, accuracy


# 9. TRAINING WITH EARLY STOPPING

epochs = 40
patience = 7

best_val_loss = float("inf")
best_model_weights = copy.deepcopy(model.state_dict())

epochs_without_improvement = 0

train_losses = []
val_losses = []
val_accuracies = []

start_time = time.perf_counter()

print("\n========== MODEL TRAINING ==========")

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for features, labels in train_loader:

        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * labels.size(0)

    train_loss = running_loss / len(train_dataset)

    val_loss, val_accuracy = evaluate(
        model,
        val_loader
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accuracies.append(val_accuracy)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_model_weights = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:

        print("\nEarly stopping triggered")

        break


training_time = time.perf_counter() - start_time

model.load_state_dict(best_model_weights)

torch.save(model.state_dict(), model_path)

print("\nTraining completed")
print("Training time:", round(training_time, 2), "seconds")


# 10. SAVE TRAINING HISTORY

history_df = pd.DataFrame({
    "epoch": range(1, len(train_losses) + 1),
    "train_loss": train_losses,
    "val_loss": val_losses,
    "val_accuracy": val_accuracies
})

history_df.to_csv(
    results_path / "training_history.csv",
    index=False
)


# 11. PLOT TRAINING LOSS

plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("PyTorch Training and Validation Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    results_path / "training_loss.png"
)

plt.close()

print("Training graph saved")


# 12. TEST PYTORCH MODEL

test_loss, test_accuracy = evaluate(
    model,
    test_loader
)

print("\n========== PYTORCH TEST RESULTS ==========")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy, 4))


# 13. RELOAD MODEL INTO A NEW INSTANCE

loaded_model = MLP(
    input_size=X_train.shape[1]
).to(device)

loaded_model.load_state_dict(
    torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )
)

loaded_model.eval()

loaded_loss, loaded_accuracy = evaluate(
    loaded_model,
    test_loader
)

print("\n========== RELOADED MODEL ==========")
print("Original Model Accuracy:", round(test_accuracy, 4))
print("Reloaded Model Accuracy:", round(loaded_accuracy, 4))

print(
    "Same Accuracy:",
    np.isclose(test_accuracy, loaded_accuracy)
)


# 14. PYTORCH CONFUSION MATRIX

all_predictions = []
all_labels = []

loaded_model.eval()

with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(device)

        outputs = loaded_model(features)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(labels.numpy())

print("\nPyTorch Confusion Matrix:")
print(
    confusion_matrix(
        all_labels,
        all_predictions
    )
)


# 15. LOGISTIC REGRESSION COMPARISON

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr_start = time.perf_counter()

logistic_model.fit(
    X_train_scaled,
    y_train
)

lr_training_time = time.perf_counter() - lr_start

lr_start = time.perf_counter()

lr_predictions = logistic_model.predict(
    X_test_scaled
)

lr_inference_time = (
    time.perf_counter() - lr_start
) / len(X_test_scaled)

lr_accuracy = accuracy_score(
    y_test,
    lr_predictions
)

lr_f1 = f1_score(
    y_test,
    lr_predictions,
    average="macro"
)


# 16. PYTORCH METRICS

pytorch_accuracy = accuracy_score(
    all_labels,
    all_predictions
)

pytorch_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro"
)

# Warm up the PyTorch model before timing

with torch.no_grad():

    sample = torch.tensor(
        X_test_scaled[:1],
        dtype=torch.float32
    ).to(device)

    loaded_model(sample)

if device.type == "cuda":
    torch.cuda.synchronize()

inference_start = time.perf_counter()

with torch.no_grad():

    for _ in range(100):

        for features, labels in test_loader:

            features = features.to(device)

            loaded_model(features)

if device.type == "cuda":
    torch.cuda.synchronize()

pytorch_inference_time = (
    time.perf_counter() - inference_start
) / (100 * len(X_test_scaled))


# 17. COMPARISON TABLE

comparison = pd.DataFrame({

    "Model": [
        "PyTorch MLP",
        "Logistic Regression"
    ],

    "Accuracy": [
        pytorch_accuracy,
        lr_accuracy
    ],

    "Macro F1": [
        pytorch_f1,
        lr_f1
    ],

    "Training Time (seconds)": [
        training_time,
        lr_training_time
    ],

    "Inference Time Per Sample (seconds)": [
        pytorch_inference_time,
        lr_inference_time
    ]

})

comparison.to_csv(
    results_path / "model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

print("\nComparison saved successfully")


# 18. FINAL SUMMARY

print("\n========== TASK 2 COMPLETED ==========")

print("Dataset: Breast Cancer Wisconsin")
print("Input Features:", X_train.shape[1])
print("Batch Size: 32")
print("Optimizer: Adam")
print("Maximum Epochs: 40")
print("Early Stopping Patience:", patience)

print("Trainable Parameters:", total_parameters)

print("PyTorch Test Accuracy:", round(test_accuracy, 4))
print("Reloaded Accuracy:", round(loaded_accuracy, 4))

print("\nSaved Files:")
print(csv_path)
print(model_path)
print(scaler_path)
print(results_path / "training_loss.png")
print(results_path / "training_history.csv")
print(results_path / "model_comparison.csv")
