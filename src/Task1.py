
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path




base_path = Path(__file__).resolve().parent
results_path = base_path / "results"
results_path.mkdir(exist_ok=True)


def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def softmax(x):
    exp_values = np.exp(x - np.max(x))
    return exp_values / np.sum(exp_values)


def relu_derivative(x):
    return (x > 0).astype(float)


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    epsilon = 1e-12

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )



print("\n========== ACTIVATION FUNCTIONS ==========")

print("ReLU:",
      relu(np.array([-2, 0, 3])))

print("Sigmoid:",
      np.round(sigmoid(np.array([-2, 0, 3])), 4))

print("Softmax:",
      np.round(softmax(np.array([2.0, 1.0, 0.1])), 3))


print("\n========== LOSS FUNCTIONS ==========")

y_true = np.array([1, 0])
y_pred = np.array([0.8, 0.2])

print("MSE:", mse(y_true, y_pred))

print("Binary Cross Entropy:",
      cross_entropy(y_true, y_pred))




X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])



def train_xor(learning_rate=0.5, epochs=5000):

    np.random.seed(42)

    W1 = np.random.randn(2, 4) * np.sqrt(2 / 2)
    b1 = np.zeros((1, 4))

    W2 = np.random.randn(4, 1) * np.sqrt(2 / 4)
    b2 = np.zeros((1, 1))

    loss_history = []

    for epoch in range(epochs):

        # Forward propagation

        Z1 = np.dot(X, W1) + b1
        A1 = relu(Z1)

        Z2 = np.dot(A1, W2) + b2
        A2 = sigmoid(Z2)

        # Calculate loss

        loss = cross_entropy(y, A2)

        if not np.isfinite(loss):
            loss_history.append(np.nan)
            break

        loss_history.append(loss)

        # Backpropagation

        m = X.shape[0]

        dZ2 = (A2 - y) / m

        dW2 = np.dot(A1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = np.dot(dZ2, W2.T)

        dZ1 = dA1 * relu_derivative(Z1)

        dW1 = np.dot(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # Gradient descent updates

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    # Final forward propagation

    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2
    predictions = sigmoid(Z2)

    return loss_history, predictions




print("\n========== XOR TRAINING ==========")

loss_history, predictions = train_xor(
    learning_rate=0.5,
    epochs=5000
)

print("Epochs:", len(loss_history))
print("Final Loss:", loss_history[-1])

print("\nXOR Predictions:")

print(np.round(predictions.flatten(), 3))

print("\nPredicted Classes:")

print((predictions >= 0.5).astype(int).flatten())

print("\nActual Classes:")

print(y.flatten())




plt.figure(figsize=(8, 5))

plt.plot(loss_history)

plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")

plt.title("XOR Neural Network Training Loss")

plt.grid()

plt.savefig(
    results_path / "xor_loss_curve.png"
)

plt.show()




print("\n========== LEARNING RATE EXPERIMENT ==========")

learning_rates = [0.01, 0.5, 5]

plt.figure(figsize=(9, 5))

for lr in learning_rates:

    losses, preds = train_xor(
        learning_rate=lr,
        epochs=5000
    )

    print(
        f"Learning Rate: {lr}, "
        f"Final Loss: {losses[-1]}"
    )

    plt.plot(
        np.arange(1, len(losses) + 1),
        losses,
        label=f"Learning Rate = {lr}"
    )

plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")

plt.title("Learning Rate Comparison")

plt.legend()
plt.grid()

plt.savefig(
    results_path / "learning_rate_comparison.png"
)

plt.show()



print("\n========== MANUAL GRADIENT CALCULATION ==========")

w = 1
x = 2
b = 0
t = 10

prediction = w * x + b

loss = (prediction - t) ** 2

dw = 2 * (prediction - t) * x

db = 2 * (prediction - t)

print("Loss:", loss)

print("Manual dw:", dw)

print("Manual db:", db)


# ==========================================
# 11. PYTORCH AUTOGRAD VERIFICATION
# ==========================================

print("\n========== PYTORCH AUTOGRAD ==========")

w_tensor = torch.tensor(
    1.0,
    requires_grad=True
)

b_tensor = torch.tensor(
    0.0,
    requires_grad=True
)

x_tensor = torch.tensor(2.0)

t_tensor = torch.tensor(10.0)

prediction = w_tensor * x_tensor + b_tensor

loss = (prediction - t_tensor) ** 2

loss.backward()

print("Autograd w.grad:", w_tensor.grad.item())

print("Autograd b.grad:", b_tensor.grad.item())




# ========== REGULARISATION CONCEPTS ==========


# Dropout:
# Randomly disables some neurons during training.
# It reduces overfitting and improves generalisation.

# Batch Normalization:
# Normalizes layer activations within a mini-batch.
# It helps stabilize and speed up neural network training.

# Early Stopping:
# Stops training when validation performance stops improving.
# It prevents unnecessary training and reduces overfitting.




print("XOR Network: 2-4-1")
print("Hidden Activation: ReLU")
print("Output Activation: Sigmoid")
print("Loss Function: Binary Cross Entropy")
print("Optimizer: Gradient Descent")
print("Epochs: 5000")
print("Learning Rate: 0.5")

print("\nSaved graphs:")

print(results_path / "xor_loss_curve.png")

print(results_path / "learning_rate_comparison.png")
