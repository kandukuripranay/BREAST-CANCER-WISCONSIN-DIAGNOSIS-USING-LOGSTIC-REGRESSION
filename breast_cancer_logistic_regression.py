"""Breast cancer diagnosis (malignant vs benign) with logistic regression written in NumPy."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def initialize_weights_and_bias(dimension):
    w = np.random.randn(dimension, 1) * 0.01
    b = 0.0
    return w, b


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def forward_backward_propagation(w, b, x_train, y_train):
    m = x_train.shape[1]
    y_head = sigmoid(np.dot(w.T, x_train) + b)
    cost = (-1 / m) * np.sum(y_train * np.log(y_head) + (1 - y_train) * np.log(1 - y_head))
    gradients = {
        "derivative_weight": (1 / m) * np.dot(x_train, (y_head - y_train).T),
        "derivative_bias": (1 / m) * np.sum(y_head - y_train),
    }
    return cost, gradients


def update(w, b, x_train, y_train, learning_rate, num_iterations):
    """Train with gradient descent."""
    for i in range(num_iterations):
        cost, gradients = forward_backward_propagation(w, b, x_train, y_train)
        w = w - learning_rate * gradients["derivative_weight"]
        b = b - learning_rate * gradients["derivative_bias"]
        if i % 100 == 0:
            print(f"Cost after iteration {i}: {cost:.4f}")
    return w, b


def predict(w, b, x):
    """Return 1 (malignant) if the probability is above 0.5, else 0 (benign)."""
    return (sigmoid(np.dot(w.T, x) + b)[0] > 0.5).astype(int)


def logistic_regression(x_train, y_train, x_test, y_test, learning_rate=0.01, num_iterations=1000):
    w, b = initialize_weights_and_bias(x_train.shape[0])
    w, b = update(w, b, x_train, y_train, learning_rate, num_iterations)
    for label, x, y in (("Train", x_train, y_train), ("Test", x_test, y_test)):
        print(f"{label} accuracy: {np.mean(predict(w, b, x) == y) * 100:.2f}%")
    pred = predict(w, b, x_test)
    tp = np.sum((pred == 1) & (y_test == 1))
    fn = np.sum((pred == 0) & (y_test == 1))
    fp = np.sum((pred == 1) & (y_test == 0))
    tn = np.sum((pred == 0) & (y_test == 0))
    print(f"Test confusion matrix: TP={tp} FN={fn} FP={fp} TN={tn}")


if __name__ == "__main__":
    np.random.seed(42)
    data = pd.read_csv("data.csv")
    data = data.drop(columns=["Unnamed: 32", "id"], errors="ignore")
    y = data["diagnosis"].map({"M": 1, "B": 0}).values
    x_data = data.drop(columns=["diagnosis"])
    x = (x_data - x_data.min()) / (x_data.max() - x_data.min())  # min-max scaling

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.15, random_state=42)
    logistic_regression(x_train.values.T, y_train, x_test.values.T, y_test)
