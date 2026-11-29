import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def load_data():
    train_df = pd.read_csv("mnist_train.csv")
    test_df = pd.read_csv("mnist_test.csv")

    # Keep only digits 0 through 4
    train_df = train_df[train_df["label"].isin(range(5))]
    test_df = test_df[test_df["label"].isin(range(5))]

    # Separate input features and class labels
    X_train = train_df.drop("label", axis=1).to_numpy()
    y_train = train_df["label"].to_numpy()

    X_test = test_df.drop("label", axis=1).to_numpy()
    y_test = test_df["label"].to_numpy()

    # Normalize pixel values from [0, 255] to [0, 1]
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    # Reserve 10% of training data for validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.10,
        random_state=42,
        stratify=y_train
    )

    return X_train, X_val, X_test, y_train, y_val, y_test

X_train, X_val, X_test, y_train, y_val, y_test = load_data()

print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Testing set:", X_test.shape)

print("Classes:", np.unique(y_train))