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

def train_ann(
    num_hiddens=(16, 32),
    learning_rate=0.001,
    num_epochs=1000,
    batch_size=100
):
    model = MLPClassifier(
        hidden_layer_sizes=num_hiddens,
        activation="relu",
        solver="sgd",
        learning_rate="constant",
        learning_rate_init=learning_rate,
        batch_size=batch_size,
        alpha=0.0,
        momentum=0.0,
        nesterovs_momentum=False,
        max_iter=1,
        shuffle=True,
        early_stopping=False,
        random_state=42
    )

    training_errors = []
    validation_errors = []

    classes = np.arange(5)

    for epoch in range(num_epochs):

        # Train the neural network for one epoch
        model.partial_fit(
            X_train,
            y_train,
            classes=classes
        )

        # Generate predictions
        train_predictions = model.predict(X_train)
        val_predictions = model.predict(X_val)

        # Calculate classification errors
        train_error = 1 - accuracy_score(
            y_train, train_predictions
        )

        val_error = 1 - accuracy_score(
            y_val, val_predictions
        )

        # Record errors for plotting
        training_errors.append(train_error)
        validation_errors.append(val_error)

        # Display progress every 100 epochs
        if (epoch + 1) % 100 == 0:
            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"Training Error: {train_error:.4f} | "
                f"Validation Error: {val_error:.4f}"
            )

    return model, training_errors, validation_errors