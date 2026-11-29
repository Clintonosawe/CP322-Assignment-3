from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def load_data():

    base_dir = Path(__file__).resolve().parent
    train_df = pd.read_csv(base_dir / "mnist_train.csv")
    test_df = pd.read_csv(base_dir / "mnist_test.csv")

    # Keep only digits 0 through 4
    train_df = train_df[train_df["label"].isin(range(5))]
    test_df = test_df[test_df["label"].isin(range(5))]

    # Separate input features and class labels
    X_train = train_df.drop("label", axis=1).to_numpy()
    y_train = train_df["label"].to_numpy()

    X_test = test_df.drop("label", axis=1).to_numpy()
    y_test = test_df["label"].to_numpy()

    # Normalize pixel values from [0, 255] to [0, 1]
    X_train = X_train.astype(np.float64) / 255.0
    X_test = X_test.astype(np.float64) / 255.0

    # Reserve 10% of training data for validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.10,
        random_state=42,
        stratify=y_train
    )

    # Validate input features
    for name, data in [
        ("Training", X_train),
        ("Validation", X_val),
        ("Testing", X_test)
    ]:
        print(f"\n{name} dataset:")
        print("Shape:", data.shape)
        print("Data type:", data.dtype)
        print("Minimum value:", np.min(data))
        print("Maximum value:", np.max(data))
        print("Contains NaN:", np.isnan(data).any())
        print("Contains infinity:", np.isinf(data).any())

        assert np.isfinite(data).all(), "Invalid numerical values"
        assert np.all((data >= 0) & (data <= 1)), "Invalid pixel range"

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

    print("\nStarting neural network training...", flush=True)
    print(f"Hidden layers: {num_hiddens}")
    print(f"Learning rate: {learning_rate}")
    print(f"Batch size: {batch_size}")
    print(f"Number of epochs: {num_epochs}", flush=True)

    for epoch in range(num_epochs):

        # Train the neural network for one epoch
        model.partial_fit(
            X_train,
            y_train,
            classes=classes
        )

        # Check for invalid weights and biases
        for parameter in model.coefs_ + model.intercepts_:
            if not np.isfinite(parameter).all():
                raise FloatingPointError(
                    f"Invalid parameters at epoch {epoch + 1}"
                )

        # Check training loss
        if not np.isfinite(model.loss_):
            raise FloatingPointError(
                f"Invalid loss at epoch {epoch + 1}"
            )

        # Generate class probabilities
        train_probs = model.predict_proba(X_train)
        val_probs = model.predict_proba(X_val)

        # Check prediction probabilities
        if not (
            np.isfinite(train_probs).all()
            and np.isfinite(val_probs).all()
        ):
            raise FloatingPointError(
                f"Invalid predictions at epoch {epoch + 1}"
            )

        # Convert probabilities into predicted classes
        train_predictions = model.classes_[
            np.argmax(train_probs, axis=1)
        ]

        val_predictions = model.classes_[
            np.argmax(val_probs, axis=1)
        ]

        # Calculate classification errors
        train_error = 1 - accuracy_score(
            y_train, train_predictions
        )

        val_error = 1 - accuracy_score(
            y_val, val_predictions
        )

        # Store errors for plotting
        training_errors.append(train_error)
        validation_errors.append(val_error)

        # Display training progress
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"Loss: {model.loss_:.6f} | "
                f"Training Error: {train_error:.4f} | "
                f"Validation Error: {val_error:.4f}",
                    flush=True
            )

    return model, training_errors, validation_errors

baseline_model, train_errors, val_errors = train_ann(
    num_hiddens=(16, 32),
    learning_rate=0.001,
    num_epochs=1000,
    batch_size=100
)

# Evaluate the baseline neural network
train_accuracy = baseline_model.score(X_train, y_train)
val_accuracy = baseline_model.score(X_val, y_val)
test_accuracy = baseline_model.score(X_test, y_test)

# Summarize classification performance
baseline_results = pd.DataFrame({
    "Dataset": ["Training", "Validation", "Testing"],

    "Accuracy (%)": [
        train_accuracy * 100,
        val_accuracy * 100,
        test_accuracy * 100
    ],

    "Error (%)": [
        (1 - train_accuracy) * 100,
        (1 - val_accuracy) * 100,
        (1 - test_accuracy) * 100
    ]
})

print("\nBaseline Neural Network Results:")
print(baseline_results.round(4).to_string(index=False))

epochs = np.arange(1, len(train_errors) + 1)

plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    np.array(train_errors) * 100,
    label="Training Error",
    color="blue"
)

plt.plot(
    epochs,
    np.array(val_errors) * 100,
    label="Validation Error",
    color="red"
)

plt.xlabel("Epoch")
plt.ylabel("Classification Error (%)")
plt.title("ANN Training and Validation Error Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("part1a_error_curves.png", dpi=300)
plt.close()
print("Part 1(a) graph successfully saved.", flush=True)

# Part 1b: Experiment with different learning rates
learning_rates = [0.0001, 0.001, 0.01, 0.1, 1.0]

lr_results = {}
lr_summary = []

for lr in learning_rates:

    print(f"\nTraining with learning rate = {lr}")

    try:
        # Reuse the baseline to avoid duplicate training
        if lr == 0.001:
            model = baseline_model
            train_history = train_errors
            val_history = val_errors
        else:
            model, train_history, val_history = train_ann(
                num_hiddens=(16, 32),
                learning_rate=lr,
                num_epochs=1000,
                batch_size=100
            )

        lr_results[lr] = {
            "model": model,
            "training_errors": train_history,
            "validation_errors": val_history
        }

        lr_summary.append({
            "Learning Rate": lr,
            "Training Error (%)": train_history[-1] * 100,
            "Validation Error (%)": val_history[-1] * 100,
            "Best Validation Error (%)": min(val_history) * 100,
            "Best Epoch": np.argmin(val_history) + 1,
            "Status": "Completed"
        })

    except (ValueError, FloatingPointError) as error:

        print(f"Training failed: {error}")

        lr_summary.append({
            "Learning Rate": lr,
            "Status": "Failed"
        })

lr_df = pd.DataFrame(lr_summary)
print(lr_df.round(4).to_string(index=False))

# Part 1(b): Learning Rate Error Curves
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for lr, results in lr_results.items():

    train_history = np.array(results["training_errors"]) * 100
    val_history = np.array(results["validation_errors"]) * 100

    epochs = np.arange(1, len(train_history) + 1)

    # Training error curves
    axes[0].plot(
        epochs,
        train_history,
        label=f"LR = {lr}",
        linewidth=1.5
    )

    # Validation error curves
    axes[1].plot(
        epochs,
        val_history,
        label=f"LR = {lr}",
        linewidth=1.5
    )

axes[0].set_title("Effect of Learning Rate on Training Error")
axes[1].set_title("Effect of Learning Rate on Validation Error")

for ax in axes:
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Classification Error (%)")
    ax.legend(title="Learning Rate")
    ax.grid(alpha=0.3)
    ax.set_xlim(1, 1000)
    ax.set_ylim(bottom=0)

fig.suptitle(
    "ANN Convergence: Learning Rate Comparison",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig("part1b_learning_rates.png", dpi=300)
plt.close(fig)

print("\nLearning rate graphs successfully saved.", flush=True)

# ==================================================
# Part 1(b): Mini-Batch Size Experiments
# ==================================================

batch_sizes = [10, 50, 100, 500, 1000]

batch_results = {}
batch_summary = []

for batch in batch_sizes:

    print(f"\nTraining with batch size = {batch}")

    # Reuse the baseline model
    if batch == 100:
        model = baseline_model
        train_history = train_errors
        val_history = val_errors
    else:
        model, train_history, val_history = train_ann(
            num_hiddens=(16, 32),
            learning_rate=0.001,
            num_epochs=1000,
            batch_size=batch
        )

    batch_results[batch] = {
        "model": model,
        "training_errors": train_history,
        "validation_errors": val_history
    }

    batch_summary.append({
        "Batch Size": batch,
        "Training Error (%)": train_history[-1] * 100,
        "Validation Error (%)": val_history[-1] * 100,
        "Best Validation Error (%)": min(val_history) * 100,
        "Best Epoch": np.argmin(val_history) + 1
    })

batch_df = pd.DataFrame(batch_summary)

print(batch_df.round(4).to_string(index=False))

# ==================================================
# Part 1(b): Mini-Batch Size Error Curves
# ==================================================

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for batch, results in batch_results.items():

    train_history = np.array(results["training_errors"]) * 100
    val_history = np.array(results["validation_errors"]) * 100

    epochs = np.arange(1, len(train_history) + 1)

    # Plot training error
    axes[0].plot(
        epochs,
        train_history,
        label=f"Batch = {batch}",
        linewidth=1.5
    )

    # Plot validation error
    axes[1].plot(
        epochs,
        val_history,
        label=f"Batch = {batch}",
        linewidth=1.5
    )

axes[0].set_title("Effect of Batch Size on Training Error")
axes[1].set_title("Effect of Batch Size on Validation Error")

for ax in axes:
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Classification Error (%)")
    ax.legend(title="Batch Size")
    ax.grid(alpha=0.3)
    ax.set_xlim(1, 1000)
    ax.set_ylim(bottom=0)

fig.suptitle(
    "ANN Convergence: Mini-Batch Size Comparison",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout()
fig.savefig("part1b_batch_sizes.png", dpi=300)
plt.close(fig)

print("\nMini-batch size graphs successfully saved.", flush=True)