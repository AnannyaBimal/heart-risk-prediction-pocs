from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from audio_model import HeartSoundCNN


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    BASE_DIR
    / "data"
    / "processed_audio"
)

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "heart_sound_cnn.pt"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# LOAD TEST DATA
# ============================================================

X_test = np.load(
    DATA_DIR / "X_test.npy"
)

y_test = np.load(
    DATA_DIR / "y_test.npy"
)


test_dataset = TensorDataset(
    torch.tensor(X_test),
    torch.tensor(y_test).float()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)


# ============================================================
# LOAD MODEL
# ============================================================

model = HeartSoundCNN()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model = model.to(device)

model.eval()


# ============================================================
# PREDICTIONS
# ============================================================

all_predictions = []
all_probabilities = []
all_true = []


with torch.no_grad():

    for X_batch, y_batch in test_loader:

        X_batch = X_batch.to(device)

        outputs = model(X_batch)

        outputs = outputs.squeeze(1)

        probabilities = torch.sigmoid(
            outputs
        )

        predictions = (
            probabilities >= 0.5
        ).int()


        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

        all_true.extend(
            y_batch.numpy().astype(int)
        )


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    all_true,
    all_predictions
)

precision = precision_score(
    all_true,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_true,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_true,
    all_predictions,
    zero_division=0
)

cm = confusion_matrix(
    all_true,
    all_predictions
)


# ============================================================
# RESULTS
# ============================================================

print("=" * 60)
print("HEART SOUND CNN EVALUATION")
print("=" * 60)

print(
    f"\nAccuracy:  {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall:    {recall:.4f}"
)

print(
    f"F1 Score:  {f1:.4f}"
)

print("\nConfusion Matrix:")

print(cm)

print("\nClassification Report:")

print(
    classification_report(
        all_true,
        all_predictions,
        target_names=[
            "Normal",
            "Abnormal"
        ],
        zero_division=0
    )
)