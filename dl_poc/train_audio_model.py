from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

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

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("HEART SOUND CNN TRAINING")
print("=" * 60)

print("\nDevice:", device)


# ============================================================
# LOAD DATA
# ============================================================

X_train = np.load(
    DATA_DIR / "X_train.npy"
)

y_train = np.load(
    DATA_DIR / "y_train.npy"
)

X_val = np.load(
    DATA_DIR / "X_val.npy"
)

y_val = np.load(
    DATA_DIR / "y_val.npy"
)


print("\nTraining data:", X_train.shape)
print("Validation data:", X_val.shape)


# ============================================================
# PYTORCH DATASETS
# ============================================================

train_dataset = TensorDataset(
    torch.tensor(X_train),
    torch.tensor(y_train).float()
)

val_dataset = TensorDataset(
    torch.tensor(X_val),
    torch.tensor(y_val).float()
)


train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)


# ============================================================
# MODEL
# ============================================================

model = HeartSoundCNN()

model = model.to(device)


# ============================================================
# HANDLE CLASS IMBALANCE
# ============================================================

normal_count = np.sum(y_train == 0)

abnormal_count = np.sum(y_train == 1)

pos_weight = normal_count / abnormal_count

print("\nNormal training chunks:", normal_count)
print("Abnormal training chunks:", abnormal_count)

print("Positive class weight:", pos_weight)


criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        pos_weight,
        dtype=torch.float32,
        device=device
    )
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# ============================================================
# TRAINING
# ============================================================

EPOCHS = 10


for epoch in range(EPOCHS):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    train_loss = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)

        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(X_batch)

        outputs = outputs.squeeze(1)

        loss = criterion(
            outputs,
            y_batch
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item()


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_loss = 0

    correct = 0

    total = 0


    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(device)

            y_batch = y_batch.to(device)

            outputs = model(X_batch)

            outputs = outputs.squeeze(1)

            loss = criterion(
                outputs,
                y_batch
            )

            val_loss += loss.item()

            probabilities = torch.sigmoid(
                outputs
            )

            predictions = (
                probabilities >= 0.5
            ).float()

            correct += (
                predictions == y_batch
            ).sum().item()

            total += y_batch.size(0)


    train_loss /= len(train_loader)

    val_loss /= len(val_loader)

    val_accuracy = correct / total


    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
    )

    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Validation Loss: {val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy:.4f}"
    )


# ============================================================
# SAVE MODEL
# ============================================================

MODEL_PATH = (
    MODEL_DIR
    / "heart_sound_cnn.pt"
)

torch.save(
    model.state_dict(),
    MODEL_PATH
)


print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print("\nModel saved to:")

print(MODEL_PATH)