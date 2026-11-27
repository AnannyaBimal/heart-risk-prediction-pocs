import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

from fusion_model import MultimodalFusionModel


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

AUDIO_PATH = (
    BASE_DIR
    / "data"
    / "recording_embeddings"
    / "train_embeddings.npy"
)

TEXT_PATH = (
    BASE_DIR
    / "data"
    / "text_embeddings"
    / "clinical_text_embeddings.npy"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)


# ============================================================
# LOAD EMBEDDINGS
# ============================================================

print("\nLoading audio embeddings...")

audio_embeddings = np.load(AUDIO_PATH)

print("Audio shape:", audio_embeddings.shape)


print("\nLoading text embeddings...")

text_embeddings = np.load(TEXT_PATH)

print("Text shape:", text_embeddings.shape)


# ============================================================
# CREATE DEMO MULTIMODAL DATA
# ============================================================

# We cannot claim these audio/text samples belong to
# the same patients as the structured heart-risk dataset.
#
# Therefore, this creates synthetic structured features
# purely to demonstrate the fusion architecture.

np.random.seed(42)

n_samples = min(
    len(audio_embeddings),
    len(text_embeddings),
    500
)

audio_embeddings = audio_embeddings[:n_samples]

text_embeddings = text_embeddings[:n_samples]


# Synthetic structured representation
structured = np.random.normal(
    0,
    1,
    size=(n_samples, 5)
).astype(np.float32)


# ============================================================
# CREATE DEMONSTRATION LABEL
# ============================================================

# Demonstration risk signal.
#
# This is NOT a clinical label.
# It simply allows us to train and demonstrate the
# multimodal fusion network.

audio_signal = np.mean(
    np.abs(audio_embeddings),
    axis=1
)

text_signal = np.mean(
    np.abs(text_embeddings),
    axis=1
)

structured_signal = np.mean(
    structured,
    axis=1
)

risk_signal = (
    0.4 * audio_signal
    + 0.3 * text_signal
    + 0.3 * structured_signal
)

threshold = np.median(risk_signal)

labels = (
    risk_signal > threshold
).astype(np.float32)


# ============================================================
# NORMALIZE INPUTS
# ============================================================

def normalize(x):

    mean = x.mean(axis=0)

    std = x.std(axis=0) + 1e-8

    return (
        (x - mean) / std,
        mean,
        std
    )


structured, structured_mean, structured_std = normalize(
    structured
)

audio_embeddings, audio_mean, audio_std = normalize(
    audio_embeddings
)

text_embeddings, text_mean, text_std = normalize(
    text_embeddings
)


# ============================================================
# CONVERT TO TENSORS
# ============================================================

structured_tensor = torch.tensor(
    structured,
    dtype=torch.float32
)

audio_tensor = torch.tensor(
    audio_embeddings,
    dtype=torch.float32
)

text_tensor = torch.tensor(
    text_embeddings,
    dtype=torch.float32
)

label_tensor = torch.tensor(
    labels,
    dtype=torch.float32
).unsqueeze(1)


dataset = TensorDataset(
    structured_tensor,
    audio_tensor,
    text_tensor,
    label_tensor
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)


# ============================================================
# MODEL
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing device:", device)

model = MultimodalFusionModel(
    structured_dim=5,
    audio_dim=64,
    text_dim=768
)

model = model.to(device)


# ============================================================
# TRAINING
# ============================================================

criterion = torch.nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

EPOCHS = 15


print("\nTraining fusion model...\n")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for (
        structured_batch,
        audio_batch,
        text_batch,
        labels_batch
    ) in loader:

        structured_batch = structured_batch.to(device)
        audio_batch = audio_batch.to(device)
        text_batch = text_batch.to(device)
        labels_batch = labels_batch.to(device)

        optimizer.zero_grad()

        outputs = model(
            structured_batch,
            audio_batch,
            text_batch
        )

        loss = criterion(
            outputs,
            labels_batch
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} "
        f"- Loss: {avg_loss:.4f}"
    )


# ============================================================
# SAVE MODEL
# ============================================================

model_path = MODEL_DIR / "multimodal_fusion.pt"

torch.save(
    model.state_dict(),
    model_path
)


# Save normalization parameters
np.savez(
    MODEL_DIR / "fusion_normalization.npz",

    structured_mean=structured_mean,
    structured_std=structured_std,

    audio_mean=audio_mean,
    audio_std=audio_std,

    text_mean=text_mean,
    text_std=text_std
)


print("\n==============================")
print("FUSION TRAINING COMPLETE")
print("==============================")

print("Model saved to:")
print(model_path)

print("\nNormalization parameters saved.")

print("\nNOTE:")
print("This is a technical POC demonstration.")
print("The training labels are synthetic and")
print("must NOT be interpreted as clinical labels.")