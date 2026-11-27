from pathlib import Path

import numpy as np


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

AUDIO_DIR = (
    BASE_DIR
    / "data"
    / "recording_embeddings"
)


# ============================================================
# LOAD AUDIO EMBEDDINGS
# ============================================================

audio_embeddings = np.load(
    AUDIO_DIR
    / "train_embeddings.npy"
)

audio_labels = np.load(
    AUDIO_DIR
    / "train_labels.npy"
)

audio_records = np.load(
    AUDIO_DIR
    / "train_records.npy"
)


print("=" * 60)
print("MULTIMODAL FUSION DEMONSTRATION")
print("=" * 60)

print("\nAudio embedding shape:")
print(audio_embeddings.shape)


# ============================================================
# DEMONSTRATION STRUCTURED FEATURES
# ============================================================

# These are NOT claimed to belong to the actual
# PhysioNet patients.
#
# They simply demonstrate the fusion architecture.

number_of_records = len(
    audio_embeddings
)

rng = np.random.default_rng(42)


structured_features = np.column_stack([

    # Age
    rng.integers(
        30,
        80,
        number_of_records
    ),

    # Cholesterol
    rng.integers(
        150,
        300,
        number_of_records
    ),

    # Heart rate
    rng.integers(
        55,
        110,
        number_of_records
    ),

    # BMI
    rng.uniform(
        18,
        35,
        number_of_records
    ),

    # Physical activity
    rng.uniform(
        0,
        10,
        number_of_records
    )
])


print("\nStructured feature shape:")
print(structured_features.shape)


# ============================================================
# FUSION
# ============================================================

fused_features = np.concatenate(
    [
        structured_features,
        audio_embeddings
    ],
    axis=1
)


print("\n==============================")
print("FUSION RESULT")
print("==============================")

print(
    "Structured features:",
    structured_features.shape[1]
)

print(
    "Audio features:",
    audio_embeddings.shape[1]
)

print(
    "Combined features:",
    fused_features.shape[1]
)

print(
    "\nFinal fused matrix shape:",
    fused_features.shape
)


# ============================================================
# EXAMPLE RECORD
# ============================================================

print("\n==============================")
print("EXAMPLE RECORD")
print("==============================")

print(
    "Recording:",
    audio_records[0]
)

print(
    "Heart sound label:",
    audio_labels[0]
)

print(
    "Structured features:",
    structured_features[0]
)

print(
    "First 10 audio features:",
    audio_embeddings[0][:10]
)


print("\nFusion demonstration complete!")