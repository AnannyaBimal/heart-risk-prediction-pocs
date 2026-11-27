from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    BASE_DIR
    / "data"
    / "heart_sounds"
    / "training-f"
)

REFERENCE_FILE = DATA_DIR / "REFERENCE.csv"

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed_audio"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 2000
CHUNK_SECONDS = 5
CHUNK_SIZE = SAMPLE_RATE * CHUNK_SECONDS

RANDOM_SEED = 42


# ============================================================
# LOAD LABELS
# ============================================================

labels_df = pd.read_csv(
    REFERENCE_FILE,
    header=None,
    names=["record", "label"]
)

# Convert:
# -1 → 0 = Normal
#  1 → 1 = Abnormal

labels_df["label"] = labels_df["label"].map({
    -1: 0,
    1: 1
})


# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

from sklearn.model_selection import train_test_split


train_df, temp_df = train_test_split(
    labels_df,
    test_size=0.30,
    stratify=labels_df["label"],
    random_state=RANDOM_SEED
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=RANDOM_SEED
)


print("=" * 60)
print("AUDIO DATASET SPLIT")
print("=" * 60)

print("\nTotal recordings:", len(labels_df))
print("Training recordings:", len(train_df))
print("Validation recordings:", len(val_df))
print("Testing recordings:", len(test_df))

print("\nTraining labels:")
print(train_df["label"].value_counts())

print("\nValidation labels:")
print(val_df["label"].value_counts())

print("\nTesting labels:")
print(test_df["label"].value_counts())


# ============================================================
# FUNCTION TO PROCESS RECORDINGS
# ============================================================

def process_recordings(record_df):

    chunks = []
    labels = []
    record_names = []

    for _, row in record_df.iterrows():

        record_name = row["record"]
        label = int(row["label"])

        wav_path = DATA_DIR / f"{record_name}.wav"

        if not wav_path.exists():
            print("Missing:", wav_path)
            continue

        # Load audio
        audio, sample_rate = sf.read(wav_path)

        # Convert stereo → mono
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Check sample rate
        if sample_rate != SAMPLE_RATE:
            print(
                f"Skipping {record_name}: "
                f"{sample_rate} Hz"
            )
            continue

        audio = audio.astype(np.float32)

        # Normalize amplitude
        max_value = np.max(np.abs(audio))

        if max_value > 0:
            audio = audio / max_value

        # Number of complete chunks
        num_chunks = len(audio) // CHUNK_SIZE

        for chunk_index in range(num_chunks):

            start = chunk_index * CHUNK_SIZE
            end = start + CHUNK_SIZE

            chunk = audio[start:end]

            if len(chunk) != CHUNK_SIZE:
                continue

            chunks.append(chunk)
            labels.append(label)
            record_names.append(record_name)

    return (
        np.array(chunks, dtype=np.float32),
        np.array(labels, dtype=np.int64),
        np.array(record_names)
    )


# ============================================================
# PROCESS EACH SPLIT
# ============================================================

print("\nProcessing training recordings...")

X_train, y_train, records_train = process_recordings(
    train_df
)

print("Training chunks:", len(X_train))


print("\nProcessing validation recordings...")

X_val, y_val, records_val = process_recordings(
    val_df
)

print("Validation chunks:", len(X_val))


print("\nProcessing testing recordings...")

X_test, y_test, records_test = process_recordings(
    test_df
)

print("Testing chunks:", len(X_test))


# ============================================================
# SAVE DATA
# ============================================================

np.save(
    OUTPUT_DIR / "X_train.npy",
    X_train
)

np.save(
    OUTPUT_DIR / "y_train.npy",
    y_train
)

np.save(
    OUTPUT_DIR / "records_train.npy",
    records_train
)


np.save(
    OUTPUT_DIR / "X_val.npy",
    X_val
)

np.save(
    OUTPUT_DIR / "y_val.npy",
    y_val
)

np.save(
    OUTPUT_DIR / "records_val.npy",
    records_val
)


np.save(
    OUTPUT_DIR / "X_test.npy",
    X_test
)

np.save(
    OUTPUT_DIR / "y_test.npy",
    y_test
)

np.save(
    OUTPUT_DIR / "records_test.npy",
    records_test
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETE")
print("=" * 60)

print("\nSaved to:")
print(OUTPUT_DIR)

print("\nShapes:")

print("X_train:", X_train.shape)
print("X_val:  ", X_val.shape)
print("X_test: ", X_test.shape)

print("\nLabels:")
print("y_train:", y_train.shape)
print("y_val:  ", y_val.shape)
print("y_test: ", y_test.shape)