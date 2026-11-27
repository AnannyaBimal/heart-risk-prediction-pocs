from pathlib import Path

import numpy as np


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = (
    BASE_DIR
    / "data"
    / "processed_audio"
)

EMBEDDING_DIR = (
    BASE_DIR
    / "data"
    / "audio_embeddings"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "recording_embeddings"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# FUNCTION
# ============================================================

def aggregate_embeddings(
    split
):

    embeddings = np.load(
        EMBEDDING_DIR
        / f"{split}_audio_embeddings.npy"
    )

    record_names = np.load(
        PROCESSED_DIR
        / f"records_{split}.npy"
    )

    labels = np.load(
        PROCESSED_DIR
        / f"y_{split}.npy"
    )

    unique_records = np.unique(
        record_names
    )

    recording_embeddings = []
    recording_labels = []
    recording_ids = []


    for record in unique_records:

        mask = (
            record_names == record
        )

        record_embedding = (
            embeddings[mask].mean(axis=0)
        )

        record_label = labels[mask][0]

        recording_embeddings.append(
            record_embedding
        )

        recording_labels.append(
            record_label
        )

        recording_ids.append(
            record
        )


    recording_embeddings = np.array(
        recording_embeddings,
        dtype=np.float32
    )

    recording_labels = np.array(
        recording_labels,
        dtype=np.int64
    )

    recording_ids = np.array(
        recording_ids
    )


    return (
        recording_embeddings,
        recording_labels,
        recording_ids
    )


# ============================================================
# PROCESS ALL SPLITS
# ============================================================

for split in [
    "train",
    "val",
    "test"
]:

    print(
        f"\nProcessing {split}..."
    )

    embeddings, labels, records = (
        aggregate_embeddings(split)
    )

    np.save(
        OUTPUT_DIR
        / f"{split}_embeddings.npy",
        embeddings
    )

    np.save(
        OUTPUT_DIR
        / f"{split}_labels.npy",
        labels
    )

    np.save(
        OUTPUT_DIR
        / f"{split}_records.npy",
        records
    )

    print(
        "Recordings:",
        len(records)
    )

    print(
        "Embedding shape:",
        embeddings.shape
    )


print("\n" + "=" * 60)
print("RECORDING-LEVEL EMBEDDINGS CREATED")
print("=" * 60)