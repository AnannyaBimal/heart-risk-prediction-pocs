from pathlib import Path

import numpy as np
import torch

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

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "audio_embeddings"
)

OUTPUT_DIR.mkdir(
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
# EXTRACT FUNCTION
# ============================================================

def extract_embeddings(
    X,
    batch_size=16
):

    embeddings = []

    with torch.no_grad():

        for start in range(
            0,
            len(X),
            batch_size
        ):

            batch = X[
                start:start + batch_size
            ]

            batch = torch.tensor(
                batch,
                dtype=torch.float32
            ).to(device)

            embedding = model.extract_embedding(
                batch
            )

            embeddings.append(
                embedding.cpu().numpy()
            )

    return np.concatenate(
        embeddings,
        axis=0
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

    X = np.load(
        DATA_DIR
        / f"X_{split}.npy"
    )

    embeddings = extract_embeddings(
        X
    )

    output_path = (
        OUTPUT_DIR
        / f"{split}_audio_embeddings.npy"
    )

    np.save(
        output_path,
        embeddings
    )

    print(
        "Input shape:",
        X.shape
    )

    print(
        "Embedding shape:",
        embeddings.shape
    )

    print(
        "Saved:",
        output_path
    )


print("\n" + "=" * 60)
print("AUDIO EMBEDDING EXTRACTION COMPLETE")
print("=" * 60)