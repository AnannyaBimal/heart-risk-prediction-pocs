import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "mimic_transcripts.csv"

OUTPUT_DIR = BASE_DIR / "data" / "text_embeddings"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 1000
MAX_LENGTH = 128
BATCH_SIZE = 8

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading clinical/EHR dataset...")

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# ============================================================
# CREATE CLINICAL TEXT
# ============================================================

# Combine useful text fields when available
for column in ["test_name", "description", "comments"]:
    if column not in df.columns:
        df[column] = ""

df["clinical_text"] = (
    df["test_name"].fillna("").astype(str)
    + " | "
    + df["description"].fillna("").astype(str)
    + " | "
    + df["comments"].fillna("").astype(str)
)

# Remove empty text
df = df[df["clinical_text"].str.strip().str.len() > 10]

# Remove duplicate text
df = df.drop_duplicates(subset=["clinical_text"])

print("Usable text records:", len(df))


# ============================================================
# SAMPLE DATA FOR POC
# ============================================================

sample_size = min(SAMPLE_SIZE, len(df))

df = df.sample(
    n=sample_size,
    random_state=42
).reset_index(drop=True)

print("Using samples:", len(df))


# ============================================================
# LOAD CLINICALBERT
# ============================================================

print("\nLoading ClinicalBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModel.from_pretrained(MODEL_NAME)

model = model.to(DEVICE)
model.eval()

print("ClinicalBERT loaded!")
print("Device:", DEVICE)


# ============================================================
# GENERATE EMBEDDINGS
# ============================================================

embeddings = []

print("\nGenerating embeddings...")

for start in range(0, len(df), BATCH_SIZE):

    batch_texts = df["clinical_text"].iloc[
        start:start + BATCH_SIZE
    ].tolist()

    inputs = tokenizer(
        batch_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        # CLS token representation
        batch_embeddings = outputs.last_hidden_state[:, 0, :]

    embeddings.append(
        batch_embeddings.cpu().numpy()
    )

    print(
        f"Processed {min(start + BATCH_SIZE, len(df))}"
        f"/{len(df)}"
    )


# ============================================================
# COMBINE EMBEDDINGS
# ============================================================

embeddings = np.vstack(embeddings)

print("\nEmbedding shape:")
print(embeddings.shape)


# ============================================================
# SAVE
# ============================================================

np.save(
    OUTPUT_DIR / "clinical_text_embeddings.npy",
    embeddings
)

# Save metadata separately
metadata_columns = [
    column
    for column in [
        "subject_id",
        "hadm_id",
        "test_name",
        "description",
        "comments"
    ]
    if column in df.columns
]

df[metadata_columns].to_csv(
    OUTPUT_DIR / "text_metadata.csv",
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n==============================")
print("TEXT EMBEDDING COMPLETE")
print("==============================")

print("Embeddings saved to:")
print(OUTPUT_DIR / "clinical_text_embeddings.npy")

print("\nMetadata saved to:")
print(OUTPUT_DIR / "text_metadata.csv")

print("\nFinal embedding shape:")
print(embeddings.shape)

print("\nEach text snippet is represented by a")
print("768-dimensional ClinicalBERT embedding.")