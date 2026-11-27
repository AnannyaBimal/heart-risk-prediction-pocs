import pandas as pd
from pathlib import Path


# ------------------------------------------------------------
# Dataset path
# ------------------------------------------------------------

DATA_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "mimic_transcripts.csv"
)


# ------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------

df = pd.read_csv(
    DATA_PATH
)


# ------------------------------------------------------------
# Basic information
# ------------------------------------------------------------

print("\n==============================")
print("DATASET SHAPE")
print("==============================")

print(
    df.shape
)


print("\n==============================")
print("COLUMNS")
print("==============================")

for column in df.columns:

    print(
        column
    )


print("\n==============================")
print("FIRST 5 ROWS")
print("==============================")

print(
    df.head()
)


print("\n==============================")
print("MISSING VALUES")
print("==============================")

print(
    df.isnull().sum()
)


print("\n==============================")
print("DATA TYPES")
print("==============================")

print(
    df.dtypes
)

print("\n==============================")
print("SAMPLE COMMENTS")
print("==============================")

print(
    df["comments"]
    .dropna()
    .head(10)
    .to_string(index=False)
)