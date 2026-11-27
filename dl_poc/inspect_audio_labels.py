from pathlib import Path
import pandas as pd

DATA_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "heart_sounds"
    / "training-f"
)

REFERENCE_FILE = DATA_DIR / "REFERENCE.csv"

print("=" * 60)
print("HEART SOUND LABEL INSPECTION")
print("=" * 60)

# Load labels
df = pd.read_csv(
    REFERENCE_FILE,
    header=None,
    names=["record", "label"]
)

print("\n==============================")
print("DATASET SHAPE")
print("==============================")
print(df.shape)

print("\n==============================")
print("FIRST 10 LABELS")
print("==============================")
print(df.head(10))

print("\n==============================")
print("LABEL COUNTS")
print("==============================")
print(df["label"].value_counts())

print("\n==============================")
print("LABEL VALUES")
print("==============================")
print(df["label"].unique())

# Check that corresponding WAV files exist
print("\n==============================")
print("WAV FILE CHECK")
print("==============================")

missing_files = []

for record in df["record"]:
    wav_path = DATA_DIR / f"{record}.wav"

    if not wav_path.exists():
        missing_files.append(wav_path.name)

print("Total records:", len(df))
print("Missing WAV files:", len(missing_files))

if missing_files:
    print("\nMissing files:")
    for file in missing_files[:20]:
        print(file)
else:
    print("All labelled WAV files found!")

print("\n==============================")
print("INSPECTION COMPLETE")
print("==============================")