from pathlib import Path
import wave

# --------------------------------------------------
# FIND DATASET FOLDER
# --------------------------------------------------

DATA_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "heart_sounds"
)

print("=" * 50)
print("HEART SOUND DATASET INSPECTION")
print("=" * 50)

# --------------------------------------------------
# FIND ALL WAV AND HEA FILES
# --------------------------------------------------

wav_files = list(DATA_DIR.rglob("*.wav"))
hea_files = list(DATA_DIR.rglob("*.hea"))

print("\n==============================")
print("FILE COUNTS")
print("==============================")

print("WAV files:", len(wav_files))
print("HEA files:", len(hea_files))

# --------------------------------------------------
# SHOW FOLDERS
# --------------------------------------------------

print("\n==============================")
print("DATASET FOLDERS")
print("==============================")

folders = sorted(
    {
        file.parent.name
        for file in wav_files
    }
)

for folder in folders:
    print(folder)

# --------------------------------------------------
# CHECK WAV FILES
# --------------------------------------------------

print("\n==============================")
print("SAMPLE WAV FILES")
print("==============================")

for file in wav_files[:10]:
    print(file)

# --------------------------------------------------
# READ AUDIO INFORMATION
# --------------------------------------------------

print("\n==============================")
print("AUDIO INFORMATION")
print("==============================")

for file in wav_files[:5]:

    try:
        with wave.open(str(file), "rb") as audio:

            channels = audio.getnchannels()
            sample_width = audio.getsampwidth()
            sample_rate = audio.getframerate()
            frames = audio.getnframes()

            duration = frames / sample_rate

            print("\nFile:", file.name)
            print("Channels:", channels)
            print("Sample width:", sample_width, "bytes")
            print("Sample rate:", sample_rate, "Hz")
            print("Frames:", frames)
            print("Duration:", round(duration, 2), "seconds")

    except Exception as e:

        print("\nCould not read:", file.name)
        print("Error:", e)

# --------------------------------------------------
# READ HEADER FILE
# --------------------------------------------------

print("\n==============================")
print("SAMPLE HEADER")
print("==============================")

if hea_files:

    sample_header = hea_files[0]

    print("\nFile:", sample_header)

    with open(sample_header, "r") as file:
        print(file.read())

# --------------------------------------------------
# CHECK LABEL FILES
# --------------------------------------------------

print("\n==============================")
print("LABEL / METADATA FILES")
print("==============================")

metadata_names = {
    "RECORDS",
    "RECORDS-normal",
    "RECORDS-abnormal",
    "REFERENCE.csv",
    "REFERENCE-SQI.csv"
}

metadata_files = []

for file in DATA_DIR.rglob("*"):

    if file.is_file() and file.name in metadata_names:
        metadata_files.append(file)

for file in sorted(metadata_files):
    print(file)

# --------------------------------------------------
# FINISHED
# --------------------------------------------------

print("\n==============================")
print("INSPECTION COMPLETE")
print("==============================")