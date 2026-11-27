import torch
from transformers import AutoTokenizer, AutoModel


MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"


# ------------------------------------------------------------
# Load tokenizer
# ------------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# ------------------------------------------------------------
# Load pretrained clinical language model
# ------------------------------------------------------------

model = AutoModel.from_pretrained(
    MODEL_NAME
)


# ------------------------------------------------------------
# Example clinical note
# ------------------------------------------------------------

clinical_note = """
Patient is a 61-year-old male with a previous history
of myocardial infarction. The patient reports intermittent
chest discomfort and reduced exercise tolerance.
Medication adherence has been inconsistent.
"""


# ------------------------------------------------------------
# Convert text into tokens
# ------------------------------------------------------------

inputs = tokenizer(
    clinical_note,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=512
)


# ------------------------------------------------------------
# Generate contextual representation
# ------------------------------------------------------------

with torch.no_grad():

    outputs = model(
        **inputs
    )


# ------------------------------------------------------------
# Extract CLS representation
# ------------------------------------------------------------

clinical_embedding = (
    outputs.last_hidden_state[:, 0, :]
)


# ------------------------------------------------------------
# Display results
# ------------------------------------------------------------

print("\nClinical note processed successfully.")

print(
    "Embedding shape:",
    clinical_embedding.shape
)

print(
    "\nFirst 10 embedding values:"
)

print(
    clinical_embedding[0][:10]
)