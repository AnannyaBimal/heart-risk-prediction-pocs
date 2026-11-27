import streamlit as st
import torch
import numpy as np
import pandas as pd
import soundfile as sf

from pathlib import Path
from transformers import AutoTokenizer, AutoModel

from audio_model import HeartSoundCNN
from fusion_model import MultimodalFusionModel


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Multimodal Heart Risk AI",
    page_icon="❤️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

AUDIO_MODEL_PATH = (
    BASE_DIR / "models" / "heart_sound_cnn.pt"
)

FUSION_MODEL_PATH = (
    BASE_DIR / "models" / "multimodal_fusion.pt"
)

NORM_PATH = (
    BASE_DIR / "models" / "fusion_normalization.npz"
)

CLINICAL_BERT = "emilyalsentzer/Bio_ClinicalBERT"


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource
def load_audio_model():

    model = HeartSoundCNN()

    model.load_state_dict(
        torch.load(
            AUDIO_MODEL_PATH,
            map_location="cpu"
        )
    )

    model.eval()

    return model


@st.cache_resource
def load_text_model():

    tokenizer = AutoTokenizer.from_pretrained(
        CLINICAL_BERT
    )

    model = AutoModel.from_pretrained(
        CLINICAL_BERT
    )

    model.eval()

    return tokenizer, model


@st.cache_resource
def load_fusion_model():

    model = MultimodalFusionModel(
        structured_dim=5,
        audio_dim=64,
        text_dim=768
    )

    model.load_state_dict(
        torch.load(
            FUSION_MODEL_PATH,
            map_location="cpu"
        )
    )

    model.eval()

    return model


@st.cache_resource
def load_normalization():

    return np.load(NORM_PATH)


audio_model = load_audio_model()

tokenizer, text_model = load_text_model()

fusion_model = load_fusion_model()

normalization = load_normalization()


# ============================================================
# AUDIO EMBEDDING
# ============================================================

def extract_audio_embedding(uploaded_file):

    audio, sample_rate = sf.read(
        uploaded_file
    )

    # Convert stereo → mono
    if len(audio.shape) > 1:

        audio = np.mean(
            audio,
            axis=1
        )

    audio = audio.astype(
        np.float32
    )

    # Normalize amplitude
    max_value = np.max(
        np.abs(audio)
    )

    if max_value > 0:

        audio = audio / max_value

    # --------------------------------------------------------
    # Resample to 2000 Hz
    # --------------------------------------------------------

    if sample_rate != 2000:

        duration = len(audio) / sample_rate

        new_length = int(
            duration * 2000
        )

        old_indices = np.linspace(
            0,
            1,
            len(audio)
        )

        new_indices = np.linspace(
            0,
            1,
            new_length
        )

        audio = np.interp(
            new_indices,
            old_indices,
            audio
        )

    # --------------------------------------------------------
    # Use first 5 seconds
    # --------------------------------------------------------

    chunk_size = 10000

    if len(audio) < chunk_size:

        audio = np.pad(
            audio,
            (0, chunk_size - len(audio))
        )

    else:

        audio = audio[:chunk_size]

    # --------------------------------------------------------
    # Convert to tensor
    # --------------------------------------------------------

    tensor = torch.tensor(
        audio,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    # --------------------------------------------------------
    # CNN embedding
    # --------------------------------------------------------

    with torch.no_grad():

        embedding = audio_model.extract_embedding(
            tensor
        )

    return embedding.squeeze().numpy()


# ============================================================
# TEXT EMBEDDING
# ============================================================

def extract_text_embedding(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = text_model(
            **inputs
        )

    # CLS token embedding
    embedding = outputs.last_hidden_state[
        :, 0, :
    ]

    return embedding.squeeze().numpy()


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_features(
    x,
    mean,
    std
):

    return (
        x - mean
    ) / (
        std + 1e-8
    )


# ============================================================
# MODALITY ABLATION
# ============================================================

def get_modality_contributions(
    structured_tensor,
    audio_tensor,
    text_tensor
):

    """
    Estimate modality-level contribution using
    leave-one-modality-out ablation.

    Each modality is temporarily removed and
    the resulting change in model output is measured.
    """

    with torch.no_grad():

        # ----------------------------------------------------
        # Full prediction
        # ----------------------------------------------------

        full_logits = fusion_model(
            structured_tensor,
            audio_tensor,
            text_tensor
        )

        full_probability = torch.sigmoid(
            full_logits
        ).item()

        # ----------------------------------------------------
        # Remove structured data
        # ----------------------------------------------------

        no_structured = torch.zeros_like(
            structured_tensor
        )

        structured_logits = fusion_model(
            no_structured,
            audio_tensor,
            text_tensor
        )

        structured_probability = torch.sigmoid(
            structured_logits
        ).item()

        # ----------------------------------------------------
        # Remove audio
        # ----------------------------------------------------

        no_audio = torch.zeros_like(
            audio_tensor
        )

        audio_logits = fusion_model(
            structured_tensor,
            no_audio,
            text_tensor
        )

        audio_probability = torch.sigmoid(
            audio_logits
        ).item()

        # ----------------------------------------------------
        # Remove text
        # ----------------------------------------------------

        no_text = torch.zeros_like(
            text_tensor
        )

        text_logits = fusion_model(
            structured_tensor,
            audio_tensor,
            no_text
        )

        text_probability = torch.sigmoid(
            text_logits
        ).item()

    # --------------------------------------------------------
    # Calculate changes
    # --------------------------------------------------------

    structured_effect = abs(
        full_probability
        - structured_probability
    )

    audio_effect = abs(
        full_probability
        - audio_probability
    )

    text_effect = abs(
        full_probability
        - text_probability
    )

    total_effect = (
        structured_effect
        + audio_effect
        + text_effect
    )

    # --------------------------------------------------------
    # Convert to relative contribution
    # --------------------------------------------------------

    if total_effect == 0:

        structured_contribution = 0
        audio_contribution = 0
        text_contribution = 0

    else:

        structured_contribution = (
            structured_effect
            / total_effect
        )

        audio_contribution = (
            audio_effect
            / total_effect
        )

        text_contribution = (
            text_effect
            / total_effect
        )

    return {

        "full": full_probability,

        "structured_removed":
            structured_probability,

        "audio_removed":
            audio_probability,

        "text_removed":
            text_probability,

        "structured_effect":
            structured_effect,

        "audio_effect":
            audio_effect,

        "text_effect":
            text_effect,

        "structured_contribution":
            structured_contribution,

        "audio_contribution":
            audio_contribution,

        "text_contribution":
            text_contribution
    }


# ============================================================
# HEADER
# ============================================================

st.title(
    "❤️ Multimodal Heart Risk AI"
)

st.markdown(
    """
### Deep Learning Proof of Concept

This application demonstrates how **structured patient
information, heart-sound audio and clinical text** can be
converted into learned representations and combined through
a multimodal deep-learning fusion network.
"""
)

st.warning(
    "POC only — this system is not a medical diagnostic tool "
    "and the multimodal fusion model uses demonstration data."
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(
    "Patient Information"
)

age = st.sidebar.slider(
    "Age",
    18,
    100,
    50
)

cholesterol = st.sidebar.slider(
    "Cholesterol",
    100,
    400,
    200
)

heart_rate = st.sidebar.slider(
    "Heart Rate",
    40,
    180,
    75
)

bmi = st.sidebar.slider(
    "BMI",
    15.0,
    50.0,
    25.0
)

physical_activity = st.sidebar.slider(
    "Physical Activity",
    0.0,
    20.0,
    5.0
)


# ============================================================
# STRUCTURED DATA
# ============================================================

st.header(
    "1️⃣ Structured Patient Data"
)

structured = np.array(
    [
        age,
        cholesterol,
        heart_rate,
        bmi,
        physical_activity
    ],
    dtype=np.float32
)

st.dataframe(
    pd.DataFrame(
        {
            "Feature": [
                "Age",
                "Cholesterol",
                "Heart Rate",
                "BMI",
                "Physical Activity"
            ],
            "Value": structured
        }
    ),
    hide_index=True
)


# ============================================================
# CLINICAL TEXT
# ============================================================

st.header(
    "2️⃣ Clinical Text"
)

clinical_text = st.text_area(
    "Enter a clinical/EHR text snippet",
    value=(
        "Patient reports occasional chest discomfort "
        "during physical activity. History of hypertension "
        "and elevated cholesterol."
    ),
    height=150
)


# ============================================================
# AUDIO
# ============================================================

st.header(
    "3️⃣ Heart Sound"
)

audio_file = st.file_uploader(
    "Upload a heart-sound WAV file",
    type=["wav"]
)


# ============================================================
# PREDICTION
# ============================================================

st.header(
    "4️⃣ Multimodal Prediction"
)

if st.button(
    "🔍 Analyze Patient",
    type="primary"
):

    if audio_file is None:

        st.error(
            "Please upload a heart-sound WAV file."
        )

    elif not clinical_text.strip():

        st.error(
            "Please enter clinical text."
        )

    else:

        with st.spinner(
            "Running deep-learning pipeline..."
        ):

            # =================================================
            # AUDIO
            # =================================================

            audio_embedding = (
                extract_audio_embedding(
                    audio_file
                )
            )

            # =================================================
            # TEXT
            # =================================================

            text_embedding = (
                extract_text_embedding(
                    clinical_text
                )
            )

            # =================================================
            # NORMALIZATION
            # =================================================

            structured_norm = normalize_features(
                structured,
                normalization[
                    "structured_mean"
                ],
                normalization[
                    "structured_std"
                ]
            )

            audio_norm = normalize_features(
                audio_embedding,
                normalization[
                    "audio_mean"
                ],
                normalization[
                    "audio_std"
                ]
            )

            text_norm = normalize_features(
                text_embedding,
                normalization[
                    "text_mean"
                ],
                normalization[
                    "text_std"
                ]
            )

            # =================================================
            # TENSORS
            # =================================================

            structured_tensor = torch.tensor(
                structured_norm,
                dtype=torch.float32
            ).unsqueeze(0)

            audio_tensor = torch.tensor(
                audio_norm,
                dtype=torch.float32
            ).unsqueeze(0)

            text_tensor = torch.tensor(
                text_norm,
                dtype=torch.float32
            ).unsqueeze(0)

            # =================================================
            # FULL MULTIMODAL PREDICTION
            # =================================================

            with torch.no_grad():

                logits = fusion_model(
                    structured_tensor,
                    audio_tensor,
                    text_tensor
                )

                probability = torch.sigmoid(
                    logits
                ).item()

            # =================================================
            # MODALITY EXPLANATION
            # =================================================

            contributions = (
                get_modality_contributions(
                    structured_tensor,
                    audio_tensor,
                    text_tensor
                )
            )

        # =====================================================
        # RESULT
        # =====================================================

        st.success(
            "Multimodal analysis completed."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Audio Features",
                "64-D"
            )

        with col2:

            st.metric(
                "Clinical Text Features",
                "768-D"
            )

        with col3:

            st.metric(
                "Fusion Output",
                f"{probability:.2%}"
            )


        # =====================================================
        # SCORE
        # =====================================================

        st.subheader(
            "🧠 Deep Learning Fusion Result"
        )

        st.progress(
            min(
                probability,
                1.0
            )
        )

        if probability >= 0.5:

            st.warning(
                "Higher demonstration risk score"
            )

        else:

            st.info(
                "Lower demonstration risk score"
            )


        # =====================================================
        # WHY?
        # =====================================================

        st.subheader(
            "🔎 Why did the model produce this score?"
        )

        st.write(
            """
The model receives information from three different
modalities. To understand which modality influenced the
output most strongly, the POC temporarily removes one
modality at a time and measures how much the prediction
changes.
"""
        )


        # =====================================================
        # CONTRIBUTION VALUES
        # =====================================================

        structured_pct = (
            contributions[
                "structured_contribution"
            ] * 100
        )

        audio_pct = (
            contributions[
                "audio_contribution"
            ] * 100
        )

        text_pct = (
            contributions[
                "text_contribution"
            ] * 100
        )


        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "Structured Data",
                f"{structured_pct:.1f}%"
            )

            st.progress(
                min(
                    contributions[
                        "structured_contribution"
                    ],
                    1.0
                )
            )


        with col2:

            st.metric(
                "Heart Sound",
                f"{audio_pct:.1f}%"
            )

            st.progress(
                min(
                    contributions[
                        "audio_contribution"
                    ],
                    1.0
                )
            )


        with col3:

            st.metric(
                "Clinical Text",
                f"{text_pct:.1f}%"
            )

            st.progress(
                min(
                    contributions[
                        "text_contribution"
                    ],
                    1.0
                )
            )


        # =====================================================
        # ABLATION TABLE
        # =====================================================

        st.subheader(
            "🔬 Modality Ablation"
        )

        st.write(
            """
The table shows how the model output changes when each
modality is removed individually.
"""
        )

        ablation_df = pd.DataFrame(
            {
                "Input Configuration": [
                    "All modalities",
                    "Without structured data",
                    "Without heart sound",
                    "Without clinical text"
                ],

                "Model Score": [
                    contributions["full"],
                    contributions[
                        "structured_removed"
                    ],
                    contributions[
                        "audio_removed"
                    ],
                    contributions[
                        "text_removed"
                    ]
                ]
            }
        )

        ablation_df["Model Score"] = (
            ablation_df["Model Score"]
            .map(
                lambda x: f"{x:.2%}"
            )
        )

        st.dataframe(
            ablation_df,
            hide_index=True,
            use_container_width=True
        )


        # =====================================================
        # STRONGEST MODALITY
        # =====================================================

        effects = {

            "structured data":
                contributions[
                    "structured_effect"
                ],

            "heart-sound audio":
                contributions[
                    "audio_effect"
                ],

            "clinical text":
                contributions[
                    "text_effect"
                ]
        }

        strongest_modality = max(
            effects,
            key=effects.get
        )


        st.subheader(
            "📌 Interpretation"
        )

        st.markdown(
            f"""
For this particular input, the **{strongest_modality}**
representation produced the largest change in the model
output when it was removed.

This indicates that the neural network was more dependent
on that modality for this particular demonstration
prediction.

The final output is produced using all three modalities
together.
"""
        )


        # =====================================================
        # PIPELINE
        # =====================================================

        st.subheader(
            "🔗 Representation Pipeline"
        )

        st.code(
            """
Structured Data
      ↓
Structured Neural Network
      ↓
32 features
      │
      │
Heart Sound ──→ 1D CNN ──→ 32 features
      │
      │
Clinical Text ──→ ClinicalBERT ──→ 64 features
      │
      └──────────────┬──────────────┘
                     ↓
              Feature Fusion
                     ↓
             Deep Neural Network
                     ↓
                  Risk Score
                     │
                     ↓
              Modality Ablation
                     │
                     ↓
             Explanation Layer
            """,
            language="text"
        )


        # =====================================================
        # EXPLANATION DETAILS
        # =====================================================

        with st.expander(
            "ℹ️ How should this explanation be interpreted?"
        ):

            st.write(
                """
This explanation describes the behavior of the
proof-of-concept neural network.

It does NOT mean that a particular clinical factor
caused a patient's medical risk.

The current multimodal training demonstration uses
synthetic alignment/labels because the public audio,
text and structured datasets do not share patient-level
identifiers.

Therefore, the contribution values demonstrate the
model's fusion and explanation mechanism rather than
clinically validated risk factors.
"""
            )