# Heart Risk Hybrid AI POC

## What this POC demonstrates

Patient simulator -> preprocessing -> feature engineering -> XGBoost -> risk score -> SHAP explanation -> RAG retrieval -> optional LLM explanation -> safety note.

## Dataset

Supplied file: `heart_attack_prediction_dataset.csv`

Rows: 8763
Columns: 31

Target: `Heart Attack Risk`

Important limitation: the dataset has `Previous Heart Problems`, but it does not contain an event date/time-to-recurrence field. Therefore this MVP demonstrates **heart-attack-risk prediction**, not a validated recurrence model.

## Model

XGBoost binary classifier. `Patient ID` is excluded. `Blood Pressure` is split into systolic/diastolic pressure and additional derived features are created.

The supplied dataset produced these hold-out metrics with the included seed/settings:

- Accuracy: 0.633
- ROC-AUC: 0.530
- Precision: 0.368
- Recall: 0.033
- F1: 0.061

These results are **not clinically validated** and indicate that this dataset is weak for reliable prediction. Do not present the POC as a clinically accurate system.

## RAG

For the MVP, the knowledge base contains short demo/paraphrased evidence snippets. TF-IDF vectors + cosine similarity act as a lightweight local retrieval store. This is intentionally simpler than a production embedding/vector database.

For the final project, replace these demo snippets with approved, cited medical sources and use a proper embedding model/vector database.

## LLM

If `GEMINI_API_KEY` is set, the app attempts to use Gemini to turn the risk score + SHAP factors + retrieved evidence into a clinician-friendly explanation. Without a key, it uses a deterministic template so the POC still runs.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional:
```bash
python run_demo.py
```

## Suggested presentation flow

1. Enter/simulate patient values.
2. Click **Run Patient Simulation**.
3. Show the XGBoost probability/risk score.
4. Show top SHAP factors.
5. Show the RAG evidence retrieved for those factors.
6. Show the LLM/template explanation.
7. Explain the orchestrated workflow: **XGBoost predicts, SHAP explains, RAG grounds, LLM communicates.**
