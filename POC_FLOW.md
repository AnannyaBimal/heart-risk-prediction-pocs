# POC Flow

1. Patient/EHR-style input
2. Data preprocessing
   - Parse blood pressure
   - Handle categorical variables through one-hot encoding
3. Feature engineering
   - Systolic BP
   - Diastolic BP
   - Pulse pressure
   - Exercise/sedentary ratio
   - Activity/sleep ratio
4. XGBoost prediction
5. SHAP explanation for the individual patient
6. RAG retrieval from local medical knowledge base
7. Optional LLM explanation grounded in retrieved evidence
8. Safety/validation message
9. Clinician-style dashboard

### MVP boundary

The POC is a technical demonstration. It is not a medical device, diagnostic system, treatment recommender, or validated recurrence predictor.
