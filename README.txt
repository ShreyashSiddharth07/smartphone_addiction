Smartphone Addiction Predictor - Streamlit App

1. Extract this ZIP file.
2. Open Anaconda Prompt or terminal in the extracted folder.
3. (Recommended) Create and activate a clean environment:
   conda create -n phone-app python=3.11 -y
   conda activate phone-app
4. Install dependencies:
   python -m pip install -r requirements.txt
5. Start the app:
   python -m streamlit run app.py

The app loads xgb_model.json using XGBoost's native model loader. It no longer
uses pickle to deserialize the model. The model was exported and verified with
XGBoost 3.1.3, which is pinned in requirements.txt.
