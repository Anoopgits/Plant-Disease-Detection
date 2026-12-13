# Plant Disease Detection

Plant leaf disease classification using the existing VGG16 model, with a Streamlit frontend, FastAPI backend, and MySQL prediction history.

## Architecture
- **Streamlit** (`frontend/app.py`): image upload, prediction display, recent history.
- **FastAPI** (`backend/main.py`): validates images, preprocesses them, loads the trained Keras model, and exposes prediction/history endpoints.
- **MySQL**: stores image filename, predicted class, confidence, and timestamp.

## Project structure
```text
Plant-Disease-Detection/
├── backend/main.py
├── frontend/app.py
├── database/create_database.sql
├── .env.example
├── plant_disease_model.h5  # place your trained model here; do not commit if large
└── requirements.txt
```

## Setup (Windows PowerShell)

1. Create a virtual environment and install dependencies:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Start MySQL and create the database:
```sql
CREATE DATABASE plant_disease_db;
```
You can also run the SQL in `database/create_database.sql`.

3. Copy `.env.example` to `.env` and edit your MySQL credentials. Ensure the trained `plant_disease_model.h5` is in the repository root, or set `MODEL_PATH`. The model file is not included automatically.

4. Start FastAPI from the repository root:
```powershell
uvicorn backend.main:app --reload
```
API docs: http://127.0.0.1:8000/docs

5. In a second terminal, start Streamlit:
```powershell
streamlit run frontend/app.py
```
Open the local URL shown by Streamlit (normally http://localhost:8501).

## API endpoints
- `GET /` — API welcome response.
- `GET /health` — model and database status.
- `POST /predict` — JPG/PNG upload; predicts and writes a row to MySQL.
- `GET /predictions?limit=10` — recent prediction history.

The inference preprocessing resizes to 224x224 RGB and divides pixel values by 255, matching the training generator's rescaling. The model already has a softmax output, so the API does not apply a second softmax.

## Important validation
Confirm that the 38 class labels in `backend/main.py` match the exact order of `train_generator.class_indices` from your training run. Export the class mapping from training if possible; alphabetical/manual class ordering can silently produce incorrect labels. Run a real local prediction and verify the saved MySQL row before claiming the integration is deployed.
