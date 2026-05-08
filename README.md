# Let's Unmask

Production-grade forensic media analysis web app.

## Project Structure
- `backend/`: FastAPI application, tasks, and ML pipeline integration
- `frontend/`: React + Vite + Tailwind CSS frontend application

## How to Run

## Model Files

The trained model files are not included in this repository because of GitHub file size limits.

Download the models from Google Drive:

[Download Models](https://drive.google.com/drive/folders/1eXTFBPnN_avK2k-MqFxYjJBa-thK3s7t?usp=sharing)

After downloading, place the files inside:

```bash
backend/models/

### Terminal 1 - Backend
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### Terminal 2 - Frontend
```bash
cd frontend
npm install
npm run dev
```

### Access
Open your browser and navigate to `http://localhost:5173`
