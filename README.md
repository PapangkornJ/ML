Iris End-to-End Pipeline

---
Architecture Overview!



โปรเจกต์นี้ประกอบด้วย 4 ส่วนหลัก:
1. **Software Engineering Core:** จัดโครงสร้างโค้ดแบบ Modular, ใช้ Type Hinting, OOP และเขียน Unit Test ด้วย `pytest`
2. **API Serving & Containerization:** พัฒนา REST API สำหรับการทำนายผลด้วย `FastAPI` และแพ็กเกจระบบลง `Docker Container`
3. **Experiment Tracking & Registry:** บันทึกประวัติ Hyperparameters, Metrics และ Artifacts ด้วย `MLflow`
4. **CI/CD Automation:** ตั้งระบบตรวจสอบคุณภาพโค้ดอัตโนมัติ (Automated Testing & Docker Build) บน `GitHub Actions`

---
Tech Stack & Tools!


Language: Python 3.11
Machine Learning: Scikit-Learn, Pandas, Joblib
API Framework: FastAPI, Uvicorn, Pydantic
Containerization: Docker
Experiment Tracking: MLflow
Testing: Pytest
CI/CD Pipeline: GitHub Actions
Version Control: Git & GitHub

---
How to Run Locally!


git clone https://github.com/PapangkornJ/ML.git
cd ML
# Create and Activate Virtual Environment
python -m venv venv
# On Mac/Linux:
source venv/bin/activate
# On Windows: 
.\venv\Scripts\Activate.ps1
# Install Dependencies
pip install -r requirements.txt

pytest
# Run training script
python train.py
# Launch MLflow UI Dashboard
mlflow ui
# Open browser at [http://127.0.0.1:5000](http://127.0.0.1:5000)
uvicorn app:app --reload
# Access Interactive API Docs at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
# Build Docker Image
docker build -t iris-mlops-api:v1 .
# Run Container on Port 8000
docker run -d -p 8000:8000 --name iris-api-container iris-mlops-api:v1