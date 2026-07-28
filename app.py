from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.model import IrisModel
import os

app = FastAPI(
    title="Iris MLOps Model Serving API",
    description="API สำหรับทำนายสายพันธุ์ดอก Iris ด้วย Machine Learning Model",
    version="1.0.0",
)

# โหลดโมเดลตอนเริ่มต้นแอปพลิเคชัน
ml_model = IrisModel()
MODEL_PATH = "model.joblib"

if os.path.exists(MODEL_PATH):
    ml_model.load(MODEL_PATH)
else:
    print("⚠️ Warning: ไม่พบไฟล์โมเดล กรุณารัน train.py ก่อน")


# กำหนด Schema ของ Request Data ด้วย Pydantic (ดักจับประเภทข้อมูลผิดพลาด)
class IrisInput(BaseModel):
    sepal_length: float = Field(..., example=5.1, description="ความยาวกลีบเลี้ยง")
    sepal_width: float = Field(..., example=3.5, description="ความกว้างกลีบเลี้ยง")
    petal_length: float = Field(..., example=1.4, description="ความยาวกลีบดอก")
    petal_width: float = Field(..., example=0.2, description="ความกว้างกลีบดอก")


@app.get("/")
def read_root():
    return {"message": "Welcome to Iris Classification MLOps API"}


@app.get("/health")
def health_check():
    """Endpoint สำหรับเช็กสถานะการทำงานของระบบ (Health Check)"""
    return {"status": "healthy", "model_loaded": ml_model.is_trained}


@app.post("/predict")
def predict(data: IrisInput):
    """Endpoint สำหรับการทำนายผล"""
    if not ml_model.is_trained:
        raise HTTPException(status_code=500, detail="โมเดลยังไม่พร้อมใช้งาน")

    # จัดรูปข้อมูลให้ตรงกับที่โมเดลต้องการ (List 2 มิติ)
    features = [
        [data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]
    ]

    # ทำนายผล
    prediction = ml_model.predict(features)[0]

    # Map ตัวเลขกลับเป็นชื่อสายพันธุ์
    target_names = ["setosa", "versicolor", "virginica"]
    species = target_names[prediction]

    return {"prediction_class": int(prediction), "species": species}
