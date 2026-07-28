import mlflow
import mlflow.sklearn
from src.data_processing import load_and_split_data
from src.model import IrisModel

if __name__ == "__main__":
    # 1. ตั้งชื่อ Experiment ใน MLflow
    mlflow.set_experiment("iris_classification_experiment")

    # 2. กำหนด Hyperparameters ที่ต้องการทดลอง
    n_estimators = 100
    random_state = 42

    # 3. เริ่มบันทึก Session การทดลอง (MLflow Run)
    with mlflow.start_run():
        # โหลดและแบ่งข้อมูล
        X_train, X_test, y_train, y_test = load_and_split_data(
            random_state=random_state
        )

        # สร้างและเทรนโมเดล
        ml_model = IrisModel(n_estimators=n_estimators, random_state=random_state)
        ml_model.train(X_train, y_train)

        # วัดผลการทำงาน
        accuracy = ml_model.evaluate(X_test, y_test)

        # --- MLflow Logging Zone ---
        # บันทึก Parameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("model_type", "RandomForest")

        # บันทึก Metrics (ค่าที่ใช้วัดผล)
        mlflow.log_metric("accuracy", accuracy)

        # บันทึกตัวโมเดลเก็บเข้า MLflow Registry
        mlflow.sklearn.log_model(ml_model.model, "model")

        # บันทึกเป็นไฟล์ local สำหรับให้ FastAPI ดึงไปใช้ด้วย
        ml_model.save("model.joblib")

        print(f"Training completed! Accuracy: {accuracy * 100:.2f}%")
        print("MLflow run logged successfully.")
