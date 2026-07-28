from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pandas as pd
import joblib
from typing import List


class IrisModel:
    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state
        )
        self.is_trained = False

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """เทรนโมเดลด้วยข้อมูล Training Set"""
        self.model.fit(X_train, y_train)
        self.is_trained = True

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> float:
        """วัดผล accuracy ของโมเดล"""
        if not self.is_trained:
            raise ValueError("โมเดลยังไม่ได้ทำการเทรน!")
        predictions = self.model.predict(X_test)
        return float(accuracy_score(y_test, predictions))

    def predict(self, features: List[List[float]]) -> List[int]:
        """ทำนายผลจากฟีเจอร์ที่ส่งเข้ามา"""
        if not self.is_trained:
            raise ValueError("โมเดลยังไม่ได้ทำการเทรนหรือโหลด!")
        return self.model.predict(features).tolist()

    def save(self, filepath: str = "model.joblib") -> None:
        """บันทึกโมเดลลงไฟล์"""
        joblib.dump(self.model, filepath)
        print(f"บันทึกโมเดลไว้ที่ {filepath} สำเร็จ!")

    def load(self, filepath: str = "model.joblib") -> None:
        """โหลดโมเดลจากไฟล์"""
        self.model = joblib.load(filepath)
        self.is_trained = True
        print(f"โหลดโมเดลจาก {filepath} สำเร็จ!")
