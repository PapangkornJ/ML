from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pandas as pd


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
            raise ValueError("โมเดลยังไม่ได้ทำการเทรน! กรุณาเรียก method train() ก่อน")

        predictions = self.model.predict(X_test)
        return float(accuracy_score(y_test, predictions))
