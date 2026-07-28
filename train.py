from src.data_processing import load_and_split_data
from src.model import IrisModel

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()
    ml_model = IrisModel()
    ml_model.train(X_train, y_train)

    # ประเมินผลและบันทึก
    acc = ml_model.evaluate(X_test, y_test)
    print(f"Accuracy: {acc * 100:.2f}%")
    ml_model.save("model.joblib")
