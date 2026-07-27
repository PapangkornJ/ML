from src.data_processing import load_and_split_data
from src.model import IrisModel


def main():
    print("🚀 Starting ML Pipeline...")

    # 1. Load Data
    X_train, X_test, y_train, y_test = load_and_split_data()
    print(f"Data Loaded: Train shape {X_train.shape}, Test shape {X_test.shape}")

    # 2. Train Model
    ml_model = IrisModel(n_estimators=50)
    ml_model.train(X_train, y_train)
    print("Model Training Complete!")

    # 3. Evaluate Model
    accuracy = ml_model.evaluate(X_test, y_test)
    print(f"🎯 Model Accuracy: {accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()
