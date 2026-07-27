from src.data_processing import load_and_split_data


def test_load_and_split_data():
    X_train, X_test, y_train, y_test = load_and_split_data(test_size=0.2)

    # เช็กว่าขนาดข้อมูลตรงตามอัตราส่วน 80:20 หรือไม่ (Iris มี 150 แถว -> Test ต้องมี 30 แถว)
    assert len(X_test) == 30
    assert len(X_train) == 120
    assert len(X_train) == len(y_train)
