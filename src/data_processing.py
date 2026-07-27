import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple


def load_and_split_data(
    test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:

    from sklearn.datasets import load_iris

    iris = load_iris(as_frame=True)
    x = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test
