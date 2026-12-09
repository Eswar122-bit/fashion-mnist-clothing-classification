import pandas as pd
from .config import TRAIN_CSV, TEST_CSV

def load_fashion_csv(csv_path):
    """Return pixel values (X) and clothing labels (y) from a Kaggle CSV."""
    df = pd.read_csv(csv_path)

    if "label" not in df.columns:
        raise ValueError(f"'label' column not found in {csv_path}")

    pixel_columns = [column for column in df.columns if column != "label"]
    if len(pixel_columns) != 784:
        raise ValueError(
            f"Expected 784 pixel columns in {csv_path}, found {len(pixel_columns)}"
        )

    X = df[pixel_columns].to_numpy(dtype="uint8")
    y = df["label"].to_numpy(dtype="int64")
    return X, y

def load_train_test():
    X_train, y_train = load_fashion_csv(TRAIN_CSV)
    X_test, y_test = load_fashion_csv(TEST_CSV)
    return X_train, y_train, X_test, y_test
