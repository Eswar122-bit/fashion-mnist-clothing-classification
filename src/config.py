from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TRAIN_CSV = DATA_DIR / "fashion-mnist_train.csv"
TEST_CSV = DATA_DIR / "fashion-mnist_test.csv"
MODEL_PATH = MODEL_DIR / "fashion_knn.joblib"

IMAGE_SIZE = 14
N_NEIGHBORS = 3
