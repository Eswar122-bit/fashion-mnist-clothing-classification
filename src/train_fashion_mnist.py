import argparse
import joblib
from sklearn.neighbors import KNeighborsClassifier

from .config import MODEL_DIR, MODEL_PATH, N_NEIGHBORS, TRAIN_CSV
from .data_utils import load_fashion_csv
from .preprocessing import preprocess_images

CLASS_NAMES = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot",
}

def main():
    parser = argparse.ArgumentParser(
        description="Train KNN using the Kaggle Fashion-MNIST training CSV."
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Optional number of training rows for a quicker trial; 0 uses all 60,000."
    )
    args = parser.parse_args()

    print("Loading Fashion-MNIST training CSV...")
    X_raw, y_train = load_fashion_csv(TRAIN_CSV)

    if args.limit > 0:
        X_raw = X_raw[:args.limit]
        y_train = y_train[:args.limit]

    print(f"Training rows: {len(X_raw):,}")
    print("Preprocessing images...")
    X_train = preprocess_images(X_raw)
    print(f"Processed feature shape: {X_train.shape}")

    print("Fitting KNN model...")
    model = KNeighborsClassifier(
        n_neighbors=N_NEIGHBORS,
        weights="distance",
        metric="euclidean",
        algorithm="brute",
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "class_names": CLASS_NAMES,
            "image_size": 14,
            "training_rows": len(X_train),
        },
        MODEL_PATH
    )
    print(f"Model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
