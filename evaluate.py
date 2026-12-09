import argparse
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .config import MODEL_PATH, TEST_CSV, OUTPUT_DIR
from .data_utils import load_fashion_csv
from .preprocessing import preprocess_images

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the saved KNN model using the Kaggle test CSV."
    )
    parser.add_argument(
        "--limit", type=int, default=2000,
        help="Number of test rows to evaluate; use 0 for all 10,000."
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run: python -m src.train_fashion_mnist"
        )

    print("Loading saved model...")
    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    class_names = saved["class_names"]

    print("Loading Kaggle test CSV...")
    X_raw, y_test = load_fashion_csv(TEST_CSV)
    if args.limit > 0:
        X_raw = X_raw[:args.limit]
        y_test = y_test[:args.limit]

    print(f"Test rows: {len(X_raw):,}")
    print("Preprocessing test images...")
    X_test = preprocess_images(X_raw)

    print("Predicting...")
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nClassification report:")
    labels = list(range(10))
    target_names = [class_names[i] for i in labels]
    print(classification_report(
        y_test, predictions, labels=labels, target_names=target_names,
        zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=labels))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "evaluation_summary.txt"
    report_path.write_text(
        f"Test rows: {len(y_test)}\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n\n"
        + classification_report(
            y_test, predictions, labels=labels,
            target_names=target_names, zero_division=0
        ),
        encoding="utf-8"
    )
    print(f"\nSummary saved to: {report_path}")

if __name__ == "__main__":
    main()
