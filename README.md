# Fashion Image Classification (KNN)

A traditional machine-learning project with **two separate KNN models**:

1. **Fashion MNIST baseline** — preserves the working pipeline: 28x28 grayscale images, resized to 14x14, normalized, flattened to 196 features, KNN (k=3, distance weighting, Euclidean distance).
2. **Real-world product-image model** — trained separately from a Fashion Product Images dataset. Uses grayscale HOG features and KNN. It is not mixed with Fashion MNIST because the two image domains differ substantially.

The Streamlit app lets you upload an image and select which trained model to use.

## Folder structure

```text
fashion_knn/
├── data/                         # Fashion MNIST CSV files
│   ├── fashion-mnist_train.csv
│   └── fashion-mnist_test.csv
├── datasets/
│   └── fashion_product_images/   # Extract downloaded product dataset here
│       ├── images/
│       └── styles.csv
├── models/                       # Trained .joblib files are saved here
├── outputs/                      # Evaluation reports and confusion matrices
├── test_images/                  # Your own images for manual testing
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_utils.py
│   ├── preprocessing.py
│   ├── train_fashion_mnist.py
│   ├── train_realworld.py
│   └── evaluate.py
├── app.py
└── requirements.txt
```

## 1. Set up on Windows PowerShell

Open the project root folder (`fashion_knn`) in VS Code terminal.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in that terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 2. Add Fashion MNIST CSV files

Put the two existing Kaggle CSVs in `data/` with these exact names:

- `fashion-mnist_train.csv`
- `fashion-mnist_test.csv`

Each CSV must have a `label` column and 784 pixel columns. Do not put the CSV files in `datasets/`.

## 3. Train the preserved Fashion MNIST baseline

From the project root:

```powershell
python -m src.train_fashion_mnist
```

The script trains on all 60,000 training rows and evaluates on the 10,000 test rows. It saves:

- `models/fashion_mnist_knn.joblib`
- `outputs/fashion_mnist_classification_report.txt`
- `outputs/fashion_mnist_confusion_matrix.png`

The previously observed 85.72% accuracy belongs to your earlier run. A rerun may differ slightly if the dataset or settings differ, but with the same data and settings it should be reproducible.

## 4. Add a real-world product image dataset

Download and extract **Fashion Product Images (Small)** from Kaggle:
https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small

Place the extracted contents so the paths are:

```text
datasets/fashion_product_images/styles.csv
datasets/fashion_product_images/images/
```

The `images` folder should contain product image files named using the numeric `id` in `styles.csv` (for example `12345.jpg`). Do not rename the original image files or the CSV columns.

This project maps selected `articleType` values into the ten Fashion MNIST-style classes. Some product categories do not map cleanly and are intentionally skipped. The mapping is in `src/config.py`; inspect and adjust it if your dataset uses different category spellings.

## 5. Train the separate real-world KNN model

Start with at most 500 images per class to keep training manageable:

```powershell
python -m src.train_realworld --max-per-class 500
```

The script:
- reads `styles.csv` and finds images by `id`;
- maps `articleType` to one of ten target classes;
- ignores unmapped categories and missing images;
- extracts HOG features from 64x64 grayscale images;
- creates a stratified train/test split;
- trains KNN and reports held-out test performance.

It saves:
- `models/realworld_knn.joblib`
- `outputs/realworld_classification_report.txt`
- `outputs/realworld_confusion_matrix.png`

If a class has too few examples, increase the dataset or lower the split/test requirements only after checking the class counts.

## 6. Launch the Streamlit image prediction app

```powershell
streamlit run app.py
```

Open the local URL Streamlit prints in the terminal. Upload a JPG, JPEG, PNG or WEBP image. Choose the model whose training domain matches the image:

- **Fashion MNIST baseline:** best suited to Fashion MNIST-like small grayscale images. It is not expected to work reliably on arbitrary phone photos.
- **Real-world product model:** use product/catalog-style clothing images similar to the dataset. It may still struggle with cluttered backgrounds, multiple objects, unusual viewpoints or clothing worn by a person.

The app displays the predicted class and, where available, KNN neighbor vote proportions. These proportions are not calibrated probabilities or guaranteed confidence scores.

## Important ML limitations

- Do not combine Fashion MNIST and product images into one training matrix without a deliberate domain adaptation/feature design. They have different visual distributions.
- A KNN classifier does not learn abstract visual concepts; it compares feature distances to stored training examples.
- HOG captures local edge/shape patterns. It is a reasonable traditional-ML feature, not a guarantee of robust object recognition.
- The model predicts one of the ten mapped classes. It cannot detect multiple garments or locate a garment in a full scene.
- For reliable phone-photo inference, collect and label real-world images resembling the photos users will upload, and evaluate on a separate held-out set from that same domain.

## Troubleshooting

**FileNotFoundError for Fashion MNIST CSV:** check exact spelling and that the files are under `data/`.

**Real-world trainer says no mapped images:** verify `styles.csv`, `images/`, and that image filenames match the `id` column. Inspect `articleType` values and update `ARTICLE_TYPE_TO_CLASS` in `src/config.py`.

**OpenCV cannot read an image:** confirm it is a supported image format and not corrupted.

**Streamlit says no model found:** train the model you want to use before launching the app.

**Slow KNN training or prediction:** lower `--max-per-class` (for example 200) or reduce the training sample. KNN stores the training data and compares each query against stored feature vectors.
