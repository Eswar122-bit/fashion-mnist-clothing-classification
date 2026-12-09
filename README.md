# 👕 Wardrobe Lab – Fashion MNIST Clothing Classification

A Machine Learning project that classifies clothing images into 10 different categories using the **K-Nearest Neighbors (KNN)** algorithm.

The project uses the Fashion MNIST dataset, OpenCV for image preprocessing, Scikit-learn for model training, and Streamlit for the interactive prediction interface.

## 📌 Project Overview

Fashion image classification is a computer vision task where a machine learning model learns to recognize different types of clothing from images.

In this project, I developed a KNN-based classification system that identifies clothing categories based on pixel-level image features.

The trained model achieved **85.72% accuracy** on the complete Fashion MNIST test dataset containing 10,000 images.

## 🎯 Project Objectives

- Understand image classification using traditional machine learning.
- Perform image preprocessing using OpenCV.
- Implement the K-Nearest Neighbors algorithm.
- Train and evaluate a machine learning model.
- Build an interactive prediction application using Streamlit.

## 📊 Dataset

**Dataset:** Fashion MNIST

**Source:** [Kaggle – Fashion MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist)

The dataset contains 70,000 grayscale images divided into:

| Dataset | Number of Images |
|---|---:|
| Training | 60,000 |
| Testing | 10,000 |
| Total | 70,000 |

Each image is originally 28 × 28 pixels and belongs to one of 10 clothing categories.

### Clothing Categories

| Label | Category |
|---|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Dataset loading and handling |
| NumPy | Numerical operations |
| OpenCV | Image preprocessing |
| Scikit-learn | KNN model training and evaluation |
| Matplotlib | Data visualization |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive web application |

## 🔄 Project Workflow

1. Load the Fashion MNIST training and testing CSV files.
2. Separate image pixel values and labels.
3. Reshape the 784 pixel values into 28 × 28 images.
4. Resize images to 14 × 14 using OpenCV.
5. Normalize pixel values between 0 and 1.
6. Flatten the processed images into 196 numerical features.
7. Train the KNN classifier using the training dataset.
8. Evaluate the trained model using the official test dataset.
9. Save the trained model using Joblib.
10. Use Streamlit to provide an interactive prediction interface.

## 🤖 Machine Learning Model

This project uses the **K-Nearest Neighbors (KNN)** classification algorithm.

### Model Configuration

- Algorithm: Brute Force
- Number of neighbors (K): 3
- Distance metric: Euclidean
- Weighting: Distance-based
- Parallel processing: Enabled using all available CPU cores

The model compares a new image with training examples and predicts its category based on its nearest neighbors.

## 📈 Model Evaluation

The model was trained using all 60,000 training images and evaluated using all 10,000 official test images.

### Final Result

| Metric | Result |
|---|---:|
| Training Images | 60,000 |
| Testing Images | 10,000 |
| Test Accuracy | **85.72%** |
| Number of Classes | 10 |

### Class-wise F1 Scores

| Category | F1-score |
|---|---:|
| T-shirt/top | 0.80 |
| Trouser | 0.97 |
| Pullover | 0.76 |
| Dress | 0.89 |
| Coat | 0.78 |
| Sandal | 0.92 |
| Shirt | 0.64 |
| Sneaker | 0.92 |
| Bag | 0.97 |
| Ankle boot | 0.93 |

The model performs particularly well on trousers, bags, sneakers, and ankle boots.

Shirts, pullovers, coats, and T-shirts are more challenging because their visual features can be similar.

## 🖥️ Streamlit Application

The project includes an interactive Streamlit application called **Wardrobe Lab**.

### Features

- Upload clothing images.
- Preview uploaded images.
- Predict clothing categories using the trained KNN model.
- Display the predicted category.
- Show the top three KNN vote shares.
- Display model information and evaluation accuracy.

**Note:** The model was trained on centered, grayscale Fashion MNIST images. Predictions on ordinary real-world clothing photographs may be less reliable because those photographs have a different image distribution.

## 📁 Project Structure

```text
fashion_knn_complete/
│
├── data/
│   ├── fashion-mnist_train.csv
│   └── fashion-mnist_test.csv
│
├── models/
│   └── fashion_knn.joblib
│
├── outputs/
│   └── evaluation_summary.txt
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_utils.py
│   ├── preprocessing.py
│   ├── train_fashion_mnist.py
│   └── evaluate.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd fashion_knn_complete
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows:

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the dataset

Download the Fashion MNIST CSV dataset from Kaggle:

https://www.kaggle.com/datasets/zalando-research/fashionmnist

Place the two CSV files inside the `data/` directory:

```text
data/
├── fashion-mnist_train.csv
└── fashion-mnist_test.csv
```

### 7. Train the model

```bash
python -m src.train_fashion_mnist
```

### 8. Evaluate the model

```bash
python -m src.evaluate --limit 0
```

### 9. Launch the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📚 Key Learnings

Through this project, I gained practical experience in:

- Understanding image classification problems.
- Working with the Fashion MNIST dataset.
- Image resizing, normalization, and reshaping.
- Implementing KNN using Scikit-learn.
- Evaluating classification models using accuracy, precision, recall, and F1-score.
- Understanding classification errors through a confusion matrix.
- Saving and loading trained machine learning models.
- Deploying a machine learning application using Streamlit.

## 🔮 Future Improvements

- Experiment with different K values and distance metrics.
- Compare KNN with other traditional machine learning algorithms.
- Improve classification of visually similar clothing categories.
- Develop a dedicated dataset of real-world clothing photographs.
- Improve preprocessing for real-world image prediction.

## 👨‍💻 Author

**Eswar Sai**

Computer Science Engineering | Machine Learning | Python | Data Science

---

⭐ If you find this project useful, consider giving the repository a star.

**Disclaimer:** The reported 85.72% accuracy is measured on the Fashion MNIST test dataset. It does not represent measured accuracy on real-world clothing photographs.
