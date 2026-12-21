
# Multi-Cancer Image Classification

An image-based machine learning project that classifies medical images into four cancer categories using traditional machine learning techniques.

## Supported Categories

- Brain Glioma
- Breast Malignant
- Lung Adenocarcinoma
- Oral Squamous Cell Carcinoma (Oral SCC)

## Dataset

- Total images: 2,704
- Training images: 1,892
- Validation images: 406
- Testing images: 406
- Image size: 128 × 128 pixels
- Image format: Grayscale

## Methodology

1. Load and organize the image dataset.
2. Convert images to grayscale and resize them to 128 × 128.
3. Extract Histogram of Oriented Gradients (HOG) features.
4. Apply StandardScaler to normalize the extracted features.
5. Train and compare three machine learning classifiers.
6. Evaluate the selected model on the test dataset.
7. Save the trained model and scaler for predictions.

## Models Compared

| Model | Validation Accuracy |
|---|---:|
| Passive Aggressive Classifier | 81.28% |
| Ridge Classifier | 71.67% |
| Nearest Centroid | 76.60% |

The Passive Aggressive Classifier was selected based on validation accuracy.

**Final test accuracy: 84.73%**

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Scikit-image
- Pillow
- Matplotlib
- Streamlit
- Joblib

## Project Structure

```text
multi-cancer-image-classification/
├── app.py
├── multi_cancer_classification.ipynb
├── README.md
├── requirements.txt
├── model_results.csv
├── .gitignore
├── passive_aggressive_model.pkl
└── hog_scaler.pkl
## Live Demo

Try the deployed application:

[Launch Multi-Cancer Image Classification](https://multi-cancer-image-classification-ftxn5paesxeagev5cacck2.streamlit.app/)
