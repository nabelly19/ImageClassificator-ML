# 📚 Project: Image Classification Using *Deep Features* + Machine Learning

This project implements a complete pipeline for **image classification** using:

- Extraction of *Deep Features* via **InceptionV3** (pre-trained on ImageNet)  
- Training of multiple traditional machine learning classifiers  
- Automatic selection of the best-performing model  
- Practical inference workflow for new images  
- Dataset organized by folders (one folder = one class)

This flow combines the power of deep representations with the simplicity, speed, and interpretability of classical machine learning models.

---

## 1. Dataset Structure

The dataset must follow the structure:

```
dataset/
class_1/
img1.jpg
img2.png
...
class_2/
img1.jpg
img2.png
...
...
```

You may also provide the dataset (following the structure above) as a `.zip` file; the notebook includes automatic extraction support.

---

## 2. *Deep Features* Extraction

The images are:

1. Resized to **224 × 224**  
2. Pre-processed according to the InceptionV3 standard  
3. Passed through the pre-trained model (with the final classification layer removed)  
4. Converted into **2048-dimensional deep feature vectors**

These vectors are saved as:

- `X_im.csv` — feature matrix  
- `y_im.csv` — numerical labels  
- `class_names.json` — number → class mapping  

---

## 3. Evaluated Classifiers

The pipeline automatically evaluates:

- **SVM (RBF)**
- **Random Forest**
- **Logistic Regression**
- **KNN**
- **XGBoost** *(if available)*

Each model is validated using **train/test split**, and the best classifier is selected based on accuracy.

---

## 4. Metrics and Results

The notebook automatically generates:

- Precision, recall, and F1-score reports  
- Confusion matrix  
- Classifier comparison  
- Saving of the best model to disk  

---

## 5. How to Test With a New Image

A dedicated function performs:

1. Pre-processing  
2. Deep feature extraction  
3. Prediction using the best model  

Example:

```python
classe = classificar_imagem(
    "/content/elefante_teste.jpg",
    model_cnn=model,
    classificador=best_model,
    class_names=class_names
)
print("Predicted class:", classe)


