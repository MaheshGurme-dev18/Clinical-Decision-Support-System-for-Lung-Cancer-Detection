# 🫁 Clinical Decision Support System for Lung Cancer Detection

## 📌 Project Overview

Early detection of lung cancer significantly increases the chances of successful treatment and improves patient survival. This project develops a **Machine Learning-based Clinical Decision Support System (CDSS)** that assists healthcare professionals in predicting the likelihood of lung cancer based on patient clinical and lifestyle information.

The system analyzes patient data, performs preprocessing and exploratory data analysis (EDA), trains multiple classification models, evaluates their performance, and predicts whether a patient is at risk of lung cancer.

> **Note:** This system is intended to assist clinicians and should not be used as a replacement for professional medical diagnosis.

---

# 🎯 Problem Statement

Develop a machine learning model capable of predicting lung cancer risk using patient-related features to support early diagnosis and clinical decision-making.

---

# 🏥 Clinical Objectives

- Support early detection of lung cancer
- Reduce diagnostic delays
- Assist healthcare professionals in decision-making
- Improve patient risk assessment
- Enable data-driven clinical recommendations

---

# 📊 Dataset

The dataset contains patient demographic, lifestyle, and medical information.

### Example Features

| Feature | Description |
|----------|-------------|
| Gender | Male/Female |
| Age | Patient Age |
| Smoking | Smoking history |
| Yellow Fingers | Smoking-related symptom |
| Anxiety | Anxiety level |
| Peer Pressure | Social influence |
| Chronic Disease | Existing chronic illness |
| Fatigue | Fatigue level |
| Allergy | Allergy history |
| Wheezing | Wheezing symptom |
| Alcohol Consumption | Alcohol usage |
| Coughing | Persistent cough |
| Shortness of Breath | Breathing difficulty |
| Swallowing Difficulty | Difficulty swallowing |
| Chest Pain | Chest pain symptom |
| Lung Cancer | Target Variable |

### Target Variable

| Value | Meaning |
|-------|----------|
| YES | Lung Cancer Detected |
| NO | No Lung Cancer |

---

# ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

---

# 📚 Libraries Used

```python
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

import joblib
```

---

# 📂 Project Structure

```
Clinical-Decision-Support-System-for-Lung-Cancer-Detection/
│
├── data/
│      └── lung_cancer.csv
│
├── notebooks/
│      └── Lung_Cancer_Detection.ipynb
│
├── models/
│      └── lung_cancer_model.pkl
│
├── src/
│      ├── preprocessing.py
│      ├── train.py
│      ├── predict.py
│
├── app.py
├── requirements.txt
├── README.md
└── assets/
```

---

# 🔍 Exploratory Data Analysis (EDA)

Performed analysis includes:

- Dataset Overview
- Missing Value Analysis
- Duplicate Detection
- Statistical Summary
- Target Class Distribution
- Age Distribution
- Gender Distribution
- Smoking Analysis
- Correlation Matrix
- Heatmap
- Box Plot
- Count Plot
- Pair Plot

---

# 🧹 Data Preprocessing

The following preprocessing steps were performed:

- Missing Value Handling
- Duplicate Removal
- Label Encoding
- Feature Scaling
- Train-Test Split
- Feature Selection

---

# 🤖 Machine Learning Models

The following models were trained and evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (Optional)
- Support Vector Machine (Optional)
- XGBoost (Optional)

The best-performing model was selected based on evaluation metrics.

---

# 📈 Model Evaluation

Classification metrics used:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

---

# 🔄 Project Workflow

```
Patient Dataset
        │
        ▼
Data Cleaning
        │
        ▼
EDA
        │
        ▼
Feature Engineering
        │
        ▼
Encoding
        │
        ▼
Feature Scaling
        │
        ▼
Train-Test Split
        │
        ▼
Model Training
        │
        ▼
Model Evaluation
        │
        ▼
Model Saving
        │
        ▼
Risk Prediction
```

---

# 💾 Model Saving

The trained model is saved using Joblib.

```python
joblib.dump(model, "lung_cancer_model.pkl")
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Clinical-Decision-Support-System-for-Lung-Cancer-Detection.git
```

Navigate to the project directory

```bash
cd Clinical-Decision-Support-System-for-Lung-Cancer-Detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

---

# 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
```

---

# 📸 Example Prediction

### Patient Information

```
Age: 62

Gender: Male

Smoking: Yes

Chronic Disease: Yes

Chest Pain: Yes

Shortness of Breath: Yes

Coughing: Yes
```

### Prediction

```
Prediction:

Lung Cancer Risk: YES

Confidence: 96%
```

---

# 📊 Skills Demonstrated

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Label Encoding
- Feature Scaling
- Machine Learning Classification
- Pipeline Development
- Model Evaluation
- Clinical Data Analysis
- Python Programming
- Data Visualization
- Model Serialization

---

# 💼 Potential Applications

- Hospitals
- Diagnostic Centers
- Healthcare Analytics
- Clinical Decision Support Systems
- Medical Research
- Preventive Healthcare

---

# 🔮 Future Improvements

- Hyperparameter Tuning
- Explainable AI (SHAP/LIME)
- Deep Learning Models
- Real-Time Patient Risk Prediction
- Streamlit Dashboard
- Flask/FastAPI Deployment
- Docker Containerization
- Cloud Deployment (AWS, Azure, GCP)
- CI/CD Pipeline
- MLOps Integration

---

# ⚠️ Disclaimer

This project is developed **for educational and research purposes only**. It is **not intended to diagnose, treat, or replace professional medical advice**. Predictions generated by the model should always be reviewed and validated by qualified healthcare professionals.

---

# 📖 Learning Outcomes

Through this project, I learned:

- Working with healthcare datasets.
- Building end-to-end classification models.
- Performing exploratory data analysis on clinical data.
- Evaluating classification models using healthcare-relevant metrics.
- Creating a reproducible machine learning pipeline.
- Saving and deploying trained models.

---

# 👨‍💻 Author

**Mahesh Gurme**

### Skills

- Data Science
- Machine Learning
- Deep Learning
- Healthcare Analytics
- Python
- SQL
- Power BI
- Artificial Intelligence

---

# ⭐ If you found this project useful, consider giving it a star on GitHub!
