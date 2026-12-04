# Hospital Readmission Prediction System

A Machine Learning-based web application that predicts the likelihood of hospital readmission for diabetic patients using historical hospital records.

## Project Overview

Hospital readmission is an important challenge in healthcare. Identifying patients who may need additional care can help healthcare providers plan follow-up support.

This project uses machine learning algorithms to classify diabetic patient readmission into three categories:

- **NO:** No readmission
- **>30:** Readmitted after 30 days
- **<30:** Readmitted within 30 days

The system provides a Flask-based web interface for individual predictions, batch predictions, and analytical reports.

## Objectives

- Analyze historical diabetic patient data.
- Perform data preprocessing and feature engineering.
- Train and evaluate machine learning models.
- Predict hospital readmission categories.
- Provide an interactive web application for predictions and reporting.

## Dataset

**Dataset:** Diabetes 130-US Hospitals for Years 1999–2008

**Source:** UCI Machine Learning Repository

The dataset contains 101,766 patient encounters and 50 original attributes.

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- HTML
- CSS
- Jupyter Notebook
- ReportLab

## Machine Learning Models

The project evaluates two machine learning algorithms:

1. Random Forest Classifier
2. XGBoost Classifier

### Model Performance

| Evaluation Metric | Random Forest | XGBoost |
|---|---:|---:|
| Accuracy | 49.87% | 52.64% |
| Precision (Weighted) | 53.05% | 56.78% |
| Recall (Weighted) | 49.87% | 52.64% |
| F1-Score (Weighted) | 50.07% | 54.21% |
| ROC-AUC | 65.86% | 68.73% |

XGBoost achieved better overall performance than Random Forest on the held-out test set.

## Application Features

- Individual patient readmission prediction
- Batch prediction using CSV uploads
- Prediction probabilities for all three classes
- Reports dashboard with visualizations
- Downloadable batch prediction results
- PDF report generation

## Project Structure

```text
Hospital_Readmission_Prediction/
│
├── app.py
├── requirements.txt
├── all_packages.txt
│
├── data/
├── models/
├── notebooks/
├── outputs/
├── screenshots/
├── templates/
└── visualizations/
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/1p2a3r4a/Hospital-Readmission-Prediction.git
```

### 2. Navigate to the project folder

```bash
cd Hospital-Readmission-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

Open the local URL displayed in the terminal in your web browser.

## Screenshots

Application screenshots are available in the [`screenshots`](screenshots/) folder.

## Future Enhancements

- Improve model performance and generalization.
- Explore additional machine learning algorithms.
- Enhance the user interface and dashboard.
- Add further model evaluation and interpretability features.

## Disclaimer

This project is developed for academic and educational purposes only. Predictions are experimental and must not be used for actual clinical decisions, diagnosis, or treatment.

## Author

**Parameshwari Veeramuthu**

BCA – Data Science  
Vels Institute of Science, Technology & Advanced Studies

---

**If you find this project useful, feel free to explore the repository!**
