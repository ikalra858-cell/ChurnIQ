
# ChurnIQ — Customer Churn Intelligence

**An interactive machine learning application for customer churn analysis, risk prediction, and data-driven business insights.**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75?logo=plotly)](https://plotly.com/)
[![Project Status](https://img.shields.io/badge/Status-Completed-success)]()

**[Live Demo](https://churniq-c2nufeyztgjcnbvrrcg5vu.streamlit.app/) | [GitHub Repository](https://github.com/ikalra858-cell/ChurnIQ)**

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [Dashboard Preview](#dashboard-preview)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Model Performance](#model-performance)
- [Installation and Setup](#installation-and-setup)
- [Usage](#usage)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Overview

ChurnIQ is an end-to-end customer churn prediction and analytics project built using Python and machine learning.

The application analyzes telecom customer data to identify churn patterns, explore customer segments, and predict the likelihood of individual customers discontinuing their services.

It combines an interactive business intelligence dashboard with a trained Gradient Boosting classification pipeline, allowing users to explore historical customer behavior and generate predictions using customer-specific information.

The project focuses on translating machine learning outputs into understandable business insights through interactive visualizations and predictive analysis.

## Problem Statement

Customer churn is a significant challenge for subscription-based businesses, particularly in the telecommunications industry.

Losing customers affects recurring revenue and increases the cost of acquiring replacements. Understanding which customers are more likely to leave can help businesses investigate potential retention opportunities.

ChurnIQ addresses this problem by:

- Analyzing historical customer churn patterns.
- Identifying customer segments with higher churn rates.
- Understanding relationships between customer attributes and churn.
- Predicting individual customer churn probability.
- Presenting model performance through meaningful evaluation metrics.

## Key Features

### 1. Business Overview

- Overall customer base analysis.
- Retained and churned customer distribution.
- Key business performance indicators.
- Churn analysis across contract types, tenure groups, and internet services.

### 2. Churn Analysis

- Interactive filtering by contract type and customer tenure.
- Dynamic churn-rate and customer-count comparisons.
- Customer segment analysis.
- Automated insights into high-churn segments.
- CSV export of filtered customer data.

### 3. Churn Prediction

- Individual customer churn probability prediction.
- Interactive customer profile inputs.
- Higher-risk and lower-risk example customer presets.
- Classification using the saved probability threshold of 0.35.
- One-variable-at-a-time sensitivity analysis to compare hypothetical customer profiles.

### 4. Model Performance

- Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- Confusion matrix visualization.
- ROC curve.
- Feature importance analysis.
- Interactive threshold trade-off exploration.

---

## Dashboard Preview

Explore the different sections of the deployed ChurnIQ application.

### Business Overview

![Business Overview](screenshots/business_overview.png)

### Churn Analysis

![Churn Analysis](screenshots/churn_analysis.png)

### Churn Prediction

![Churn Prediction](screenshots/churn_prediction.png)

### Model Performance

![Model Performance](screenshots/model_performance.png)

### Feature Importance

![Feature Importance](screenshots/model_performance_features.png)

---

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Plotly |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Dashboard Development | Streamlit |
| Dataset Retrieval | KaggleHub |
| Development Environment | Jupyter Notebook |

---

## Project Structure

```text
ChurnIQ/
│
├── app.py
├── requirements.txt
│
├── models/
│   └── customer_churn_gb_pipeline.joblib
│
├── notebooks/
│   └── customer_churn_prediction.ipynb
│
├── screenshots/
│   ├── business_overview.png
│   ├── churn_analysis.png
│   ├── churn_prediction.png
│   ├── model_performance.png
│   └── model_performance_features.png
│
├── .streamlit/
│   └── secrets.toml
│
├── .gitignore
└── README.md
```

**Note:** The dataset CSV and `secrets.toml` are excluded from the GitHub repository. The application retrieves the dataset through KaggleHub at runtime.

---

## Dataset

**Dataset:** IBM Telco Customer Churn

[View Dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The project uses a publicly available telecommunications customer dataset containing **7,043 customer records**.

It includes information related to:

- Customer demographics.
- Account information.
- Service subscriptions.
- Contract types.
- Payment methods.
- Monthly and total charges.
- Customer churn status.

### Data Preprocessing

The preprocessing workflow includes:

- Handling missing and invalid values in `TotalCharges`.
- Converting numerical features into appropriate data types.
- Separating input features and target variable.
- Scaling numerical features.
- Encoding categorical features.
- Ordinal encoding of contract categories.
- Preparing a reproducible stratified train-test split.

---

## Machine Learning Workflow

The project follows a structured machine learning workflow:

1. **Business Understanding:** Defined customer churn as a binary classification problem.
2. **Exploratory Data Analysis:** Investigated customer distributions, churn patterns, and relationships between features.
3. **Data Preprocessing:** Handled missing values, prepared numerical and categorical features, and built preprocessing pipelines.
4. **Model Development:** Implemented and compared classification algorithms, including Logistic Regression and Gradient Boosting.
5. **Model Evaluation:** Evaluated models using cross-validation and classification metrics.
6. **Threshold Selection:** Selected a classification threshold of 0.35 using out-of-fold training predictions.
7. **Model Serialization:** Saved the trained preprocessing and prediction pipeline using Joblib.
8. **Application Development:** Integrated the trained pipeline into an interactive Streamlit dashboard.

### Selected Model

**Gradient Boosting Classifier**

The final model uses a scikit-learn pipeline that combines preprocessing and classification.

The serialized model artifact stores both the trained pipeline and its classification threshold, ensuring consistent predictions within the application.

---

## Model Performance

The final Gradient Boosting model achieved the following results on the test dataset at a classification threshold of **0.35**.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 77.93% |
| Precision | 56.66% |
| Recall | 71.66% |
| F1-score | 63.28% |
| ROC-AUC | 0.8463 |

### Evaluation Approach

- Stratified train-test split.
- Random state: 42.
- Test size: 20%.
- Cross-validation for model comparison.
- ROC-AUC for evaluating ranking performance.
- Precision, Recall, and F1-score for classification performance.

### Why a 0.35 Threshold?

The default classification threshold of 0.50 is not necessarily optimal for every business problem.

For ChurnIQ, a threshold of 0.35 was selected to identify more potentially churning customers and improve recall, while considering the associated precision trade-off.

The application also provides an interactive threshold analysis to demonstrate how changing the threshold affects precision, recall, and the number of flagged customers. This exploration is illustrative; deployed predictions continue to use the saved threshold of 0.35.

**Evaluation Caveat:** The test set was used more than once during model comparison and experimentation. Therefore, the reported metrics may be somewhat optimistic estimates of performance on completely unseen customers. The classification threshold was selected using out-of-fold training predictions.

---

## Installation and Setup

Follow these steps to run ChurnIQ locally.

### 1. Clone the Repository

```bash
git clone https://github.com/ikalra858-cell/ChurnIQ.git
cd ChurnIQ
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Kaggle API Access

ChurnIQ retrieves the dataset using KaggleHub. A Kaggle API token is required.

Create a `.streamlit` directory in the project root and add a `secrets.toml` file inside it.

Add your token to the file:

```toml
KAGGLE_API_TOKEN = "YOUR_KAGGLE_API_TOKEN"
```

Generate your API token through your Kaggle account settings.

**Important:** Keep your API token private. Do not commit `secrets.toml` or share your token publicly.

### 5. Run the Application

```bash
python -m streamlit run app.py --theme.base dark --theme.primaryColor "#C9A96A"
```

The application will be available at the local URL displayed in your terminal.

---

## Usage

Once the application starts:

1. Open the dashboard in your browser.
2. Explore the overall customer base through Business Overview.
3. Navigate to Churn Analysis to investigate customer segments.
4. Open Churn Prediction to enter customer information and generate a prediction.
5. Explore Model Performance to understand the model's evaluation results and threshold trade-offs.

---

## Limitations

- Model predictions represent estimated probabilities, not guaranteed customer behavior.
- The dataset represents a particular telecommunications customer population and may not generalize to other industries or customer populations.
- The test set was used during multiple stages of experimentation, which may introduce some optimism into the reported evaluation results.
- One-variable-at-a-time sensitivity comparisons are model-based hypothetical scenarios, not causal estimates.
- Real-world deployment would require monitoring, periodic retraining, and validation on newer customer data.

---

## Future Improvements

- Model monitoring and performance tracking.
- Improved explainability using SHAP.
- Model retraining with newer customer data.
- Additional classification models and comparative evaluation.
- More advanced customer segmentation.
- Integration with a real-time customer data source.

---

## Author

**Isha Kalra**

BCA Student | Machine Learning & AI Enthusiast

Interested in building practical machine learning applications and intelligent systems.

- **GitHub:** [GitHub Profile](https://github.com/ikalra858-cell)
- **LinkedIn:** [LinkedIn Profile](https://www.linkedin.com/in/ishakalra1403/)

---

*ChurnIQ — Turning customer data into actionable churn intelligence.*
