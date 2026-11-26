# Adult Census Income Prediction

A Machine Learning project that predicts whether an individual's annual income is above or below $50K based on demographic and employment-related information from the Adult Census Income dataset.

## Live Demo

🚀 **Try the application:**  
https://adult-income-prediction-lx7qsx7warsrhccsfxgeks.streamlit.app/

## Project Overview

The objective of this project is to build a machine learning classification model that predicts an individual's income category using census data.

The project includes data preprocessing, exploratory data analysis, model training, model evaluation, hyperparameter tuning, and deployment using Streamlit.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Git and GitHub

## Dataset

The project uses the Adult Census Income dataset.

The dataset contains demographic and employment-related features, including:

- Age
- Workclass
- Education
- Education Number
- Marital Status
- Occupation
- Relationship
- Race
- Sex
- Capital Gain
- Capital Loss
- Hours Per Week
- Native Country

**Target variable:** Income

- `<=50K`
- `>50K`

## Machine Learning Workflow

1. Data loading and understanding
2. Data cleaning and handling missing values
3. Duplicate removal
4. Exploratory Data Analysis (EDA)
5. Categorical feature encoding
6. Feature preprocessing
7. Train-test splitting
8. Model training and comparison
9. Hyperparameter tuning using GridSearchCV
10. Model evaluation
11. Model serialization using Joblib
12. Deployment using Streamlit Community Cloud

## Model Performance

The tuned Gradient Boosting model achieved the following results on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 87.68% |
| ROC-AUC | 0.9306 |
| Precision (>50K) | 0.80 |
| Recall (>50K) | 0.66 |
| F1-score (>50K) | 0.72 |

## Project Structure

```text
adult-income-prediction/
│
├── app.py
├── requirements.txt
├── .gitignore
│
└── models/
    └── adult_income_best_model.pkl
```

## Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/PREMKUMAR6690/adult-income-prediction.git
```

### 2. Navigate to the project directory

```bash
cd adult-income-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Deployment

This application is deployed using **Streamlit Community Cloud**.

Live application:  
https://adult-income-prediction-lx7qsx7warsrhccsfxgeks.streamlit.app/

## Key Learnings

- Data preprocessing and feature engineering
- Handling categorical and numerical features
- Building machine learning pipelines
- Comparing classification algorithms
- Hyperparameter tuning using GridSearchCV
- Evaluating classification models using accuracy, precision, recall, F1-score, and ROC-AUC
- Deploying machine learning models using Streamlit

## Author

**PREMKUMAR6690**

GitHub: https://github.com/PREMKUMAR6690

---
## Application Screenshots

### 1. Application Interface 1
![Application Interface](screenshots/app-interface.png)

### 2. Application Interface 2
![Prediction Result 1](screenshots/prediction-result-1.png)

### 3. Prediction Result 
![Prediction Result 2](screenshots/prediction-result-2.png)

⭐ If you find this project interesting, consider giving the repository a star!
