# 📱 Mobile Usage Addiction Prediction Using Machine Learning

## 🎯 Project Overview

This project focuses on predicting the **Mobile Addiction Level** of individuals based on their mobile phone usage patterns, lifestyle habits, psychological factors, and demographic information.

Using Machine Learning regression algorithms, the project analyzes various factors influencing mobile addiction and predicts an individual's addiction level based on the given input features.

The objective is to understand mobile usage behavior, identify potential addiction patterns, and support better digital wellness decisions.

## 🎯 Problem Statement

A digital wellness company wants to understand how mobile phone usage affects individuals' mental health, lifestyle, and addiction levels.

Excessive mobile phone usage may contribute to:

- Poor sleep quality
- Increased anxiety and depression
- Reduced productivity
- Lower self-esteem
- Reduced physical activity
- Social disconnection

The goal is to build a Machine Learning model that predicts the addiction level using the given dataset.

## 💡 Business Impact

- 📱 Helps individuals understand their mobile usage habits.
- 🧠 Supports the identification of potential mobile addiction patterns.
- 🎯 Enables personalized digital wellness recommendations.
- 🚀 Encourages healthier mobile usage and lifestyle choices.

## 📊 Dataset Overview

- **Dataset:** Mobile Usage Addiction Dataset
- **Total Records:** 6,000
- **Input Features:** 21
- **Target Variable:** Addiction_Level
- **Total Columns:** 22
- **Data Type:** Mixed (Numerical and Categorical)
- **Problem Type:** Supervised Machine Learning – Regression

## 📌 Features Description

The dataset contains demographic, mobile usage, psychological, and lifestyle-related features.

| Feature | Description | Data Type |
|---|---|---|
| Name | Name of the individual | Categorical |
| Age | Age of the user | Numerical |
| Gender | Gender of the user | Categorical |
| Location | Location of the user | Categorical |
| Daily_Usage_Hours | Daily mobile usage hours | Numerical |
| Phone_Checks_Per_Day | Number of daily phone checks | Numerical |
| Apps_Used_Daily | Number of apps used daily | Numerical |
| Screen_Time_Before_Bed | Screen time before sleeping | Numerical |
| Time_on_Social_Media | Time spent on social media | Numerical |
| Time_on_Gaming | Time spent on gaming | Numerical |
| Time_on_Education | Time spent on educational activities | Numerical |
| Anxiety_Level | Anxiety level of the user | Numerical |
| Depression_Level | Depression level of the user | Numerical |
| Self_Esteem | Self-esteem level | Numerical |
| Sleep_Hours | Number of hours slept | Numerical |
| Exercise_Hours | Physical activity duration | Numerical |
| Social_Interactions | Number of social interactions | Numerical |
| Family_Communication | Family communication level | Numerical |
| Interllectual_Performance | Cognitive performance score | Numerical |
| Weekend_Usage_Hours | Mobile usage during weekends | Numerical |
| Phone_Usage_Purpose | Primary purpose of mobile usage | Categorical |
| Addiction_Level | Mobile addiction level | Numerical (Target) |

## 🛠️ Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pickle
- Joblib (Model Serialization)
- Gradio

## 🔍 Exploratory Data Analysis (EDA)

Performed Exploratory Data Analysis to understand the dataset, identify patterns, analyze feature distributions, and examine relationships between variables.

### 1. Numerical Feature Distribution

Used histograms to understand the distributions of numerical columns, including:

- Age
- Daily Usage Hours
- Sleep Hours
- Intellectual Performance
- Social Interactions
- Exercise Hours
- Anxiety Level
- Depression Level
- Self-Esteem
- Screen Time Before Bed
- Phone Checks Per Day
- Apps Used Daily
- Time on Social Media
- Time on Gaming
- Time on Education
- Family Communication
- Weekend Usage Hours
- Addiction Level

### 2. Categorical Feature Analysis

Used count plots to analyze the distribution of different mobile usage purposes using `Phone_Usage_Purpose`.

### 3. Target Variable Distribution

Analyzed the distribution of `Addiction_Level` using histograms to understand the target variable.

### 4. Relationship Analysis

Used line plots and scatter plots to explore relationships between:

- Daily Usage Hours and Addiction Level
- Daily Usage Hours and Screen Time Before Bed

### 5. Correlation Analysis

Created a correlation heatmap using numerical features to understand the relationships between input variables and the target variable.

## 🤖 Machine Learning Models Implemented

The following regression algorithms were implemented and evaluated:

1. Linear Regression
2. Decision Tree Regressor
3. K-Nearest Neighbors (KNN) Regressor
4. Support Vector Regressor (SVR)
5. Random Forest Regressor

## 📏 Model Evaluation Metrics

The models were evaluated using the following regression metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values.
- **MSE (Mean Squared Error):** Measures the average squared difference between actual and predicted values.
- **RMSE (Root Mean Squared Error):** Measures prediction error in the same unit as the target variable.
- **R² Score:** Measures how well the model explains the variance in the target variable.

## 📊 Model Performance Comparison

### Training Performance

| Model | MAE | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Linear Regression | 0.7577 | 0.9046 | 0.9511 | 0.6476 |
| Decision Tree | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| KNN | 0.5208 | 0.6315 | 0.7947 | 0.7540 |
| SVM | 0.3322 | 0.2669 | 0.5167 | 0.8960 |
| Random Forest | 0.1034 | 0.0295 | 0.1717 | 0.9885 |

### Testing Performance

| Model | MAE | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Linear Regression | 0.7661 | 0.9177 | 0.9580 | 0.6554 |
| Decision Tree | 0.1841 | 0.3839 | 0.6196 | 0.8559 |
| KNN | 0.6822 | 1.0558 | 1.0275 | 0.6035 |
| SVM | 0.4599 | 0.4270 | 0.6535 | 0.8397 |
| Random Forest | 0.2866 | 0.2146 | 0.4632 | 0.9194 |

### 🏆 Best Performing Model

Based on the testing results, **Random Forest Regressor** achieved the best overall performance among the five evaluated models.

- Testing MAE: 0.2866
- Testing MSE: 0.2146
- Testing RMSE: 0.4632
- Testing R² Score: 0.9194

The model explains approximately 91.94% of the variance in the target variable on the test dataset.

## ⚙️ Hyperparameter Tuning – Random Forest

To improve the Random Forest model, GridSearchCV was used to identify the best combination of hyperparameters.

### Cross-Validation Configuration

- Cross-validation technique: K-Fold
- Number of splits: 5
- Shuffle: True
- Random State: 42
- Scoring Metric: R² Score
- Search Method: GridSearchCV

### Best Hyperparameters

| Hyperparameter | Best Value |
|---|---|
| n_estimators | 100 |
| max_depth | None |
| max_features | 1.0 |
| min_samples_leaf | 1 |
| min_samples_split | 2 |

### Hyperparameter Tuning Result

- **Best Cross-Validation R² Score:** 0.88599

GridSearchCV helped identify the best hyperparameter combination based on cross-validation performance.

## 📁 Project Structure

```text
ML-Final-Project/
│
├── data/
│   └── dataset.csv
│
├── notebooks/
│   └── EDA_and_Model_Training.ipynb
│
├── models/
│   └── model.pkl
│
├── screenshots/
│   ├── Model Application
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd ML-Final-Project
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Application

If the project uses Gradio, run:

```bash
python app.py
```

## 📌 Key Learnings

- Performed Exploratory Data Analysis on a mixed-type dataset.
- Analyzed numerical and categorical features.
- Explored relationships between mobile usage patterns and addiction levels.
- Implemented multiple Machine Learning regression algorithms.
- Compared training and testing performance using regression metrics.
- Applied K-Fold Cross-Validation.
- Optimized Random Forest hyperparameters using GridSearchCV.
- Learned model serialization and deployment workflow.

## 🔮 Future Improvements

- Develop an interactive application for addiction level prediction.
- Improve model generalization through further feature engineering and validation.
- Explore additional regression algorithms and ensemble techniques.
- Provide digital wellness suggestions based on predicted usage patterns.

## 👩‍💻 Author

**Machine Learning Project – Mobile Usage Addiction Prediction**

Developed as part of my Machine Learning learning journey.

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback!
