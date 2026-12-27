# Logistic Regression lab
Bank Customer Churn Prediction | Logistic Regression

📌 Project Overview

This project focuses on predicting bank customer churn using Logistic Regression, a supervised machine learning classification algorithm.

The main objective is to analyze customer-related information and identify patterns that can help predict whether a customer is likely to leave a bank.

Customer churn prediction is an important application of machine learning in the banking industry, as it can help financial institutions better understand customer behavior and develop effective retention strategies.

🎯 Project Objectives

- Build a binary classification model using Logistic Regression.
- Explore and preprocess customer data.
- Handle categorical features using encoding techniques.
- Apply feature scaling to improve model optimization.
- Evaluate model predictions using the Jaccard Score.

📂 Dataset

The project uses the Bank Customer Churn Prediction dataset.

The dataset contains customer-related features, including:

Feature| Description
credit_score| Customer's credit score
gender| Customer's gender
age| Customer's age
tenure| Number of years as a bank customer
balance| Account balance
products_number| Number of bank products
country| Customer's country
active_member| Whether the customer is an active member
credit_card| Whether the customer has a credit card
estimated_salary| Customer's estimated salary
churn| Target variable indicating customer churn

Target Variable:

- "0": Customer stays with the bank.
- "1": Customer leaves the bank.

🛠️ Technologies & Libraries

- Python – Main programming language.
- Pandas – Data loading and manipulation.
- NumPy – Numerical computing.
- Scikit-learn – Machine learning implementation and evaluation.

⚙️ Project Workflow

1. Data Loading and Feature Selection

Loading the dataset using Pandas and selecting relevant input features and the target variable.

2. Train-Test Split

Splitting the dataset into training and testing subsets using "train_test_split", with stratification to preserve class proportions.

3. Categorical Data Encoding

Transforming categorical variables into numerical representations:

- "LabelEncoder" for the gender feature.
- "OneHotEncoder" for the country feature.

4. Feature Scaling

Applying "StandardScaler" to standardize numerical features and improve the optimization process.

5. Model Training

Training a Logistic Regression classifier using Scikit-learn.

The model uses the "lbfgs" solver and regularization to optimize its parameters.

6. Model Prediction

Generating:

- Class predictions using "predict()".
- Class probabilities using "predict_proba()".

7. Model Evaluation

Evaluating the classification model using the Jaccard Score, which measures the similarity between predicted and actual positive labels.

📊 Evaluation Metric

Jaccard Score

The Jaccard Score is calculated as:

[
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
]

It provides a measure of overlap between the predicted positive class and the actual positive class.

🚀 Installation & Usage

1. Clone the repository

git clone https://github.com/armanheydarzadeh/Logistic-Regression-lab.git

2. Navigate to the project directory

cd Logistic-Regression-lab

3. Create a virtual environment (Optional)

python -m venv venv

Activate it on Windows:

venv\Scripts\activate

4. Install dependencies

pip install pandas numpy scikit-learn

5. Run the project

python main.py

Make sure the dataset file is located in the project directory.

📚 Key Learning Outcomes

Through this project, I practiced:

- Implementing supervised machine learning algorithms.
- Understanding binary classification problems.
- Handling categorical and numerical features.
- Applying data preprocessing techniques.
- Understanding the importance of feature scaling.
- Working with model optimization and convergence.
- Evaluating classification performance.

🔮 Future Improvements

Potential improvements and extensions include:

- Hyperparameter optimization using GridSearchCV.
- More comprehensive evaluation using Precision, Recall, F1-score, and ROC-AUC.
- Confusion Matrix analysis.
- Addressing class imbalance.
- Feature selection and feature engineering.
- Comparing Logistic Regression with Random Forest and other classification algorithms.

👨‍💻 Author

Arman Heydarzadeh

Electrical Engineering Student | Python & Machine Learning Enthusiast

GitHub: "@armanheydarzadeh" (https://github.com/armanheydarzadeh)

---

This project is part of my continuous learning journey in Machine Learning and Data Science.

