# 🤖 Customer Churn Prediction Using Artificial Neural Network (ANN)

## 📌 Project Overview

Customer Churn Prediction is a Deep Learning project that predicts whether a customer is likely to leave a bank or continue using its services.

This project uses an **Artificial Neural Network (ANN)** built with TensorFlow and Keras to predict customer churn based on customer information such as age, gender, geography, credit score, account balance, and other banking details.

https://ann-classification-churn-d5sattkfojayvaatchz75t.streamlit.app/

The trained model is integrated into an interactive **Streamlit web application**, where users can enter customer information and instantly receive churn predictions with probability scores.

## 🎯 Project Objectives

- Predict whether a customer is likely to leave the bank.
- Apply Artificial Neural Networks to a real-world classification problem.
- Perform data preprocessing and feature engineering.
- Handle categorical variables using Label Encoding and One-Hot Encoding.
- Apply StandardScaler for feature scaling.
- Build and deploy a deep learning model.
- Develop an interactive prediction application using Streamlit.

## 🛠️ Technologies & Tools Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Manipulation |
| NumPy | Numerical Operations |
| TensorFlow | Deep Learning Framework |
| Keras | ANN Model Development |
| Scikit-learn | Preprocessing and Scaling |
| Streamlit | Web Application Development |
| Pickle | Saving Trained Preprocessing Objects |
| Jupyter Notebook | Model Development |

## 📂 Project Structure

```text
ANN-Customer-Churn-Prediction/
│
├── Churn_Modelling.csv
│
├── experiments.ipynb
│
├── app.py
│
├── model.h5
│
├── scaler.pkl
│
├── label_encoder_gender.pkl
│
├── onehot_encoder_geo.pkl
│
├── requirements.txt
│
└── README.md
```

## 📊 Dataset Information

**Dataset:** Churn Modelling Dataset

The dataset contains customer banking information used to predict customer churn.

### Important Features

| Feature | Description |
|---|---|
| CreditScore | Customer's credit score |
| Geography | Customer's country |
| Gender | Customer's gender |
| Age | Customer's age |
| Tenure | Number of years with the bank |
| Balance | Customer's account balance |
| NumOfProducts | Number of banking products |
| HasCrCard | Whether the customer has a credit card |
| IsActiveMember | Whether the customer is an active member |
| EstimatedSalary | Customer's estimated salary |

**Target Variable:**
- `Exited = 1`: Customer has left the bank.
- `Exited = 0`: Customer continues with the bank.

## ⚙️ Project Workflow

### 1. Data Loading
- Imported the dataset using Pandas.
- Inspected the dataset and its features.

### 2. Data Preprocessing
- Removed unnecessary columns:
  - RowNumber
  - CustomerId
  - Surname

### 3. Feature Encoding

Applied categorical encoding:

- Label Encoding for Gender.
- One-Hot Encoding for Geography.

### 4. Train-Test Split

Split the dataset into:

- 80% Training Data
- 20% Testing Data

Used `random_state=42` for reproducibility.

### 5. Feature Scaling

Applied StandardScaler to standardize numerical features before feeding them into the ANN model.

### 6. ANN Model Development

Developed an Artificial Neural Network using TensorFlow and Keras.

**Model Architecture:**

| Layer | Neurons | Activation |
|---|---:|---|
| Input Layer | Based on input features | - |
| Hidden Layer 1 | 64 | ReLU |
| Hidden Layer 2 | 32 | ReLU |
| Output Layer | 1 | Sigmoid |

The sigmoid activation function produces a probability between 0 and 1 for binary classification.

### 7. Model Saving

Saved the trained model and preprocessing objects using:

- `model.h5`
- `scaler.pkl`
- `label_encoder_gender.pkl`
- `onehot_encoder_geo.pkl`

### 8. Model Deployment

Developed an interactive Streamlit application that:

1. Accepts customer information.
2. Performs categorical encoding.
3. Applies feature scaling.
4. Passes the processed data to the trained ANN model.
5. Displays the churn probability.
6. Predicts whether the customer is likely to churn.



## 🖥️ Application Features

- Interactive customer information input.
- Geography and gender selection.
- Customer age and credit score input.
- Banking balance and salary information.
- Real-time churn probability prediction.
- Clear classification results.

### Prediction Output

The application displays:

**Churn Probability:** Probability that a customer will leave the bank.

**Prediction:**
- If probability > 0.5: Customer is likely to churn.
- If probability ≤ 0.5: Customer is not likely to churn.

## 💡 Business Applications

This project can help banking institutions:

- Identify customers who may leave.
- Improve customer retention strategies.
- Understand customer churn patterns.
- Develop targeted marketing campaigns.
- Improve customer relationship management.
- Reduce customer attrition.





---

⭐ If you find this project useful, consider giving it a star!
