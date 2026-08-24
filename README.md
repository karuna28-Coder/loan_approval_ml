# Loan Approval Prediction using MLflow

## Experiment 4: MLflow Experiment Tracking

### Aim

To implement MLflow Experiment Tracking for recording model parameters, evaluation metrics, and artifacts during the training of a Machine Learning model for Loan Approval Prediction.

---

## Dataset

The project uses the Loan Prediction dataset.

Dataset details:

- Number of samples: 614
- Number of columns: 13
- Target variable: Loan_Status

### Features

- Gender
- Married
- Dependents
- Education
- Self_Employed
- ApplicantIncome
- CoapplicantIncome
- LoanAmount
- Loan_Amount_Term
- Credit_History
- Property_Area

The `Loan_ID` column is removed because it is only an identifier.

---

## Machine Learning Algorithm

Random Forest Classifier

### Model Parameters

| Parameter | Value |
|---|---:|
| n_estimators | 100 |
| max_depth | 5 |
| random_state | 42 |
| test_size | 0.20 |

---

## Preprocessing

The following preprocessing operations are performed:

1. Remove Loan_ID.
2. Separate input features and target.
3. Handle missing numerical values using median imputation.
4. Handle missing categorical values using most-frequent imputation.
5. Encode categorical variables using One-Hot Encoding.
6. Split the dataset into training and testing sets.

---

## MLflow Tracking

MLflow is used to track:

### Parameters

- n_estimators
- max_depth
- random_state
- test_size
- model_type

### Metrics

- Accuracy

### Artifacts

- loan_approval_model
- classification_report.txt

---

## How to Run

Install the dependencies:

```bash
pip install -r requirements.txt