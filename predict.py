import os
import joblib
import pandas as pd

MODEL_PATH = os.path.join("artifacts", "loan_model.pkl")

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model not found. Please run: python train_model.py"
        )
    return joblib.load(MODEL_PATH)


def predict_loan(
    gender,
    married,
    dependents,
    education,
    self_employed,
    applicant_income,
    coapplicant_income,
    loan_amount,
    loan_amount_term,
    credit_history,
    property_area
):
    model = load_model()

    data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    prediction = model.predict(data)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(data)[0]
        confidence = max(probability) * 100
    else:
        confidence = 0.0

    result = "Approved" if prediction == "Y" else "Rejected"

    return result, confidence


if __name__ == "__main__":
    result, confidence = predict_loan(
        gender="Male",
        married="Yes",
        dependents="0",
        education="Graduate",
        self_employed="No",
        applicant_income=5000,
        coapplicant_income=2000,
        loan_amount=150,
        loan_amount_term=360,
        credit_history=1.0,
        property_area="Urban"
    )

    print("Loan Prediction:", result)
    print(f"Confidence: {confidence:.2f}%")