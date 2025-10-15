import pandas as pd
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Embedded dataset
data = {
    "Gender": ["Male", "Female", "Male", "Female"],
    "Married": ["Yes", "No", "Yes", "No"],
    "Education": ["Graduate", "Not Graduate", "Graduate", "Graduate"],
    "ApplicantIncome": [5000, 3000, 4000, 2500],
    "LoanAmount": [200, 100, 150, 80],
    "Loan_Status": ["Y", "N", "Y", "N"]
}
df = pd.DataFrame(data)

# Preprocessing
X = pd.get_dummies(df.drop("Loan_Status", axis=1))
y = df["Loan_Status"].map({"Y": 1, "N": 0})
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)

# MLflow tracking
with mlflow.start_run():
    clf = RandomForestClassifier()
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(clf, "model")
