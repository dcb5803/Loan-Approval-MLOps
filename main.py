from fastapi import FastAPI
import mlflow.pyfunc
import pandas as pd

app = FastAPI()
model = mlflow.pyfunc.load_model("mlruns/0/<run_id>/artifacts/model")  # Replace with actual run_id

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    df = pd.get_dummies(df)
    # Ensure all expected columns exist
    for col in model.metadata.get_input_schema().input_names():
        if col not in df.columns:
            df[col] = 0
    df = df[model.metadata.get_input_schema().input_names()]
    pred = model.predict(df)
    return {"approval": bool(pred[0])}
