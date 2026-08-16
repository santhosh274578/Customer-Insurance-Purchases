import pandas as pd

SCENARIOS = pd.DataFrame([
    {"Scenario": "Q1-A", "Age": 30, "EstimatedSalary": 87000},
    {"Scenario": "Q1-B", "Age": 40, "EstimatedSalary": 0},
    {"Scenario": "Q1-C", "Age": 40, "EstimatedSalary": 100000},
    {"Scenario": "Q1-D", "Age": 50, "EstimatedSalary": 0},
    {"Scenario": "Q2-A", "Age": 18, "EstimatedSalary": 0},
    {"Scenario": "Q2-B", "Age": 22, "EstimatedSalary": 600000},
    {"Scenario": "Q2-C", "Age": 35, "EstimatedSalary": 2500000},
    {"Scenario": "Q2-D", "Age": 60, "EstimatedSalary": 100000000},
])

def predict_scenarios(model, scenarios=SCENARIOS):
    X = scenarios[["Age", "EstimatedSalary"]]
    out = scenarios.copy()
    out["Prediction"] = model.predict(X)
    out["Prediction_Label"] = out["Prediction"].map({0: "Not Purchased", 1: "Purchased"})
    if hasattr(model, "predict_proba"):
        out["Purchase_Probability"] = model.predict_proba(X)[:, 1]
    return out

if __name__ == "__main__":
    print(SCENARIOS)
