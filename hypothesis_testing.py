from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def sensitivity_analysis(model, output_dir="outputs"):
    output_dir = Path(output_dir)
    ages = np.arange(18, 61)
    salaries = [30000, 70000, 120000]

    rows = []
    for salary in salaries:
        X = pd.DataFrame({"Age": ages, "EstimatedSalary": salary})
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[:, 1]
        else:
            probs = model.predict(X)
        for age, prob in zip(ages, probs):
            rows.append({"Age": age, "EstimatedSalary": salary, "PurchaseProbability": prob})

    curve = pd.DataFrame(rows)
    curve.to_csv(output_dir / "hypothesis_sensitivity.csv", index=False)

    plt.figure(figsize=(9, 6))
    for salary in salaries:
        sub = curve[curve["EstimatedSalary"] == salary]
        plt.plot(sub["Age"], sub["PurchaseProbability"], label=f"Salary={salary:,}")
    plt.xlabel("Age")
    plt.ylabel("Predicted purchase probability")
    plt.title("Sensitivity Analysis: Age and Salary")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "hypothesis_sensitivity.png", dpi=160)
    plt.close()
    return curve
