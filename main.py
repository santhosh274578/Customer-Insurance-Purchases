from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from data_preparation import load_data, prepare_data
from train_models import build_models, build_param_grids
from model_evaluation import evaluate_models, plot_model_comparison
from predictions import predict_scenarios
from hypothesis_testing import sensitivity_analysis

OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

def main():
    df = load_data()
    X_train, X_test, y_train, y_test = prepare_data(df)

    print("=" * 70)
    print("CUSTOMER INSURANCE PURCHASE PREDICTION")
    print("=" * 70)
    print("Dataset shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nTarget distribution:\n", df["Purchased"].value_counts())
    print("\nTraining samples:", len(X_train), " Testing samples:", len(X_test))

    models = build_models()
    grids = build_param_grids()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    tuned = {}
    tuning_rows = []
    for name, model in models.items():
        print(f"\nTuning {name}...")
        search = GridSearchCV(
            model, grids[name], scoring="f1", cv=cv, n_jobs=-1, refit=True
        )
        search.fit(X_train, y_train)
        tuned[name] = search.best_estimator_
        tuning_rows.append({
            "Model": name,
            "Best_CV_F1": search.best_score_,
            "Best_Params": str(search.best_params_)
        })

    pd.DataFrame(tuning_rows).to_csv(OUTPUT / "tuning_results.csv", index=False)

    results = evaluate_models(tuned, X_test, y_test, OUTPUT)
    plot_model_comparison(results, OUTPUT)

    print("\nMODEL COMPARISON")
    print(results.to_string(index=False))

    best_name = results.iloc[0]["Model"]
    best_model = tuned[best_name]
    print(f"\nSelected model: {best_name}")

    predictions = predict_scenarios(best_model)
    predictions.to_csv(OUTPUT / "scenario_predictions.csv", index=False)
    print("\nSCENARIO PREDICTIONS")
    print(predictions.to_string(index=False))

    sensitivity_analysis(best_model, OUTPUT)
    joblib.dump(best_model, OUTPUT / "best_insurance_model.joblib")

    # Save a compact text report
    report = []
    report.append("CUSTOMER INSURANCE ML REPORT")
    report.append("=" * 60)
    report.append(f"Dataset shape: {df.shape}")
    report.append(f"Selected model: {best_name}")
    report.append("\nModel comparison:")
    report.append(results.to_string(index=False))
    report.append("\nScenario predictions:")
    report.append(predictions.to_string(index=False))
    report.append("\nImportant limitation:")
    report.append(
        "The original salary range is 15,000-150,000. Salary=0 and very large salaries "
        "such as 2,500,000 or 100,000,000 are outside the observed training range. "
        "Predictions for such inputs are extrapolations and should be validated with "
        "real customer data before business use."
    )
    (OUTPUT / "final_report.txt").write_text("\n".join(report), encoding="utf-8")

    print(f"\nAll outputs saved in: {OUTPUT.resolve()}")

if __name__ == "__main__":
    main()
