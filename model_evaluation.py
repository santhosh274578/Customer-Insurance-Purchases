from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate_models(models, X_test, y_test, output_dir="outputs"):
    output_dir = Path(output_dir)
    (output_dir / "confusion_matrices").mkdir(parents=True, exist_ok=True)

    rows = []
    for name, model in models.items():
        pred = model.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1_Score": f1_score(y_test, pred, zero_division=0)
        })

        cm = confusion_matrix(y_test, pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Not Purchased", "Purchased"],
                    yticklabels=["Not Purchased", "Purchased"])
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(output_dir / "confusion_matrices" / f"{name.replace(' ', '_')}.png", dpi=160)
        plt.close()

    results = pd.DataFrame(rows).sort_values("F1_Score", ascending=False)
    results.to_csv(output_dir / "model_comparison.csv", index=False)
    return results

def plot_model_comparison(results, output_dir="outputs"):
    output_dir = Path(output_dir)
    plt.figure(figsize=(10, 6))
    melted = results.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1_Score"])
    sns.barplot(data=melted, x="Model", y="value", hue="variable")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.ylabel("Score")
    plt.title("Classification Model Comparison")
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=160)
    plt.close()
