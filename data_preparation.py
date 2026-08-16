from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

def load_data(path="Social_Network_Ads.csv"):
    df = pd.read_csv(path)
    required = {"Age", "EstimatedSalary", "Purchased"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df

def prepare_data(df):
    X = df[["Age", "EstimatedSalary"]].copy()
    y = df["Purchased"].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print("\nShape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nTarget distribution:\n", df["Purchased"].value_counts())
