import os
import pandas as pd
import joblib

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer

# Paths
TRAIN_PATH = "data/processed/train_fe.csv"
TARGET_COLUMN = "churn"
MODEL_PATH = "models/best_model.pkl"


def train_and_select_model():
    print("🚀 Loading feature-engineered data...")
    df = pd.read_csv(TRAIN_PATH)

    # Drop rows where target is missing
    before_rows = len(df)
    df = df.dropna(subset=[TARGET_COLUMN])
    after_rows = len(df)
    print(f"🧹 Dropped {before_rows - after_rows} rows with NaN target")

    # Ensure target is integer
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    # Drop ID-like columns
    id_cols = [c for c in df.columns if "id" in c.lower()]
    if id_cols:
        df = df.drop(columns=id_cols)
        print(f"🧹 Dropped ID columns: {id_cols}")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Impute missing values in features
    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns
    )

    print("Target distribution:")
    print(y.value_counts())

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 🔥 IMPROVED MODEL (FORCED)
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced"
    )

    print("\n🔍 Training LogisticRegression with class_weight='balanced'...")
    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="f1_macro"
    )

    mean_score = scores.mean()
    print(f"   Mean CV F1 score: {mean_score:.4f}")

    # Train final model on full training data
    model.fit(X, y)

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"\n🏆 Final model trained")
    print(f"💾 Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_and_select_model()
