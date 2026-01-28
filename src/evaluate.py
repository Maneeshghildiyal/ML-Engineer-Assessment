import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, f1_score

TEST_PATH = "data/processed/test_fe.csv"
MODEL_PATH = "models/best_model.pkl"
TARGET_COLUMN = "churn"


def evaluate_model():
    print("📊 Loading test data and model...")

    df = pd.read_csv(TEST_PATH)
    model = joblib.load(MODEL_PATH)

    # Drop rows with NaN target if any
    df = df.dropna(subset=[TARGET_COLUMN])
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    # Drop ID-like columns
    id_cols = [c for c in df.columns if "id" in c.lower()]
    if id_cols:
        df = df.drop(columns=id_cols)

    X_test = df.drop(columns=[TARGET_COLUMN])
    y_test = df[TARGET_COLUMN]

    # Impute missing values (same logic as training)
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy="median")
    X_test = pd.DataFrame(
        imputer.fit_transform(X_test),
        columns=X_test.columns
    )

    # Predictions
    y_pred = model.predict(X_test)

    print("\n✅ Test F1 Score:", f1_score(y_test, y_pred))
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred))

    print("\n🧩 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    evaluate_model()
