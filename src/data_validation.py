import pandas as pd

DATA_PATH = "data/raw/data.csv"
TARGET_COLUMN = "churn"

def validate_data(path: str):
    print("🔍 Loading data...")
    df = pd.read_csv(path)

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower()

    print(f"Shape: {df.shape}")

    # Check missing values
    if df.isnull().sum().any():
        print("⚠️ Missing values found:")
        print(df.isnull().sum()[df.isnull().sum() > 0])
    else:
        print("✅ No missing values")

    # Check duplicates
    dup_count = df.duplicated().sum()
    print(f"🔁 Duplicate rows: {dup_count}")

    # Check target variable
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"❌ Target column '{TARGET_COLUMN}' not found")
    else:
        print("🎯 Target column found")

    print("✅ Data validation completed successfully")

if __name__ == "__main__":
    validate_data(DATA_PATH)
