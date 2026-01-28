import pandas as pd
import os

INPUT_TRAIN = "data/processed/train.csv"
INPUT_TEST = "data/processed/test.csv"

OUTPUT_TRAIN = "data/processed/train_fe.csv"
OUTPUT_TEST = "data/processed/test_fe.csv"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    # 1️⃣ Age bucket
    df["age_bucket"] = pd.cut(
        df["age"],
        bins=[0, 30, 45, 60, 100],
        labels=["young", "mid", "senior", "old"]
    )

    # 2️⃣ Balance to salary ratio
    df["balance_salary_ratio"] = df["balance"] / (df["estimated_salary"] + 1)

    # 3️⃣ Products per tenure
    df["products_per_tenure"] = df["products_number"] / (df["tenure"] + 1)

    # 4️⃣ High value customer flag
    df["is_high_value_customer"] = (
        (df["balance"] > df["balance"].median()) &
        (df["estimated_salary"] > df["estimated_salary"].median())
    ).astype(int)

    return df


def run_feature_engineering():
    print("🛠️ Loading processed data...")
    train_df = pd.read_csv(INPUT_TRAIN)
    test_df = pd.read_csv(INPUT_TEST)

    # Add features
    train_df = add_features(train_df)
    test_df = add_features(test_df)

    # One-hot encode newly created categorical feature
    train_df = pd.get_dummies(train_df, columns=["age_bucket"], drop_first=True)
    test_df = pd.get_dummies(test_df, columns=["age_bucket"], drop_first=True)

    # Align columns
    train_df, test_df = train_df.align(test_df, join="left", axis=1, fill_value=0)

    # Ensure output directory exists
    os.makedirs("data/processed", exist_ok=True)

    # Save feature-engineered data
    train_df.to_csv(OUTPUT_TRAIN, index=False)
    test_df.to_csv(OUTPUT_TEST, index=False)

    print("✅ Feature engineering complete")
    print(f"Train FE shape: {train_df.shape}")
    print(f"Test FE shape: {test_df.shape}")


if __name__ == "__main__":
    run_feature_engineering()
