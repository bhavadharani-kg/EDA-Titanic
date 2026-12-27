import pandas as pd
from pathlib import Path


def clean_data(df):
    cleaned = df.copy()

    # Remove duplicate rows
    cleaned = cleaned.drop_duplicates().copy()

    # Fill missing age using median by passenger class and sex
    cleaned["age"] = cleaned.groupby(
        ["pclass", "sex"], observed=True
    )["age"].transform(
        lambda group: group.fillna(group.median())
    )

    # Fill any remaining missing ages
    cleaned["age"] = cleaned["age"].fillna(
        cleaned["age"].median()
    )

    # Fill missing embarked values
    if cleaned["embarked"].isna().any():
        mode_value = cleaned["embarked"].mode()
        if not mode_value.empty:
            cleaned["embarked"] = cleaned["embarked"].fillna(
                mode_value.iloc[0]
            )

    # Remove deck column
    if "deck" in cleaned.columns:
        cleaned = cleaned.drop(columns=["deck"])

    return cleaned


def save_processed_data(df):
    project_root = Path(__file__).resolve().parent.parent

    output_folder = project_root / "data" / "processed"
    output_folder.mkdir(parents=True, exist_ok=True)

    output_file = output_folder / "titanic_cleaned.csv"
    df.to_csv(output_file, index=False)

    return output_file


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parent.parent
    raw_file = project_root / "data" / "raw" / "titanic.csv"

    data = pd.read_csv(raw_file)

    print("Original dataset shape:", data.shape)

    print("\nMissing values before cleaning:")
    print(data.isnull().sum())

    cleaned_data = clean_data(data)

    print("\nMissing values after cleaning:")
    print(cleaned_data.isnull().sum())

    print("\nCleaned dataset shape:", cleaned_data.shape)

    saved_path = save_processed_data(cleaned_data)

    print("\nCleaned dataset saved successfully!")
    print(saved_path)