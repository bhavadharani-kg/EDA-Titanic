import pandas as pd
import seaborn as sns
from pathlib import Path


def load_data():
    print("Loading Titanic dataset...")

    df = sns.load_dataset("titanic")

    if df.empty:
        raise ValueError("Titanic dataset is empty.")

    print("Dataset loaded successfully!")
    return df


def save_raw_data(df):
    project_root = Path(__file__).resolve().parent.parent

    output_folder = project_root / "data" / "raw"
    output_folder.mkdir(parents=True, exist_ok=True)

    output_file = output_folder / "titanic.csv"

    df.to_csv(output_file, index=False)

    print("Dataset saved successfully!")
    print("Location:", output_file)


if __name__ == "__main__":
    titanic_df = load_data()

    print("\nFirst 5 rows:")
    print(titanic_df.head())

    print("\nDataset shape:")
    print(titanic_df.shape)

    save_raw_data(titanic_df)