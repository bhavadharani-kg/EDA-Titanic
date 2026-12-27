import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def create_visualizations(df):

    project_root = Path(__file__).resolve().parent.parent

    output_folder = project_root / "reports" / "figures"
    output_folder.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    # 1. Survival by Gender
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="sex", y="survived", errorbar=None)
    plt.title("Survival Rate by Gender")
    plt.ylabel("Survival Rate")
    plt.xlabel("Gender")
    plt.savefig(output_folder / "survival_by_gender.png", dpi=300)
    plt.close()

    # 2. Survival by Passenger Class
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="pclass", y="survived", errorbar=None)
    plt.title("Survival Rate by Passenger Class")
    plt.ylabel("Survival Rate")
    plt.xlabel("Passenger Class")
    plt.savefig(output_folder / "survival_by_class.png", dpi=300)
    plt.close()

    # 3. Age Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="age", bins=30, kde=True)
    plt.title("Passenger Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Number of Passengers")
    plt.savefig(output_folder / "age_distribution.png", dpi=300)
    plt.close()

    # 4. Survival by Age Group
    age_df = df.copy()
    age_df["age_group"] = pd.cut(
        age_df["age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["Child", "Teenager", "Young Adult", "Adult", "Senior"]
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(
        data=age_df,
        x="age_group",
        y="survived",
        errorbar=None
    )
    plt.title("Survival Rate by Age Group")
    plt.ylabel("Survival Rate")
    plt.xlabel("Age Group")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_folder / "survival_by_age.png", dpi=300)
    plt.close()

    # 5. Correlation Heatmap
    numeric_df = df.select_dtypes(include="number")

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Titanic Dataset Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_folder / "correlation_heatmap.png", dpi=300)
    plt.close()

    print("All visualizations created successfully!")
    print("Saved in:", output_folder)


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parent.parent

    data_file = (
        project_root / "data" / "processed" / "titanic_cleaned.csv"
    )

    data = pd.read_csv(data_file)

    create_visualizations(data)