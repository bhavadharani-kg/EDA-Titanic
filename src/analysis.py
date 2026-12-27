import pandas as pd
from pathlib import Path


def analyze_survival(df):

    print("\n========== TITANIC SURVIVAL ANALYSIS ==========")

    # Survival by gender
    print("\n1. Survival by Gender:")
    gender_analysis = df.groupby("sex", observed=True)["survived"].mean() * 100
    print(gender_analysis.round(2))

    # Survival by passenger class
    print("\n2. Survival by Passenger Class:")
    class_analysis = df.groupby("pclass", observed=True)["survived"].mean() * 100
    print(class_analysis.round(2))

    # Create age groups
    df = df.copy()
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["Child", "Teenager", "Young Adult", "Adult", "Senior"]
    )

    # Survival by age group
    print("\n3. Survival by Age Group:")
    age_analysis = df.groupby("age_group", observed=True)["survived"].mean() * 100
    print(age_analysis.round(2))

    print("\n========== KEY FINDINGS ==========")

    if gender_analysis.get("female", 0) > gender_analysis.get("male", 0):
        print("Women had a higher survival rate than men.")

    if class_analysis.get(1, 0) > class_analysis.get(3, 0):
        print("First-class passengers had a higher survival rate than third-class passengers.")

    print("Survival rates differ across age groups.")


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parent.parent
    data_file = project_root / "data" / "processed" / "titanic_cleaned.csv"

    data = pd.read_csv(data_file)

    analyze_survival(data)