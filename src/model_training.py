import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def train_models(df):

    # Select useful input features
    features = [
        "pclass", "sex", "age", "sibsp",
        "parch", "fare", "embarked", "alone"
    ]

    X = df[features]
    y = df["survived"]

    numeric_features = [
        "pclass", "age", "sibsp", "parch", "fare"
    ]

    categorical_features = ["sex", "embarked", "alone"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42, max_depth=5
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42
        )
    }

    best_accuracy = 0
    best_model = None
    results = []

    for name, classifier in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        results.append({
            "Model": name,
            "Accuracy": round(accuracy * 100, 2)
        })

        print(f"\n{name}")
        print("Accuracy:", round(accuracy * 100, 2), "%")
        print(classification_report(y_test, predictions))

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = pipeline

    results_df = pd.DataFrame(results)

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    return best_model, results_df


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parent.parent

    data_file = (
        project_root / "data" / "processed" / "titanic_cleaned.csv"
    )

    df = pd.read_csv(data_file)

    best_model, results = train_models(df)

    model_folder = project_root / "models"
    model_folder.mkdir(parents=True, exist_ok=True)

    model_path = model_folder / "best_titanic_model.pkl"

    joblib.dump(best_model, model_path)

    results.to_csv(
        project_root / "reports" / "model_comparison.csv",
        index=False
    )

    print("\nBest model saved successfully!")
    print("Model location:", model_path)