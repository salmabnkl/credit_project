import joblib
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt

from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split

from credit_risk.data import load_data
from credit_risk.preprocessing import clean_data, split_features_target


def train():
    # 1. Chargement et nettoyage des données
    data = clean_data(load_data("data/raw/credit.csv"))
    X, y = split_features_target(data)

    # Conversion pour la signature MLflow
    X = X.astype("float64")

    # 2. Séparation des données
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 3. Configuration MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Credit-Risk-MLOps")

    # 4. Définition des modèles
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
        ),
    }

    best_score = -1
    best_model = None
    best_name = None

    # 5. Entraînement et comparaison
    for name, model in models.items():
        with mlflow.start_run(run_name=name):

            # Entraînement
            model.fit(X_train, y_train)

            # Prédiction
            predictions = model.predict(X_val)

            # Calcul des métriques
            accuracy = accuracy_score(y_val, predictions)
            f1 = f1_score(
                y_val,
                predictions,
                average="macro",
            )

            # Enregistrement des paramètres
            mlflow.log_param("model_type", name)
            mlflow.log_params(model.get_params())

            # Enregistrement des métriques
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_macro", f1)

            # Matrice de confusion
            display = ConfusionMatrixDisplay.from_predictions(
                y_val,
                predictions,
            )

            display.ax_.set_title(name)

            mlflow.log_figure(
                display.figure_,
                "confusion_matrix.png",
            )

            plt.close(display.figure_)

            # Signature du modèle
            signature = infer_signature(
                X_train,
                model.predict(X_train),
            )

            # Sauvegarde du modèle dans MLflow
            mlflow.sklearn.log_model(
                model,
                name="model",
                signature=signature,
                input_example=X_train.head(2),
                skops_trusted_types=(
                    ["sklearn.tree._tree.Tree"]
                    if isinstance(model, RandomForestClassifier)
                    else []
                ),
            )

            # Affichage des résultats
            print(f"\nModel: {name}")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"F1-score: {f1:.4f}")

            # Sélection du meilleur modèle
            if f1 > best_score:
                best_score = f1
                best_model = model
                best_name = name

    # 6. Affichage du meilleur modèle
    print("\n============================")
    print("Best model:", best_name)
    print(f"F1-score: {best_score:.4f}")
    print("============================")

    # 7. Seuil de validation provisoire
    min_f1_score = 0.75

    if best_score < min_f1_score:
        raise ValueError(f"Model validation failed: {best_score:.4f}")

    print("Model validation successful!")

    # 8. Sauvegarde du meilleur modèle validé
    joblib.dump(best_model, "model.joblib")

    print("Model saved successfully!")


if __name__ == "__main__":
    train()
