from pathlib import Path
import cv2
import joblib
import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)

# 1. Charger les images : pixels bruts et contours HOG
pixels, contours, y = [], [], []
for classe in ["sourire", "neutre"]:
    for chemin in Path("data/raw", classe).glob("*.jpg"):
        img = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
        pixels.append(img.flatten() / 255)
        contours.append(hog.compute(img).flatten())
        y.append(classe)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("sourire-neutre")


def essayer(nom, X, modele):
    # 80 % pour apprendre, 20 % pour l'examen (même découpage à chaque essai)
    X_train, X_test, y_train, y_test = train_test_split(
        np.array(X), y, test_size=0.2, random_state=42, stratify=y
    )
    with mlflow.start_run(run_name=nom):
        print("Entraînement :", nom)
        modele.fit(X_train, y_train)
        reponses = modele.predict(X_test)
        score = accuracy_score(y_test, reponses)
        mlflow.log_param("modele", type(modele).__name__)
        mlflow.log_param("entree", nom)
        mlflow.log_metric("accuracy", score)
        print(classification_report(y_test, reponses))
    return modele


essayer("pixels", pixels, LogisticRegression(max_iter=1000))
meilleur = essayer("hog", contours, SVC(C=2, class_weight="balanced"))

Path("models").mkdir(exist_ok=True)
joblib.dump(meilleur, "models/model.pkl")
print("Modèle enregistré")