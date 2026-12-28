from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.svm import SVC

# Sur GitHub, le vrai modèle n'existe pas : on en crée un petit, juste pour le test
if not Path("models/model.pkl").exists():
    Path("models").mkdir(exist_ok=True)
    X = np.random.default_rng(0).random((10, 900))
    joblib.dump(SVC().fit(X, ["sourire", "neutre"] * 5), "models/model.pkl")

from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_page_accueil():
    assert client.get("/").status_code == 200


def test_fichier_qui_n_est_pas_une_image():
    r = client.post("/predire", files={"fichier": ("a.txt", b"bonjour")})
    assert "erreur" in r.json()


def test_image_sans_visage():
    png = cv2.imencode(".png", np.zeros((100, 100), np.uint8))[1].tobytes()
    r = client.post("/predire", files={"fichier": ("noir.png", png)})
    assert r.json() == {"erreur": "Aucun visage trouvé"}