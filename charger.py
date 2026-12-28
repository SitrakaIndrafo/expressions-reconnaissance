from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report

hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)

X = []
y = []
for classe in ["sourire", "neutre"]:
    for chemin in Path("data/raw", classe).glob("*.jpg"):
        img = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
        X.append(hog.compute(img).flatten())
        y.append(classe)
X = np.array(X)
print(X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Entraînement en cours...")
modele = SVC(C=2, class_weight="balanced")
modele.fit(X_train, y_train)
print(classification_report(y_test, modele.predict(X_test)))

Path("models").mkdir(exist_ok=True)
joblib.dump(modele, "models/model.pkl")
print("Modèle enregistré")