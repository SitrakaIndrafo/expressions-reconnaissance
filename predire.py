import cv2
import joblib

modele = joblib.load("models/model.pkl")

img = cv2.imread("neutre.jpg", cv2.IMREAD_GRAYSCALE)
detecteur = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
visages = detecteur.detectMultiScale(img, 1.1, 8, minSize=(60, 60))

if len(visages) == 0:
    print("Aucun visage trouvé")
else:
    x, y, l, h = max(visages, key=lambda v: v[2] * v[3])
    visage = cv2.resize(img[y:y+h, x:x+l], (48, 48))
    pixels = visage.flatten() / 255

    reponse = modele.predict([pixels])[0]
    confiance = modele.predict_proba([pixels]).max()
    print("Réponse :", reponse)
    print("Confiance :", round(float(confiance) * 100), "%")