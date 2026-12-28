import cv2

img = cv2.imread("photo.jpg", cv2.IMREAD_GRAYSCALE)

detecteur = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
visages = detecteur.detectMultiScale(img, 1.1, 8, minSize=(60, 60))

print("Visages trouvés :", len(visages))

if len(visages) > 0:
    x, y, l, h = max(visages, key=lambda v: v[2] * v[3])
    visage = img[y:y+h, x:x+l]
    visage = cv2.resize(visage, (64, 64))
    cv2.imwrite("visage.jpg", visage)

for x, y, l, h in visages:
    cv2.rectangle(img, (x, y), (x + l, y + h), 255, 8)
cv2.imwrite("rectangles.jpg", img)