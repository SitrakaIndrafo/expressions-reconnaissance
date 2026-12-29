import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def mesurer(images):
    return pd.DataFrame({
        "luminosite": [float(i.mean()) for i in images],
        "contraste": [float(i.std()) for i in images],
        "nettete": [float(cv2.Laplacian(i, cv2.CV_64F).var()) for i in images],
    })


random.seed(42)
chemins = random.sample(sorted(Path("data/raw").glob("*/*.jpg")), 1000)
images = [cv2.imread(str(c), cv2.IMREAD_GRAYSCALE) for c in chemins]

reference = images[:500]
# SIMULATION : on assombrit 500 autres images, comme des photos prises le soir
recentes = [(i * 0.5).astype(np.uint8) for i in images[500:]]

rapport = Report([DataDriftPreset()])
resultat = rapport.run(current_data=mesurer(recentes), reference_data=mesurer(reference))
resultat.save_html("rapport_evidently.html")
print("Rapport créé : rapport_evidently.html")