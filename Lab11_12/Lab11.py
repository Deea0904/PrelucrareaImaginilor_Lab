import cv2
import numpy as np
import os
from pathlib import Path

# Laborator 11 Determinarea muchiilor obiectelor dintr-o imagine cu operatorii Prewitt, Sobel si Roberts

image_path = r'./imagine.jpg'
PRAG = 40            # pragul de binarizare (pe modulul gradientului normalizat in [0..255])

# Nucleele din slide-uri (componenta pe x si pe y)
PREWITT_X = np.array([[-1, 0, 1],
                      [-1, 0, 1],
                      [-1, 0, 1]], dtype=np.float64)
PREWITT_Y = np.array([[1, 1, 1],
                      [0, 0, 0],
                      [-1, -1, -1]], dtype=np.float64)

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[1, 2, 1],
                    [0, 0, 0],
                    [-1, -2, -1]], dtype=np.float64)

ROBERTS_X = np.array([[1, 0],
                      [0, -1]], dtype=np.float64)
ROBERTS_Y = np.array([[0, -1],
                      [1, 0]], dtype=np.float64)


# Afisare: converteste imaginea (float) la uint8; daca normalizeaza=True o scaleaza la [0..255] doar pentru vizualizare
def afisare(nume, img, normalizeaza=False):
    if normalizeaza:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    cv2.imshow(nume, np.clip(img, 0, 255).astype(np.uint8))
    cv2.waitKey(0)


# Convolutie 2D cu un nucleu (padding prin replicarea marginilor); functioneaza si pentru nuclee 2x2 (Roberts)
def convolutie(img, nucleu):
    kh, kw = nucleu.shape
    padded = np.pad(img.astype(np.float64),
                    (((kh - 1) // 2, kh // 2), ((kw - 1) // 2, kw // 2)), mode="edge")
    rez = np.zeros(img.shape, dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            rez += nucleu[i, j] * padded[i:i + img.shape[0], j:j + img.shape[1]]
    return rez


# Modulul gradientului pentru un operator dat (formula (1) din slide)
def modul_gradient(img, nucleu_x, nucleu_y):
    fx = convolutie(img, nucleu_x)
    fy = convolutie(img, nucleu_y)
    return np.sqrt(fx ** 2 + fy ** 2)


# Muchii: modulul normalizat in [0..255], apoi binarizat cu PRAG (muchie = 255, fundal = 0)
def muchii(modul, prag):
    modul_norm = cv2.normalize(modul, None, 0, 255, cv2.NORM_MINMAX)
    return np.where(modul_norm > prag, 255, 0).astype(np.uint8)


os.chdir(Path(__file__).resolve().parent)

img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Nu pot citi imaginea: {image_path}")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
afisare("Imaginea originala", gray)

operatori = [("Prewitt", PREWITT_X, PREWITT_Y),
             ("Sobel", SOBEL_X, SOBEL_Y),
             ("Roberts", ROBERTS_X, ROBERTS_Y)]

for nume, nx, ny in operatori:
    modul = modul_gradient(gray, nx, ny)
    print("%s: modul gradient min = %.2f, max = %.2f" % (nume, modul.min(), modul.max()))
    afisare(nume + " - modulul gradientului", modul, True)
    afisare(nume + " - muchii (prag = %d)" % PRAG, muchii(modul, PRAG))

cv2.destroyAllWindows()