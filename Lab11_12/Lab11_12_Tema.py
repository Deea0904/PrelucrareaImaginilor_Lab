import cv2
import numpy as np
import os
from collections import deque
from pathlib import Path

# Tema 11 & 12 - Algoritmul Canny pentru detectia punctelor de muchie (pas cu pas: a, b, c, d, e)

image_path = r'./imagine.jpg'
SIGMA = 1.4          # abaterea standard a filtrului Gaussian
P = 0.1              # procentul de puncte de muchie (0.01 ... 0.1)
K = 0.4              # Prag_coborat = K * Prag_inalt
NON_MUCHIE, MUCHIE_SLABA, MUCHIE_TARE = 0, 128, 255
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# Afisare: converteste imaginea (float) la uint8; daca normalizeaza=True o scaleaza la [0..255] doar pentru vizualizare
def afisare(nume, img, normalizeaza=False):
    if normalizeaza:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    cv2.imshow(nume, np.clip(img, 0, 255).astype(np.uint8))
    cv2.waitKey(0)


# Convolutie 2D cu un nucleu (padding prin replicarea marginilor)
def convolutie(img, nucleu):
    kh, kw = nucleu.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img.astype(np.float64), ((ph, ph), (pw, pw)), mode="edge")
    rez = np.zeros(img.shape, dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            rez += nucleu[i, j] * padded[i:i + img.shape[0], j:j + img.shape[1]]
    return rez


# a) Filtru Gaussian
def nucleu_gaussian(sigma):
    dim = 2 * int(np.ceil(3 * sigma)) + 1
    c = dim // 2
    y, x = np.mgrid[-c:c + 1, -c:c + 1]
    g = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def filtrare_gaussiana(img, sigma):
    return convolutie(img, nucleu_gaussian(sigma))


# b) Modulul si directia gradientului (Sobel)
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[1, 2, 1],
                    [0, 0, 0],
                    [-1, -2, -1]], dtype=np.float64)


def gradient(img):
    fx = convolutie(img, SOBEL_X)
    fy = convolutie(img, SOBEL_Y)
    modul = np.sqrt(fx ** 2 + fy ** 2)                   # formula (1)
    directie = np.degrees(np.arctan2(fy, fx)) % 180.0    # formula (2), in [0, 180)
    # marginile nu au gradient valid -> 0
    modul[0, :] = modul[-1, :] = 0
    modul[:, 0] = modul[:, -1] = 0
    # normalizare in [0..255] (impartire la 4*sqrt(2) pentru Sobel)
    return modul / (4 * np.sqrt(2)), directie


# c) Suprimarea non-maximelor modulului gradientului
# Cuantificare in 4 clase de 45 de grade (slide 12): 0 = vertical, 1 = 45, 2 = orizontal, 3 = 135
def cuantificare_directii(directie):
    q = np.zeros(directie.shape, dtype=np.uint8)
    q[(directie < 22.5) | (directie >= 157.5)] = 2
    q[(directie >= 22.5) & (directie < 67.5)] = 1
    q[(directie >= 67.5) & (directie < 112.5)] = 0
    q[(directie >= 112.5) & (directie < 157.5)] = 3
    return q


def suprimare_non_maxime(modul, directie):
    q = cuantificare_directii(directie)
    h, w = modul.shape
    rez = np.zeros_like(modul)
    # vecinii (di, dj) de-a lungul directiei gradientului (axa y in sus)
    vecini = {0: ((-1, 0), (1, 0)),
              1: ((-1, 1), (1, -1)),
              2: ((0, -1), (0, 1)),
              3: ((-1, -1), (1, 1))}
    centru = modul[1:h - 1, 1:w - 1]
    for d, ((i1, j1), (i2, j2)) in vecini.items():
        n1 = modul[1 + i1:h - 1 + i1, 1 + j1:w - 1 + j1]
        n2 = modul[1 + i2:h - 1 + i2, 1 + j2:w - 1 + j2]
        pastreaza = (q[1:h - 1, 1:w - 1] == d) & (centru > n1) & (centru > n2)
        rez[1:h - 1, 1:w - 1][pastreaza] = centru[pastreaza]
    return rez


# d) Binarizare adaptiva
def prag_adaptiv(modul, p):
    h, w = modul.shape
    hist = np.bincount(np.clip(modul, 0, 255).astype(np.int64).ravel(), minlength=256)
    nr_non_muchie = (1 - p) * (h * w - hist[0])
    suma = 0
    prag = 255
    for i in range(1, 256):
        suma += hist[i]
        if suma > nr_non_muchie:
            prag = i
            break
    return prag


def binarizare_adaptiva(modul, prag_inalt, prag_coborat):
    m = np.clip(modul, 0, 255).astype(np.int64)
    rez = np.full(m.shape, NON_MUCHIE, dtype=np.uint8)
    rez[m > prag_coborat] = MUCHIE_SLABA
    rez[m > prag_inalt] = MUCHIE_TARE
    return rez


# e) Prelungirea muchiilor prin histereza (coada, vecinatate de 8)
def histereza(img):
    rez = img.copy()
    h, w = rez.shape
    Q = deque(zip(*np.nonzero(rez == MUCHIE_TARE)))
    while Q:
        qi, qj = Q.popleft()
        for di, dj in N8:
            ni, nj = qi + di, qj + dj
            if 0 <= ni < h and 0 <= nj < w and rez[ni, nj] == MUCHIE_SLABA:
                rez[ni, nj] = MUCHIE_TARE
                Q.append((ni, nj))
    rez[rez == MUCHIE_SLABA] = NON_MUCHIE
    return rez


os.chdir(Path(__file__).resolve().parent)

img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Nu pot citi imaginea: {image_path}")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
afisare("Imaginea originala", gray)

neteda = filtrare_gaussiana(gray, SIGMA)
afisare("a) Filtru Gaussian", neteda)

modul, directie = gradient(neteda)
print("Modul gradient: min = %.2f, max = %.2f" % (modul.min(), modul.max()))
afisare("b) Modulul gradientului (normalizat pentru vizualizare)", modul, True)
afisare("b) Directia gradientului", directie / 180.0 * 255)

nms = suprimare_non_maxime(modul, directie)
afisare("c) Suprimarea non-maximelor", nms, True)

prag_inalt = prag_adaptiv(nms, P)
prag_coborat = K * prag_inalt
print("Prag_inalt = %d, Prag_coborat = %.1f" % (prag_inalt, prag_coborat))
marcat = binarizare_adaptiva(nms, prag_inalt, prag_coborat)
afisare("d) Binarizare adaptiva (tari = 255, slabe = 128)", marcat)

final = histereza(marcat)
afisare("e) Prelungirea muchiilor prin histereza", final)

cv2.destroyAllWindows()
