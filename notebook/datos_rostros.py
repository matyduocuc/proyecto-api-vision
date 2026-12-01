"""Carga EXACTAMENTE los mismos datos y la misma división que el notebook de la Evaluación 2 (CNN).
Así la CNN y el ViT se comparan con las mismas 49 fotos de test.

Uso:
    from datos_rostros import cargar_datos
    d = cargar_datos()   # dict con x_train, y_train, x_val, y_val, x_test, y_test, clases
"""
import glob
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

PROYECTO = Path(r"E:\deep learning travansal")
RUTA_FOTOS = PROYECTO / "datos" / "rostros"                     # 19 carpetas, una por alumno
RUTA_LFW = PROYECTO / ".cache" / "scikit_learn_data"           # caras públicas para "desconocido"
SEMILLA = 42
TAM = 128                                                       # lo mismo que envía la app


def _cargar_imagen(ruta, tam=(TAM, TAM)):
    with Image.open(ruta) as img:
        img = ImageOps.exif_transpose(img).convert("RGB").resize(tam, Image.LANCZOS)
        return np.asarray(img, dtype=np.uint8)


def cargar_datos(verbose=True):
    # 1. Fotos del curso (mismo orden que en la EP2: glob ordenado)
    rutas = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        rutas.extend(glob.glob(os.path.join(str(RUTA_FOTOS), "**", ext), recursive=True))
    rutas = sorted(rutas)
    x = np.stack([_cargar_imagen(r) for r in rutas])
    etiquetas = [os.path.basename(os.path.dirname(r)) for r in rutas]
    clases = sorted(set(etiquetas))
    y = np.array([clases.index(e) for e in etiquetas])
    x = x.astype("float32") / 255.0

    # 2. Clase "desconocido": 45 caras de LFW, máx. 2 por persona (misma receta que la EP2)
    from sklearn.datasets import fetch_lfw_people
    lfw = fetch_lfw_people(min_faces_per_person=20, color=True, resize=1.0,
                           slice_=(slice(0, 250), slice(0, 250)), data_home=str(RUTA_LFW))
    imgs = lfw.images * 255.0 if lfw.images.max() <= 1.5 else lfw.images
    rng = np.random.default_rng(SEMILLA)
    elegidos = []
    for persona in np.unique(lfw.target):
        idxs = np.where(lfw.target == persona)[0]
        elegidos.extend(rng.choice(idxs, size=min(2, len(idxs)), replace=False))
    elegidos = rng.permutation(elegidos)[:45]
    x_desc = np.stack([np.asarray(Image.fromarray(imgs[i].clip(0, 255).astype("uint8")).resize((TAM, TAM), Image.LANCZOS))
                       for i in elegidos]).astype("float32") / 255.0
    clases = clases + ["desconocido"]
    x = np.concatenate([x, x_desc])
    y = np.concatenate([y, np.full(len(x_desc), len(clases) - 1)])

    # 3. División 60/20/20 estratificada, semilla 42 (idéntica a la EP2)
    idx = np.arange(len(y))
    idx_tv, idx_test = train_test_split(idx, test_size=0.20, random_state=SEMILLA, stratify=y)
    idx_train, idx_val = train_test_split(idx_tv, test_size=0.25, random_state=SEMILLA, stratify=y[idx_tv])

    if verbose:
        print(f"Fotos: {len(y)} | clases: {len(clases)} | train {len(idx_train)} | val {len(idx_val)} | test {len(idx_test)}")
    return {"x_train": x[idx_train], "y_train": y[idx_train], "x_val": x[idx_val], "y_val": y[idx_val],
            "x_test": x[idx_test], "y_test": y[idx_test], "clases": clases}
