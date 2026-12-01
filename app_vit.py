"""
API de reconocimiento de rostros con ViT (EFT - Deep Learning AVY1103).
Reemplazo directo de app.py de la EP2: MISMOS endpoints y MISMO JSON de respuesta,
así la app móvil (app-rostros) funciona sin cambios.

Ejecutar (desde esta carpeta):
    uvicorn app_vit:app --host 0.0.0.0 --port 8000
Probar:
    http://127.0.0.1:8000/docs
"""
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

_AQUI = Path(__file__).resolve().parent
# busca el modelo junto a la API (carpeta de entrega) o en eft/ (prefiere el de 50 épocas)
_CANDIDATOS = [_AQUI / "modelo_vit_rostros", _AQUI.parent / "modelo_vit_rostros_50ep", _AQUI.parent / "modelo_vit_rostros"]
_POR_DEFECTO = next((c for c in _CANDIDATOS if c.exists()), _CANDIDATOS[0])
RUTA_MODELO = Path(os.getenv("RUTA_MODELO", _POR_DEFECTO))
TAM_APP = 128          # lo que envía la app (y con lo que se entrenó)
TAM_VIT = 224          # lo que espera ViT
UMBRAL = float(os.getenv("UMBRAL", "0.50"))   # 0,50: elegido con la tabla de umbral del notebook (ViT 50 épocas)

app = FastAPI(title="API Reconocimiento de Rostros - EFT (ViT)", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

modelo = None
clases = []
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"


@app.on_event("startup")
def cargar_recursos():
    global modelo, clases
    from transformers import ViTForImageClassification
    modelo = ViTForImageClassification.from_pretrained(RUTA_MODELO).to(dispositivo).eval()
    with open(RUTA_MODELO / "clases.json", encoding="utf-8") as f:
        clases = json.load(f)
    print(f"Modelo ViT cargado. {len(clases)} clases. Umbral = {UMBRAL}. Dispositivo = {dispositivo}")


def preprocesar(contenido: bytes) -> torch.Tensor:
    """Igual que en el entrenamiento: RGB, 128x128 (LANCZOS), /255, luego 224x224 y normalización de ViT."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(contenido))).convert("RGB")
    img = img.resize((TAM_APP, TAM_APP), Image.LANCZOS)
    x = torch.from_numpy(np.asarray(img, dtype="float32") / 255.0).permute(2, 0, 1).unsqueeze(0)
    x = F.interpolate(x, size=(TAM_VIT, TAM_VIT), mode="bilinear", align_corners=False)
    return ((x - 0.5) / 0.5).to(dispositivo)


@app.get("/")
def raiz():
    return {"mensaje": "API de reconocimiento de rostros activa (ViT)",
            "clases": len(clases), "umbral": UMBRAL}


@app.post("/predecir/")
async def predecir(archivo: UploadFile = File(...)):
    if modelo is None:
        raise HTTPException(503, "El modelo aún no está cargado")
    try:
        x = preprocesar(await archivo.read())
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "El archivo no es una imagen válida")

    with torch.no_grad():
        probs = modelo(pixel_values=x).logits.softmax(-1)[0].cpu().numpy()
    idx = int(np.argmax(probs))
    confianza = float(probs[idx])
    top3 = [{"nombre": clases[i].replace("_", " ").title(), "probabilidad": round(float(probs[i]), 4)}
            for i in np.argsort(probs)[::-1][:3]]
    es_desconocido = clases[idx].lower().startswith("desconocido")

    if confianza < UMBRAL or es_desconocido:
        return {"nombre_archivo": archivo.filename, "encontrado": False,
                "clase_predicha": None, "confianza": round(confianza, 4),
                "mensaje": "La persona no está en la base de datos", "top3": top3}

    nombre = clases[idx].replace("_", " ").title()
    return {"nombre_archivo": archivo.filename, "encontrado": True,
            "clase_predicha": nombre, "confianza": round(confianza, 4),
            "mensaje": f"Persona identificada: {nombre}", "top3": top3}
