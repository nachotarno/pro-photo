"""
Servidor local del motor (lo usará la app en la etapa 3).
Corre solo en tu computadora: http://127.0.0.1:8765  — las fotos no salen de tu PC.
"""
from __future__ import annotations

import io
import json
import os
import sys
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import archivos  # noqa: E402
import motor  # noqa: E402

app = FastAPI(title="PRO PHOTO motor", version="0.2")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["X-Informe"])
MAX_BYTES = 60 * 1024 * 1024
import asyncio
_cupos = asyncio.Semaphore(2)   # como mucho 2 fotos a la vez: la PC sigue fluida
_ultima: dict[str, int] = {}     # última versión pedida por cada foto (para saltear pedidos viejos)


async def _leer(foto: UploadFile):
    datos = await foto.read()
    if len(datos) > MAX_BYTES:
        raise HTTPException(413, "La foto supera los 60 MB")
    try:
        return archivos.leer(datos)
    except Exception:
        raise HTTPException(415, "Formato no soportado: usá JPG, PNG, WEBP o TIFF")


APP_HTML = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "index.html")


@app.get("/")
def pagina():
    return FileResponse(APP_HTML, headers={"Cache-Control": "no-store"})


@app.get("/api/estado")
def estado():
    return {"ok": True, "estilos": motor.ESTILOS, "intensidad_base": motor.INTENSIDAD_BASE,
            "caras": os.path.exists(motor.MODELO_CARAS)}


@app.post("/api/analizar")
async def analizar(foto: UploadFile = File(...), estilo: str = Form("auto"), intensidad: int = Form(motor.INTENSIDAD_BASE)):
    rgb, _ = await _leer(foto)
    a = motor.analizar(rgb)
    p = motor.decidir(a, estilo, intensidad)
    return {"analisis": a.__dict__, "parametros": p, "informe": motor.informe(p, a)}


@app.post("/api/procesar")
async def procesar(foto: UploadFile = File(...), estilo: str = Form("auto"), intensidad: int = Form(motor.INTENSIDAD_BASE),
                   formato: str = Form("JPG"), calidad: int = Form(95), enderezar: bool = Form(False),
                   recortar: bool = Form(False), movimiento: bool = Form(False), manuales: str = Form("{}"), vista_previa: int = Form(0),
                   foto_id: str = Form(""), version: int = Form(0)):
    if estilo not in motor.ESTILOS:
        raise HTTPException(422, "Estilo desconocido")
    rgb, meta = await _leer(foto)
    if vista_previa:
        rgb, _ = motor.reducir(rgb, int(vista_previa))
    try:
        man = json.loads(manuales or "{}")
    except json.JSONDecodeError:
        man = {}
    from starlette.concurrency import run_in_threadpool
    if foto_id:
        _ultima[foto_id] = max(_ultima.get(foto_id, 0), version)
    async with _cupos:
        if foto_id and version < _ultima.get(foto_id, 0):
            raise HTTPException(409, "Pedido reemplazado por uno más nuevo")
        out, a, p, inf = await run_in_threadpool(motor.mejorar, rgb, estilo, intensidad, enderezar, recortar, man, movimiento)
    arr = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    fmt = formato.upper()
    kw = {"exif": meta["exif"]} if meta.get("exif") else {}
    if fmt == "PNG":
        Image.fromarray(arr).save(buf, "PNG", **kw)
        tipo = "image/png"
    elif fmt == "WEBP":
        Image.fromarray(arr).save(buf, "WEBP", quality=calidad, **kw)
        tipo = "image/webp"
    else:
        Image.fromarray(arr).save(buf, "JPEG", quality=calidad, subsampling=0 if calidad >= 90 else 2, **kw)
        tipo = "image/jpeg"
    cab = quote(json.dumps({"informe": inf, "diagnostico": a.diagnostico, "caras": len(a.caras)}, ensure_ascii=False))
    return Response(buf.getvalue(), media_type=tipo, headers={"X-Informe": cab})


if __name__ == "__main__":
    import threading
    import webbrowser

    import uvicorn
    print("\nPRO PHOTO está abierto en http://127.0.0.1:8765")
    print("Dejá esta ventana abierta mientras usás la app. Cerrala para apagarla.\n")
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8765")).start()
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
