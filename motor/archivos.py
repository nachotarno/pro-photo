"""Leer y guardar fotos sin tocar nunca el archivo original."""
from __future__ import annotations

import io
import os

import numpy as np
from PIL import Image, ImageCms, ImageOps

FORMATOS_ENTRADA = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff")
_SRGB = ImageCms.createProfile("sRGB")


def leer(ruta_o_bytes) -> tuple[np.ndarray, dict]:
    """Devuelve (rgb float32 0-1 en sRGB, metadatos). Respeta la orientación y el perfil de color."""
    im = Image.open(io.BytesIO(ruta_o_bytes) if isinstance(ruta_o_bytes, (bytes, bytearray)) else ruta_o_bytes)
    exif = im.getexif()
    im = ImageOps.exif_transpose(im)
    icc = im.info.get("icc_profile")
    dieciseis = im.mode in ("I;16", "I;16B", "I", "RGB;16") or (im.mode == "RGB" and im.info.get("bits") == 16)
    if im.mode not in ("RGB", "RGBA", "L", "I;16", "I"):
        im = im.convert("RGB")
    if im.mode in ("I;16", "I"):
        arr = np.asarray(im, dtype=np.float32) / 65535.0
        arr = np.repeat(arr[..., None], 3, axis=2)
    else:
        if im.mode in ("RGBA", "L"):
            im = im.convert("RGB")
        if icc:
            try:
                origen = ImageCms.ImageCmsProfile(io.BytesIO(icc))
                if "srgb" not in (ImageCms.getProfileDescription(origen) or "").lower():
                    im = ImageCms.profileToProfile(im, origen, _SRGB, outputMode="RGB")
            except Exception:
                pass
        arr = np.asarray(im, dtype=np.float32) / 255.0
    if "Orientation" in exif or 0x0112 in exif:
        exif[0x0112] = 1
    return np.ascontiguousarray(arr), {"exif": exif.tobytes() if len(exif) else b"", "dieciseis": dieciseis}


def guardar(rgb: np.ndarray, ruta: str, formato: str = "JPG", calidad: int = 95, meta: dict | None = None) -> str:
    """Guarda en una ruta nueva. Si ya existe, agrega un número: nunca sobrescribe."""
    formato = formato.upper()
    ext = {"JPG": ".jpg", "JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[formato]
    base, _ = os.path.splitext(ruta)
    destino, n = base + ext, 2
    while os.path.exists(destino):
        destino, n = f"{base}_{n}{ext}", n + 1
    arr8 = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    im = Image.fromarray(arr8, "RGB")
    kw = {}
    if meta and meta.get("exif"):
        kw["exif"] = meta["exif"]
    perfil = ImageCms.ImageCmsProfile(_SRGB).tobytes()
    if formato in ("JPG", "JPEG"):
        im.save(destino, "JPEG", quality=int(calidad), subsampling=0 if calidad >= 90 else 2, optimize=False, icc_profile=perfil, **kw)
    elif formato == "WEBP":
        im.save(destino, "WEBP", quality=int(calidad), method=4, icc_profile=perfil, **kw)
    else:
        im.save(destino, "PNG", icc_profile=perfil, **kw)
    return destino
