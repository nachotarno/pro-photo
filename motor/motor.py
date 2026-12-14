"""
PRO PHOTO — motor de mejora fotográfica (etapa 2)

Reglas de fidelidad:
- Solo ajustes fotográficos (luz, color, contraste, ruido, nitidez) sobre los píxeles originales.
- Nada generativo: no se inventan detalles, no se reconstruyen caras, no se cambia la forma de nada.
- Las caras se detectan solo para PROTEGERLAS y medir la luz sobre ellas: reciben menos
  claridad y nitidez, y su tono de piel queda fuera de los cambios de saturación y color de estilo.
- El enderezado y el recorte son opcionales y están apagados por defecto.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

cv2.setNumThreads(max(1, os.cpu_count() or 1))

MODELO_CARAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelos", "face_detection_yunet_2023mar.onnx")

# ----------------------------------------------------------------------------- utilidades


def srgb_a_lineal(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def lineal_a_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def luminancia(rgb_lin: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]).astype(np.float32)


def suave(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def filtro_guiado(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Filtro guiado (He et al.): suaviza respetando bordes, sin halos marcados."""
    k = (2 * r + 1, 2 * r + 1)
    mI = cv2.boxFilter(I, -1, k)
    mp = cv2.boxFilter(p, -1, k)
    cov = cv2.boxFilter(I * p, -1, k) - mI * mp
    var = cv2.boxFilter(I * I, -1, k) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)


def filtro_guiado_rapido(I: np.ndarray, p: np.ndarray, r: int, eps: float, escala: int) -> np.ndarray:
    """Versión rápida: calcula los coeficientes en baja resolución y los aplica en la completa."""
    if escala <= 1:
        return filtro_guiado(I, p, r, eps)
    h, w = I.shape[:2]
    sz = (max(1, w // escala), max(1, h // escala))
    Is = cv2.resize(I, sz, interpolation=cv2.INTER_AREA)
    ps = cv2.resize(p, sz, interpolation=cv2.INTER_AREA)
    rs = max(1, r // escala)
    k = (2 * rs + 1, 2 * rs + 1)
    mI = cv2.boxFilter(Is, -1, k)
    mp = cv2.boxFilter(ps, -1, k)
    cov = cv2.boxFilter(Is * ps, -1, k) - mI * mp
    var = cv2.boxFilter(Is * Is, -1, k) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    ma = cv2.resize(cv2.boxFilter(a, -1, k), (w, h), interpolation=cv2.INTER_LINEAR)
    mb = cv2.resize(cv2.boxFilter(b, -1, k), (w, h), interpolation=cv2.INTER_LINEAR)
    return ma * I + mb


def reducir(img: np.ndarray, lado: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(1.0, lado / max(h, w))
    if s >= 1.0:
        return img, 1.0
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


# ----------------------------------------------------------------------------- caras

_detector = None
import threading
_lock_caras = threading.Lock()


def detectar_caras(rgb8: np.ndarray) -> list[dict]:
    """Devuelve cajas de caras [x, y, w, h, confianza] en coordenadas de la imagen recibida."""
    global _detector
    if not os.path.exists(MODELO_CARAS):
        return []
    h, w = rgb8.shape[:2]
    peq, s = reducir(rgb8, 1280)
    bgr = cv2.cvtColor(peq, cv2.COLOR_RGB2BGR)
    with _lock_caras:  # el detector no se puede usar desde dos hilos a la vez
        if _detector is None:
            _detector = cv2.FaceDetectorYN.create(MODELO_CARAS, "", (bgr.shape[1], bgr.shape[0]), 0.75, 0.3, 50)
        _detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, res = _detector.detect(bgr)
    caras = []
    if res is not None:
        for f in res:
            x, y, cw, ch, conf = f[0] / s, f[1] / s, f[2] / s, f[3] / s, float(f[-1])
            if cw * ch < (w * h) * 0.0004:  # caras diminutas: no aportan
                continue
            caras.append({"x": float(x), "y": float(y), "w": float(cw), "h": float(ch), "confianza": round(conf, 2)})
    return caras


def mascara_caras(shape: tuple[int, int], caras: list[dict], ampliar: float = 1.35) -> np.ndarray:
    """Máscara suave de las caras (se dibuja en baja resolución y se amplía: es rápida)."""
    h, w = shape
    s = min(1.0, 512 / max(h, w))
    sh, sw = max(1, round(h * s)), max(1, round(w * s))
    m = np.zeros((sh, sw), np.float32)
    for c in caras:
        cx, cy = (c["x"] + c["w"] / 2) * s, (c["y"] + c["h"] / 2) * s
        ax, ay = c["w"] * s * ampliar / 2, c["h"] * s * ampliar / 1.7
        cv2.ellipse(m, (int(cx), int(cy)), (max(1, int(ax)), max(1, int(ay))), 0, 0, 360, 1.0, -1)
    if caras:
        k = max(3, int(min(c["w"] for c in caras) * s * 0.35) | 1)
        m = cv2.GaussianBlur(m, (k, k), 0)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) if s < 1 else m


# ----------------------------------------------------------------------------- análisis


@dataclass
class Analisis:
    ancho: int
    alto: int
    caras: list
    exposicion_ev: float
    luz_clave: float
    p_bajo: float
    p_alto: float
    recorte_altas: float
    recorte_bajas: float
    sombras_frac: float
    contraste_global: float
    ganancias_bb: list
    dominante: str
    croma_media: float
    ruido_sigma: float
    nitidez_actual: float
    neblina: float
    horizonte_grados: float
    encuadre_sugerido: list | None
    blandura: float
    diagnostico: list = field(default_factory=list)


def estimar_ruido(gris8: np.ndarray) -> float:
    """Método de Immerkær sobre un recorte central a resolución completa (escala 0-255)."""
    h, w = gris8.shape
    c = 1024
    y0, x0 = max(0, h // 2 - c // 2), max(0, w // 2 - c // 2)
    g = gris8[y0:y0 + c, x0:x0 + c].astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(g, -1, k)
    # descartar bordes fuertes (no son ruido)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    plano = np.hypot(gx, gy) < np.percentile(np.hypot(gx, gy), 60)
    vals = np.abs(conv[1:-1, 1:-1][plano[1:-1, 1:-1]])
    if vals.size < 100:
        return 0.0
    return float(math.sqrt(math.pi / 2) * vals.mean() / 6)


def canal_oscuro(rgb: np.ndarray, r: int) -> np.ndarray:
    m = rgb.min(axis=2)
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 2 * r + 1)))


def estimar_horizonte(gris8_peq: np.ndarray) -> float:
    bordes = cv2.Canny(gris8_peq, 60, 160)
    h, w = gris8_peq.shape
    lineas = cv2.HoughLinesP(bordes, 1, np.pi / 720, threshold=120, minLineLength=int(w * 0.4), maxLineGap=int(w * 0.02))
    if lineas is None:
        return 0.0
    angs, pesos = [], []
    for x1, y1, x2, y2 in lineas[:, 0]:
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if a > 90:
            a -= 180
        if a < -90:
            a += 180
        if abs(a) <= 5:
            angs.append(a)
            pesos.append(math.hypot(x2 - x1, y2 - y1))
    if len(angs) < 2 or (max(angs) - min(angs)) > 2.5:
        return 0.0
    orden = np.argsort(angs)
    angs, pesos = np.array(angs)[orden], np.array(pesos)[orden]
    acum = np.cumsum(pesos)
    med = float(angs[np.searchsorted(acum, acum[-1] / 2)])
    return round(med, 1) if abs(med) >= 0.3 else 0.0


def analizar(rgb: np.ndarray) -> Analisis:
    """rgb: float32 0-1 en sRGB, resolución completa."""
    h, w = rgb.shape[:2]
    rgb8 = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    peq, _ = reducir(rgb, 1024)
    lin = srgb_a_lineal(peq)
    Y = luminancia(lin)
    P = np.power(np.clip(Y, 0, 1), 1 / 2.2)  # luz perceptual 0-1

    caras = detectar_caras(rgb8)
    diag = []

    # --- luz: medición ponderada al centro o sobre las caras
    ph, pw = P.shape
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    peso = np.exp(-(((xx / pw - 0.5) ** 2) / 0.18 + ((yy / ph - 0.5) ** 2) / 0.18))
    if caras:
        mc = mascara_caras((h, w), caras, 0.8)
        mc = cv2.resize(mc, (pw, ph), interpolation=cv2.INTER_AREA)
        sel = mc > 0.5
        clave = float(np.median(P[sel])) if sel.sum() > 20 else float(np.average(P, weights=peso))
        objetivo = 0.60
        diag.append(f"{len(caras)} cara{'s' if len(caras) > 1 else ''} detectada{'s' if len(caras) > 1 else ''}: la luz se mide sobre la{'s' if len(caras) > 1 else ''} cara{'s' if len(caras) > 1 else ''} y quedan protegidas")
    else:
        clave = float(np.average(P, weights=peso) * 0.5 + np.median(P) * 0.5)
        objetivo = 0.47
    p_bajo, p20, p_med, p95, p_alto = np.percentile(P, [0.5, 20, 50, 95, 99.5]).tolist()
    recorte_altas = float((P > 0.985).mean())
    recorte_bajas = float((P < 0.015).mean())
    sombras_frac = float((P < 0.18).mean())

    # corregir solo si la luz está fuera de una franja razonable (respeta la intención de la foto)
    lo, hi = (0.60, 0.76) if caras else (0.40, 0.56)
    if clave < lo:
        objetivo = lo + (hi - lo) * 0.3
    elif clave > hi:
        objetivo = hi - (hi - lo) * 0.3
    else:
        objetivo = clave
    ev = math.log2(max(objetivo, 1e-3) ** 2.2 / max(clave, 1e-3) ** 2.2) * 0.9
    # si las altas luces ya están al límite, frenar las subidas (la recuperación local se encarga)
    if ev > 0 and p_alto > 0.93 and not caras:
        ev *= 0.6
    ev = float(np.clip(ev, -1.5, 2.2))
    if abs(ev) < 0.06:
        ev = 0.0
    if ev > 0.25:
        diag.append("La foto está subexpuesta")
    elif ev < -0.25:
        diag.append("La foto está sobreexpuesta")

    # --- balance de blancos: píxeles casi neutros de luz media
    lin_flat = lin.reshape(-1, 3)
    Yf = Y.reshape(-1)
    medios = (Yf > np.percentile(Yf, 10)) & (Yf < np.percentile(Yf, 97))
    cand = lin_flat[medios]
    if len(cand) > 500:
        s = cand.sum(axis=1, keepdims=True) + 1e-6
        crom = cand / s
        dist = np.abs(crom - 1 / 3).sum(axis=1)
        neutros = cand[dist <= np.percentile(dist, 25)]
        media = neutros.mean(axis=0) + 1e-6
        g = media[1] / media
        g = g / g.mean() * 1.0
        g = g / g[1]
    else:
        g = np.ones(3, np.float32)
    # magnitud de la dominante
    desvio = float(abs(math.log(g[0])) + abs(math.log(g[2])))
    fuerza = 0.45 if caras else 0.65
    # escenas cálidas a propósito (atardecer, luz de vela): respetarlas más
    if g[2] > 1.25 and p_med > 0.2:
        fuerza = 0.4
    gan = np.exp(np.log(np.clip(g, 0.6, 1.6)) * fuerza)
    gan = (gan / gan[1]).tolist()
    if desvio < 0.04:
        gan = [1.0, 1.0, 1.0]
        dominante = "ninguna"
    else:
        dominante = "cálida (amarilla/naranja)" if g[2] > g[0] else "fría (azulada)"
        if g[1] < min(g[0], g[2]) * 0.95:
            dominante = "verdosa" if dominante else dominante
        diag.append(f"Dominante de color {dominante}")

    # --- color
    lab = cv2.cvtColor(peq.astype(np.float32), cv2.COLOR_RGB2LAB)
    croma = np.hypot(lab[..., 1], lab[..., 2])
    croma_media = float(np.median(croma))
    if croma_media < 12:
        diag.append("Colores apagados")

    # --- ruido, nitidez, neblina
    gris = cv2.cvtColor(rgb8, cv2.COLOR_RGB2GRAY)
    sigma = estimar_ruido(gris)
    if sigma > 3.5:
        diag.append("Ruido visible")
    gp = cv2.cvtColor((peq * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    nit = float(cv2.Laplacian(gp, cv2.CV_32F).var())
    dc = canal_oscuro(peq, max(3, int(min(ph, pw) * 0.015)))
    neblina = float(np.clip((np.percentile(dc, 50) - 0.18) / 0.25, 0, 1)) * float(np.clip((0.75 - (p95 - p_bajo)) / 0.35, 0, 1))
    if neblina > 0.15:
        diag.append("Neblina o falta de contraste")
        if ev < 0:
            ev = round(ev * 0.3, 2)
            diag = [d for d in diag if d != "La foto está sobreexpuesta"]
    if recorte_altas > 0.01 or p_alto > 0.97:
        diag.append("Altas luces fuertes (cielo o ventanas)")
    if sombras_frac > 0.3:
        diag.append("Sombras profundas")

    # bordes blandos (movimiento o foco): relación laplaciano/gradiente en los bordes más fuertes
    gpf = gp.astype(np.float32) / 255
    gm = np.hypot(cv2.Sobel(gpf, cv2.CV_32F, 1, 0), cv2.Sobel(gpf, cv2.CV_32F, 0, 1))
    fuertes = gm > np.percentile(gm, 95)
    borde = float(np.median(np.abs(cv2.Laplacian(gpf, cv2.CV_32F)[fuertes])) / (np.median(gm[fuertes]) + 1e-6))
    blandura = float(np.clip((0.15 - borde) / 0.06, 0, 1))
    if blandura > 0.3:
        diag.append("Foto algo movida o fuera de foco (se puede activar la corrección de movimiento leve)")

    hor = estimar_horizonte(gp)
    if hor:
        diag.append(f"Horizonte torcido {hor:+.1f}°".replace(".", ","))

    # --- encuadre sugerido (solo sugerencia): regla de tercios sobre la cara principal
    sugerido = None
    if caras:
        c = max(caras, key=lambda c: c["w"] * c["h"])
        cx, cy = c["x"] + c["w"] / 2, c["y"] + c["h"] / 2
        cw_, ch_ = w * 0.9, h * 0.9
        x0 = float(np.clip(cx - cw_ / 2, 0, w - cw_))
        y0 = float(np.clip(cy - ch_ / 3, 0, h - ch_))
        sugerido = [round(x0), round(y0), round(cw_), round(ch_)]

    return Analisis(w, h, caras, round(ev, 2), round(clave, 3), round(p_bajo, 3), round(p_alto, 3),
                    round(recorte_altas, 4), round(recorte_bajas, 4), round(sombras_frac, 3), round(p95 - p_bajo, 3),
                    [round(x, 3) for x in gan], dominante, round(croma_media, 1), round(sigma, 2), round(nit, 1),
                    round(neblina, 2), hor, sugerido, round(blandura, 2), diag)


# ----------------------------------------------------------------------------- decisiones

ESTILOS = {
    "auto": "Automático",
    "natural": "Natural",
    "vibrante": "Vibrante",
    "cine": "Cinematográfico",
    "retrato": "Retrato",
    "producto": "Producto",
    "minimal": "Minimalista",
}

# multiplicadores y sumas por estilo sobre la decisión automática
_MOD = {
    "auto":     dict(),
    "natural":  dict(contraste=0.8, claridad=0.7, vibrance=0.7, saturacion=0.0, sel=0.6),
    "vibrante": dict(contraste=1.2, claridad=1.15, vibrance=1.6, saturacion=8, sel=1.4),
    "cine":     dict(contraste=1.25, claridad=1.0, vibrance=0.6, saturacion=-10, altas=1.3, sombras=1.1, grade=1.0, negros_suaves=1.0),
    "retrato":  dict(contraste=0.75, claridad=0.35, vibrance=0.6, saturacion=-3, sombras=1.15, nitidez=0.7, calido=4),
    "producto": dict(contraste=1.15, claridad=1.35, vibrance=0.9, saturacion=2, nitidez=1.35, bb_fuerza=1.3),
    "minimal":  dict(ev=0.25, contraste=0.6, claridad=0.5, vibrance=0.4, saturacion=-14, sombras=1.3, altas=1.2, negros_suaves=0.7),
}

INTENSIDAD_BASE = 65

# acabado profesional por estilo (0-1): luz de sujeto, viñeta, color de estudio, curva de película
_ACABADO = {"auto": 0.8, "natural": 0.55, "vibrante": 0.8, "cine": 1.0, "retrato": 0.9, "producto": 0.5, "minimal": 0.45}  # la intensidad por defecto equivale a la corrección recomendada


def decidir(a: Analisis, estilo: str = "auto", intensidad: int = INTENSIDAD_BASE) -> dict:
    """Convierte el análisis en parámetros concretos para ESTA foto."""
    m = _MOD.get(estilo, {})
    k = max(0.0, min(100, intensidad)) / INTENSIDAD_BASE
    ev = a.exposicion_ev
    # luz esperada después de la exposición (aprox.)
    alto_post = min(1.2, a.p_alto * (2 ** (ev / 2.2)))
    altas = -float(np.clip(a.recorte_altas * 900 + max(0, alto_post - 0.9) * 250, 0, 70))
    sombras = float(np.clip(a.sombras_frac * 110 + max(0, 0.12 - a.p_bajo) * 60, 0, 65))
    if a.caras:
        sombras = max(sombras, 15)
    contraste = float(np.clip((0.82 - a.contraste_global) * 70 + 8, -5, 30))
    claridad = float(np.clip(18 + a.neblina * 25 - (12 if a.caras else 0), 0, 40))
    deneblina = float(np.clip(a.neblina * 70, 0, 50))
    vibrance = float(np.clip(10 + (16 - a.croma_media) * 1.8, 0, 40))
    # el ruido crece con la exposición que se sube: se mide "después"
    sigma_post = a.ruido_sigma * (2 ** (max(ev, 0) / 2.2))
    nr = float(np.clip((sigma_post - 2.0) * 9, 0, 80))
    claridad = max(0.0, claridad - nr * 0.2)
    nitidez = float(np.clip(32 - nr * 0.25 - (8 if a.caras else 0), 8, 45))
    sel = float(np.clip(12 + (14 - a.croma_media), 0, 25))
    bajo_post = a.p_bajo * (2 ** (ev / 2.2))
    negros = float(np.clip((bajo_post - 0.02) / 0.15 * 100, 0, 50 if a.caras else 70))
    blancos = float(np.clip((0.97 - alto_post) / 0.15 * 100, 0, 70))
    contraste -= negros * 0.12
    if a.caras:  # en retratos, contraste más amable con la piel
        contraste *= 0.7
        vibrance *= 0.8
    if ev > 0.8:  # si ya se sube mucho la luz, no sumar más aclarado por otras vías
        sombras *= 0.6
        blancos *= 0.4

    p = {
        "exposicion": (ev + m.get("ev", 0)) * k,
        "altas": altas * m.get("altas", 1) * k,
        "sombras": sombras * m.get("sombras", 1) * k,
        "contraste": contraste * m.get("contraste", 1) * k,
        "claridad": claridad * m.get("claridad", 1) * k,
        "deneblina": deneblina * k,
        "negros": negros * min(k, 1.4),
        "blancos": blancos * min(k, 1.4),
        "vibrance": vibrance * m.get("vibrance", 1) * k,
        "saturacion": m.get("saturacion", 0) * k,
        "sel_cielo_verde": sel * m.get("sel", 1) * k,
        "ruido": nr * min(k, 1.3),
        "nitidez": nitidez * m.get("nitidez", 1) * k,
        "bb_fuerza": min(1.0, m.get("bb_fuerza", 1) * min(k, 1.3)),
        "calido": m.get("calido", 0) * k,
        "grade": m.get("grade", 0) * k,
        "negros_suaves": m.get("negros_suaves", 0) * k,
        "movimiento": 0.0,
        "acabado": _ACABADO.get(estilo, 0.8) * 100 * min(k, 1.3),
        "enderezar": False,
        "recortar": False,
    }
    return p


# ----------------------------------------------------------------------------- procesamiento


def _deneblinar(rgb: np.ndarray, fuerza: float) -> np.ndarray:
    """Canal oscuro (He et al. 2009): quita velo atmosférico. Solo resta luz difusa; no inventa detalle."""
    if fuerza <= 0.01:
        return rgb
    peq, s = reducir(rgb, 900)
    r = max(3, int(min(peq.shape[:2]) * 0.02))
    dc = canal_oscuro(peq, r)
    n = max(1, int(dc.size * 0.001))
    idx = np.argpartition(dc.ravel(), -n)[-n:]
    A = np.clip(peq.reshape(-1, 3)[idx].mean(axis=0), 0.6, 1.0)
    t = 1 - 0.85 * fuerza * canal_oscuro(peq / A, r)
    gris = cv2.cvtColor(peq, cv2.COLOR_RGB2GRAY)
    t = filtro_guiado(gris, t.astype(np.float32), r * 2, 1e-3)
    t = cv2.resize(t, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    t = np.clip(t, 0.45, 1)[..., None]
    return np.clip((rgb - A) / t + A, 0, 1).astype(np.float32)


def _curva_contraste(x: np.ndarray, c: float, pivote: float = 0.45) -> np.ndarray:
    """Curva en S monotónica alrededor del pivote."""
    if abs(c) < 1e-3:
        return x
    c = float(np.clip(c, -0.6, 0.6))
    t = np.clip(x, 0, 1)
    d = t - pivote
    span = np.where(d >= 0, 1 - pivote, pivote)
    u = d / span
    return pivote + span * (u + c * u * (1 - np.abs(u)))


def procesar(rgb: np.ndarray, p: dict, a: Analisis) -> np.ndarray:
    """rgb: float32 0-1 sRGB. Devuelve float32 0-1 sRGB, misma resolución (salvo enderezar/recortar)."""
    h, w = rgb.shape[:2]
    caras = mascara_caras((h, w), a.caras) if a.caras else None
    no_cara = 1.0 - caras if caras is not None else 1.0

    # 1) neblina (en sRGB, antes de linealizar)
    img = _deneblinar(rgb.astype(np.float32), p["deneblina"] / 100)

    # 2) balance de blancos y exposición (en luz lineal: como en la cámara)
    lin = srgb_a_lineal(img)
    gan = np.exp(np.log(np.array(a.ganancias_bb, np.float32)) * p["bb_fuerza"])
    if p.get("calido"):
        gan = gan * np.array([1 + p["calido"] / 400, 1, 1 - p["calido"] / 400], np.float32)
    lin *= gan * (2 ** p["exposicion"])

    # 3) mapeo tonal local: base (iluminación) + detalle (textura)
    Y = luminancia(lin) + 1e-5
    L = np.log2(Y).astype(np.float32)
    r = max(4, int(max(h, w) / 40))
    escala = max(1, int(max(h, w) / 1200))
    base = filtro_guiado_rapido(L, L, r, 0.25, escala)
    detalle = L - base
    pb = np.clip(np.power(np.clip(2 ** base, 0, 4), 1 / 2.2), 0, 1.6)  # brillo perceptual de la base
    sombras = p["sombras"] / 100 * 1.6  # en pasos (stops)
    altas = -p["altas"] / 100 * 1.6
    prot = (1 - 0.6 * caras) if caras is not None else 1.0  # la luz de la cara la decide la exposición
    base = base + sombras * (1 - suave(0.05, 0.55, pb)) * suave(0.0, 0.12, pb + 0.04) * prot
    base = base - altas * suave(0.45, 1.05, pb) * prot
    clar = p["claridad"] / 100
    fac_det = 1 + clar * (0.3 + 0.7 * no_cara) if caras is not None else 1 + clar
    detalle = detalle * fac_det
    Y2 = 2 ** (base + detalle)
    lin *= np.clip(Y2 / Y, 0.05, 20)[..., None]

    # 4) hombro suave: las altas luces se acercan al blanco sin recortarse de golpe
    Yl = luminancia(lin) + 1e-6
    rod = 0.82
    Ys = np.where(Yl < rod, Yl, rod + (1 - rod) * (1 - np.exp(-(Yl - rod) / (1 - rod))))
    lin *= (Ys / Yl)[..., None]
    mx = lin.max(axis=2, keepdims=True)
    sobre = np.clip(mx - 1, 0, None)
    lin = lin + sobre * 0.6 * (1 - lin / np.maximum(mx, 1e-6))  # desatura hacia blanco lo que se pasa
    lin = np.clip(lin, 0, 1)

    # 5) a sRGB y curva global (contraste) sobre la luz, sin mover el color
    srgb = lineal_a_srgb(lin)
    lab = cv2.cvtColor(srgb, cv2.COLOR_RGB2LAB)
    Lc = lab[..., 0] / 100
    sb, sw = min(1, p.get("negros", 0) / 100), min(1, p.get("blancos", 0) / 100)
    if sb or sw:
        muestra = cv2.resize(Lc, (min(Lc.shape[1], 800), min(Lc.shape[0], 600)), interpolation=cv2.INTER_AREA)
        lo, hi = np.percentile(muestra, [0.2, 99.8])
        lo_t = lo * sb * 0.92
        hi_t = hi + (1 - hi) * (1 - sw)
        if hi_t - lo_t > 0.2:
            Lc = np.clip((Lc - lo_t) / (hi_t - lo_t), 0, 1.0)
    Lc2 = _curva_contraste(Lc, p["contraste"] / 100 * 0.9)
    if p.get("negros_suaves"):
        Lc2 = Lc2 * (1 - 0.05 * p["negros_suaves"]) + 0.05 * p["negros_suaves"]
    lab[..., 0] = np.clip(Lc2, 0, 1) * 100

    # 6) color: vibrance, saturación, selectiva, gradación de estilo — con la piel protegida
    A_, B_ = lab[..., 1], lab[..., 2]
    C = np.hypot(A_, B_) + 1e-6
    hue = np.degrees(np.arctan2(B_, A_)) % 360
    piel = suave(10, 25, hue) * (1 - suave(65, 85, hue)) * suave(5, 12, C) * (1 - suave(45, 60, C))
    if caras is not None:
        piel = np.maximum(piel * 0.5, caras * piel) + caras * 0.85
        piel = np.clip(piel, 0, 1)
    else:
        piel = piel * 0.5
    libre = 1 - piel
    vib = p["vibrance"] / 100
    fac = 1 + vib * (1 - np.clip(C / 60, 0, 1)) * (0.15 + 0.85 * libre)
    fac *= 1 + p["saturacion"] / 100 * (0.3 + 0.7 * libre)
    sel = p["sel_cielo_verde"] / 100
    if sel:
        cielo = suave(210, 235, hue) * (1 - suave(275, 300, hue))
        verde = suave(100, 120, hue) * (1 - suave(170, 190, hue))
        fac *= 1 + sel * 0.8 * (cielo + verde) * libre * (1 - np.clip(C / 55, 0, 1))
    C2 = np.clip(C * fac, 0, 128)
    A_ *= C2 / C
    B_ *= C2 / C
    if p.get("grade"):
        g = p["grade"] * libre
        lum = lab[..., 0] / 100
        sh = 1 - suave(0.15, 0.5, lum)
        hi = suave(0.55, 0.95, lum)
        A_ += g * (-4 * sh + 2 * hi)
        B_ += g * (-6 * sh + 6 * hi)
    lab[..., 1], lab[..., 2] = A_, B_

    # 6b) acabado profesional (como un retocador en Photoshop, sin tocar a las personas)
    ac = p.get("acabado", 0) / 100
    if ac > 0.01:
        lab = _acabado(lab, a, ac, caras)

    # 7) ruido: croma siempre suave, luz solo si hace falta (conserva textura)
    nr = p["ruido"] / 100
    if nr > 0.02:
        sc = max(1.0, max(h, w) / 2000)
        for i in (1, 2):
            lab[..., i] = cv2.bilateralFilter(np.ascontiguousarray(lab[..., i]), 0, 6 + 10 * nr, 2 + 3 * nr * sc)
        L8 = np.clip(lab[..., 0] * 2.55, 0, 255).astype(np.uint8)
        hh = 3 + 18 * nr
        Ld = cv2.fastNlMeansDenoising(L8, None, hh, 5, 13).astype(np.float32) / 2.55
        mezcla = 0.35 + 0.6 * nr
        lab[..., 0] = lab[..., 0] * (1 - mezcla) + Ld * mezcla

    # 7b) movimiento leve: deconvolución (deshace el corrimiento; no inventa detalle)
    mov = p.get("movimiento", 0) / 100
    if mov > 0.01:
        sig = (0.8 + 0.7 * mov) * max(1.0, max(h, w) / 1024)
        Lv = np.clip(lab[..., 0] / 100, 1e-4, 1).astype(np.float32)
        Ld = _deconvolucion(Lv, sig, 10)
        m = (1 - 0.65 * caras) if caras is not None else 1.0  # las caras reciben poco
        lab[..., 0] = np.clip(Lv + (Ld - Lv) * m * (0.6 + 0.4 * mov), 0, 1) * 100

    # 8) nitidez: solo en bordes reales, más suave en caras
    amt = p["nitidez"] / 100 * (0.5 if mov > 0.01 else 1.0)
    if amt > 0.01:
        Lv = lab[..., 0]
        sg = max(0.8, max(h, w) / 3000)
        blur = cv2.GaussianBlur(Lv, (0, 0), sg)
        hp = Lv - blur
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
        borde = suave(1.0, 4.0 + p["ruido"] / 25, np.hypot(gx, gy))
        if caras is not None:
            borde = borde * (0.45 + 0.55 * no_cara)
        lab[..., 0] = np.clip(Lv + hp * amt * 1.6 * borde, 0, 100)

    out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)

    # 9) geometría opcional
    if p.get("enderezar") and a.horizonte_grados:
        out = enderezar(out, a.horizonte_grados)
    elif p.get("recortar") and a.encuadre_sugerido:
        x, y, cw, ch = a.encuadre_sugerido
        out = out[y:y + ch, x:x + cw]
    return out.astype(np.float32)


def _mascara_sujeto(h: int, w: int, a: Analisis, L: np.ndarray | None = None) -> np.ndarray:
    """Zona del sujeto: alrededor de las caras y su cuerpo; si no hay caras, el centro de la foto."""
    sc = min(1.0, 400 / max(h, w))
    sh, sw = max(2, round(h * sc)), max(2, round(w * sc))
    m = np.zeros((sh, sw), np.float32)
    if a.caras:
        for c in a.caras:
            cx, cy = (c["x"] + c["w"] / 2) * sc, (c["y"] + c["h"] * 1.6) * sc
            cv2.ellipse(m, (int(cx), int(cy)), (int(c["w"] * 2.0 * sc) + 1, int(c["h"] * 3.2 * sc) + 1), 0, 0, 360, 1.0, -1)
    else:
        cx, cy = sw / 2, sh * 0.52
        if L is not None:
            g = cv2.resize(L, (sw, sh), interpolation=cv2.INTER_AREA)
            gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
            gm = cv2.GaussianBlur(gm, (0, 0), max(sw, sh) * 0.06)
            yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
            gm *= np.exp(-(((xx / sw - 0.5) ** 2) + ((yy / sh - 0.5) ** 2)) / 0.12)
            peso = gm ** 2
            cx, cy = float((peso * xx).sum() / peso.sum()), float((peso * yy).sum() / peso.sum())
            cx, cy = 0.5 * cx + 0.5 * sw / 2, 0.6 * cy + 0.4 * sh * 0.52
        cv2.ellipse(m, (int(cx), int(cy)), (int(sw * 0.36), int(sh * 0.40)), 0, 0, 360, 1.0, -1)
    k = int(max(sh, sw) * 0.25) | 1
    m = cv2.GaussianBlur(m, (k, k), 0)
    m = m / max(1e-6, float(m.max()))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


def _acabado(lab: np.ndarray, a: Analisis, ac: float, caras) -> np.ndarray:
    h, w = lab.shape[:2]
    L, A_, B_ = lab[..., 0], lab[..., 1], lab[..., 2]
    S = _mascara_sujeto(h, w, a, L)
    # viñeta suave (distancia elíptica al centro)
    yy = (np.arange(h, dtype=np.float32) / h - 0.5)[:, None] * 2
    xx = (np.arange(w, dtype=np.float32) / w - 0.5)[None, :] * 2
    r = np.sqrt(xx * xx + yy * yy) / 1.414
    V = suave(0.45, 1.0, r) * (1 - S * 0.7)
    if caras is not None:  # sobre las caras la luz queda pareja: nada de degradados que cambien su modelado
        V = V * (1 - caras)
        S = np.maximum(S, caras)
    # 1) luz de sujeto y bordes más bajos (esquivar y quemar)
    L = L * (1 - 0.30 * ac * V) + ac * 7.0 * S * (1 - L / 100)
    # 2) textura de tonos medios (contraste local fino) fuera de la piel
    det = L - cv2.GaussianBlur(L, (0, 0), max(2.0, max(h, w) / 300))
    nocara = (1 - caras) if caras is not None else 1.0
    L = L + 0.35 * ac * det * nocara
    # 3) curva de película: negros densos, luces que caen suave
    t0 = np.clip(L / 100, 0, 1)
    t = _curva_contraste(t0, 0.24 * ac, 0.42)
    if caras is not None:
        t = t0 + (t - t0) * (1 - 0.7 * caras)
    t = t + 0.04 * ac * suave(0.8, 1.0, t) * (0.9 - t)   # hombro: luces sin quemar
    L = np.clip(t * 100, 0, 100)
    # 4) color de estudio: armonía por gamas, la piel no se toca
    C = np.hypot(A_, B_) + 1e-6
    hue = np.degrees(np.arctan2(B_, A_)) % 360
    piel = suave(10, 25, hue) * (1 - suave(65, 85, hue))
    if caras is not None:
        piel = np.clip(piel + caras, 0, 1)
    libre = 1 - piel
    azul = suave(200, 230, hue) * (1 - suave(300, 320, hue))
    verde = suave(95, 115, hue) * (1 - suave(175, 195, hue))
    rojo = (1 - suave(8, 20, hue)) + suave(340, 352, hue)
    intenso = suave(35, 70, C)
    fac = 1 - ac * libre * (0.28 * azul * intenso + 0.15 * verde + 0.08 * rojo * intenso)
    L = L - ac * libre * (9 * azul * intenso + 4 * verde)          # azules y verdes más profundos
    fac = fac * (1 - 0.22 * ac * (1 - S) * libre)                    # el fondo cede color al sujeto
    A_ = A_ * fac
    B_ = B_ * fac
    # tono de estudio: sombras apenas frías, luces apenas cálidas (fuera de la piel)
    lum = np.clip(L / 100, 0, 1)
    A_ = A_ + ac * libre * (-1.2 * (1 - suave(0.1, 0.45, lum)))
    B_ = B_ + ac * libre * (-2.5 * (1 - suave(0.1, 0.45, lum)) + 2.0 * suave(0.6, 0.95, lum))
    lab[..., 0], lab[..., 1], lab[..., 2] = L, A_, B_
    return lab


def _deconvolucion(L: np.ndarray, sigma: float, iteraciones: int) -> np.ndarray:
    """Richardson-Lucy con PSF gaussiana + freno de halos (no sale del rango local original)."""
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), sigma)
    est = L.copy()
    for _ in range(iteraciones):
        rel = L / np.maximum(blur(est), 1e-4)
        est = np.clip(est * blur(rel), 0, 1.2)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    lo = cv2.erode(L, k) - 0.03
    hi = cv2.dilate(L, k) + 0.03
    return np.clip(est, lo, hi).astype(np.float32)


def enderezar(img: np.ndarray, grados: float) -> np.ndarray:
    """Rota para nivelar el horizonte y recorta lo justo para que no queden bordes vacíos."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), grados, 1.0)
    rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    t = math.radians(abs(grados))
    # mayor rectángulo con la misma proporción dentro de la imagen rotada
    s = 1 / (math.cos(t) + max(w / h, h / w) * math.sin(t))
    nw, nh = int(w * s), int(h * s)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    return rot[y0:y0 + nh, x0:x0 + nw]


# ----------------------------------------------------------------------------- informe

def informe(p: dict, a: Analisis) -> list[tuple[str, str]]:
    """Lista de ajustes realmente aplicados, con sus valores."""
    def s(v, d=0):
        v = round(v, d)
        if v == 0:
            return None
        txt = f"{abs(v):.{d}f}".replace(".", ",")
        return ("+" if v > 0 else "−") + txt
    filas = []
    e = s(p["exposicion"], 2)
    if e:
        filas.append(("Exposición", e + " EV"))
    g = np.exp(np.log(np.array(a.ganancias_bb)) * p["bb_fuerza"])
    temp = round(math.log(g[2] / g[0]) * -60 + p.get("calido", 0))
    tinte = round(math.log(g[1] / math.sqrt(g[0] * g[2])) * -80)
    for nombre, v in (("Temperatura", temp), ("Matiz", tinte)):
        if v:
            filas.append((nombre, s(v)))
    for clave, nombre in (("altas", "Altas luces"), ("sombras", "Sombras"), ("blancos", "Blancos"), ("contraste", "Contraste"),
                          ("claridad", "Claridad (contraste local)"), ("deneblina", "Quitar neblina"),
                          ("vibrance", "Vibrance"), ("saturacion", "Saturación"), ("sel_cielo_verde", "Saturación selectiva (cielos y verdes)")):
        v = s(p[clave])
        if v:
            filas.append((nombre, v))
    if round(p.get("negros", 0)):
        filas.insert(next((i for i, f in enumerate(filas) if f[0] == "Contraste"), len(filas)), ("Negros", "−" + str(round(p["negros"]))))
    if round(p.get("acabado", 0)):
        filas.append(("Acabado profesional", f"{round(p['acabado'])} %"))
    if p.get("grade"):
        filas.append(("Gradación de color", f"{round(p['grade'] * 100)} %"))
    if round(p["ruido"]):
        filas.append(("Reducción de ruido", str(round(p["ruido"]))))
    if round(p.get("movimiento", 0)):
        filas.append(("Corrección de movimiento leve", str(round(p["movimiento"]))))
    if round(p["nitidez"]):
        filas.append(("Nitidez", "+" + str(round(p["nitidez"]))))
    if p.get("enderezar") and a.horizonte_grados:
        filas.append(("Enderezado", f"{-a.horizonte_grados:+.1f}°".replace(".", ",")))
    if a.caras:
        filas.append(("Caras protegidas", str(len(a.caras))))
    return filas


def mejorar(rgb: np.ndarray, estilo: str = "auto", intensidad: int = INTENSIDAD_BASE, enderezar_h: bool = False,
            recortar: bool = False, ajustes_manuales: dict | None = None, corregir_movimiento: bool = False):
    """Atajo: analiza, decide y procesa. Devuelve (imagen, análisis, parámetros, informe)."""
    a = analizar(rgb)
    p = decidir(a, estilo, intensidad)
    p["enderezar"] = enderezar_h
    p["recortar"] = recortar
    if corregir_movimiento:  # opcional: fuerza según lo blanda que esté la foto
        p["movimiento"] = round(30 + 60 * a.blandura)
    for k_, v in (ajustes_manuales or {}).items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        if k_ == "temperatura":
            p["calido"] = p.get("calido", 0) + v
        elif k_ in p:
            p[k_] = p[k_] + v
    for k_ in ("negros", "blancos", "deneblina", "ruido", "nitidez"):
        p[k_] = max(0.0, p[k_])
    out = procesar(rgb, p, a)
    return out, a, p, informe(p, a)
