"""
Mejora fotos desde la consola o arrastrándolas sobre MEJORAR.bat.

Uso:
  python mejorar.py foto1.jpg foto2.jpg carpeta/ [--estilo auto] [--intensidad 65] [--formato JPG] [--calidad 95]
Sin --estilo, pregunta el estilo y la intensidad.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import archivos  # noqa: E402
import motor  # noqa: E402

CARPETA_SALIDA = "PRO PHOTO resultados"


def juntar_fotos(rutas: list[str]) -> list[str]:
    fotos = []
    for r in rutas:
        r = r.strip().strip('"')
        if os.path.isdir(r):
            for n in sorted(os.listdir(r)):
                if n.lower().endswith(archivos.FORMATOS_ENTRADA):
                    fotos.append(os.path.join(r, n))
        elif r.lower().endswith(archivos.FORMATOS_ENTRADA) and os.path.isfile(r):
            fotos.append(r)
    return fotos


def comparativa(antes: np.ndarray, despues: np.ndarray, ruta: str) -> None:
    alto = 900
    def red(a):
        h, w = a.shape[:2]
        return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((round(w * alto / h), alto), Image.LANCZOS)
    A, B = red(antes), red(despues)
    hoja = Image.new("RGB", (A.width + B.width + 12, alto + 50), (8, 9, 10))
    hoja.paste(A, (0, 50))
    hoja.paste(B, (A.width + 12, 50))
    d = ImageDraw.Draw(hoja)
    try:
        f = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        f = ImageFont.load_default()
    d.text((12, 12), "Antes", fill=(208, 214, 224), font=f)
    d.text((A.width + 24, 12), "Después", fill=(228, 242, 34), font=f)
    hoja.save(ruta, quality=90)


def preguntar() -> tuple[str, int, bool]:
    claves = list(motor.ESTILOS)
    print("\nEstilos:")
    for i, k in enumerate(claves, 1):
        print(f"  {i}. {motor.ESTILOS[k]}")
    r = input("Elegí un número (Enter = Automático): ").strip()
    estilo = claves[int(r) - 1] if r.isdigit() and 1 <= int(r) <= len(claves) else "auto"
    r = input(f"Intensidad de 0 a 100 (Enter = {motor.INTENSIDAD_BASE}): ").strip()
    intensidad = int(r) if r.isdigit() and 0 <= int(r) <= 100 else motor.INTENSIDAD_BASE
    r = input("¿Corregir movimiento leve (fotos algo movidas)? s/N: ").strip().lower()
    return estilo, intensidad, r in ("s", "si", "sí")


def main() -> int:
    ap = argparse.ArgumentParser(description="PRO PHOTO: mejora fotos sin IA generativa")
    ap.add_argument("rutas", nargs="*")
    ap.add_argument("--estilo", choices=list(motor.ESTILOS))
    ap.add_argument("--intensidad", type=int)
    ap.add_argument("--formato", default="JPG", choices=["JPG", "PNG", "WEBP"])
    ap.add_argument("--calidad", type=int, default=95)
    ap.add_argument("--enderezar", action="store_true", help="nivelar el horizonte si está torcido")
    ap.add_argument("--movimiento", action="store_true", help="corregir movimiento leve (foto algo movida)")
    ap.add_argument("--sin-comparativa", action="store_true")
    ap.add_argument("--carpeta-por-defecto", default="")
    args = ap.parse_args()

    rutas = args.rutas or ([args.carpeta_por_defecto] if args.carpeta_por_defecto else [])
    fotos = juntar_fotos(rutas)
    if not fotos:
        print("\nNo encontré fotos (JPG, PNG, WEBP o TIFF).")
        print("Arrastrá fotos o una carpeta sobre MEJORAR.bat, o poné las fotos en la carpeta 'fotos' y abrí MEJORAR.bat.")
        return 1

    estilo, intensidad, movimiento = args.estilo, args.intensidad, args.movimiento
    if estilo is None:
        estilo, i2, m2 = preguntar()
        intensidad = intensidad if intensidad is not None else i2
        movimiento = movimiento or m2
    intensidad = motor.INTENSIDAD_BASE if intensidad is None else intensidad

    salida = os.path.join(os.path.dirname(os.path.abspath(fotos[0])), CARPETA_SALIDA)
    os.makedirs(salida, exist_ok=True)
    print(f"\n{len(fotos)} foto(s) · estilo {motor.ESTILOS[estilo]} · intensidad {intensidad} %")
    print(f"Resultados en: {salida}\n")

    registro = []
    t0 = time.time()
    for n, ruta in enumerate(fotos, 1):
        nombre = os.path.splitext(os.path.basename(ruta))[0]
        print(f"[{n}/{len(fotos)}] {os.path.basename(ruta)} … ", end="", flush=True)
        try:
            t = time.time()
            rgb, meta = archivos.leer(ruta)
            out, a, p, inf = motor.mejorar(rgb, estilo, intensidad, enderezar_h=args.enderezar, corregir_movimiento=movimiento)
            destino = archivos.guardar(out, os.path.join(salida, nombre + "_pro"), args.formato, args.calidad, meta)
            if not args.sin_comparativa:
                comparativa(rgb, out, os.path.join(salida, nombre + "_antes_despues.jpg"))
            print(f"listo en {time.time() - t:.1f} s")
            for d in a.diagnostico:
                print(f"      · {d}")
            print("      " + " · ".join(f"{k} {v}" for k, v in inf))
            registro.append({"foto": os.path.basename(ruta), "resultado": os.path.basename(destino),
                             "resolucion": f"{out.shape[1]} × {out.shape[0]}", "diagnostico": a.diagnostico,
                             "ajustes": dict(inf)})
        except Exception as e:  # una foto rota no frena el lote
            print(f"no se pudo procesar ({e})")
            registro.append({"foto": os.path.basename(ruta), "error": str(e)})

    with open(os.path.join(salida, "informe.txt"), "a", encoding="utf-8") as f:
        f.write(f"\n=== {time.strftime('%d/%m/%Y %H:%M')} · estilo {motor.ESTILOS[estilo]} · intensidad {intensidad} % ===\n")
        for r in registro:
            f.write(f"\n{r['foto']}\n")
            if "error" in r:
                f.write(f"  Error: {r['error']}\n")
                continue
            f.write(f"  Resultado: {r['resultado']} ({r['resolucion']})\n")
            for d in r["diagnostico"]:
                f.write(f"  Diagnóstico: {d}\n")
            for k, v in r["ajustes"].items():
                f.write(f"  {k}: {v}\n")
    with open(os.path.join(salida, "informe.json"), "w", encoding="utf-8") as f:
        json.dump(registro, f, ensure_ascii=False, indent=1)
    print(f"\nTerminado en {time.time() - t0:.0f} s. Tus originales quedaron intactos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
