[README.md](https://github.com/user-attachments/files/36331749/README.md)
# PRO PHOTO

PRO PHOTO mejora fotos automáticamente hasta dejarlas con acabado profesional y lo hace todo en tu computadora. No usa IA generativa y no modifica a las personas.

Analiza cada foto y decide sus propias correcciones: luz, color, contraste, ruido y nitidez. Se maneja desde una app web local con comparador de antes y después, estilos, ajustes manuales, lote y collages.

## Fidelidad 100 %

- Solo hace ajustes fotográficos sobre los píxeles que ya existen. No inventa, no reconstruye y no regenera nada.
- No cambia caras, rasgos, expresiones, cuerpos, poses, ropa, textos ni el fondo.
- No aplica filtros de belleza: no suaviza la piel, no blanquea dientes y no agranda ojos.
- Detecta las caras con YuNet, de OpenCV, **solo para protegerlas**. Con eso mide la luz sobre ellas, les deja una iluminación pareja y las saca de los cambios de color y de nitidez.
- Enderezar y corregir el movimiento son opciones que vienen apagadas.
- Los originales nunca se sobrescriben.

En las pruebas, la estructura de las caras quedó entre 96 % y 99,5 % igual después del procesamiento.

## Qué hace el motor

| Área | Ajustes |
|---|---|
| Luz | Exposición según la cara o el centro, altas luces, sombras, blancos y negros, mapeo tonal local sin halos |
| Color | Balance de blancos que respeta los atardeceres, vibrance, saturación selectiva (cielos y verdes), piel protegida |
| Claridad | Contraste local, quitar neblina con el canal oscuro |
| Limpieza | Reducción de ruido según el ruido real, nitidez solo en los bordes |
| Acabado profesional | Luz de sujeto, viñeta suave, curva de película, color de estudio, fondo que cede protagonismo |
| Opcional | Corrección de movimiento leve (deconvolución), enderezar el horizonte |

Estilos: **Automático, Natural, Vibrante, Cinematográfico, Retrato, Producto, Minimalista**, con intensidad de 0 a 100 %.

Cada foto trae un informe con el diagnóstico y los valores que se aplicaron de verdad, por ejemplo `Exposición +0,47 EV · Sombras +18 · Caras protegidas 3`.

## Instalación en Windows

1. Descargá el repositorio con **Code → Download ZIP** y descomprimilo.
2. Doble clic en `instalar.bat`. Solo hace falta la primera vez.
   - Si no tenés Python, lo instala con winget. Después cerrá la ventana y volvé a abrir `instalar.bat`.
   - Si Windows muestra un aviso, tocá "Más información" y después "Ejecutar de todas formas".
3. Esperá el mensaje "Todo listo".

Necesitás Windows 10 u 11 con Python 3.11 a 3.14. Anda con CPU, sin placa de video dedicada.

## Uso

**App completa:** doble clic en `ABRIR_PRO_PHOTO.bat`. Se abre en el navegador, en http://127.0.0.1:8765. Dejá la ventana negra abierta mientras la usás, porque ahí corre el motor.

- **Editar:** arrastrás fotos, elegís estilo e intensidad, comparás, hacés ajustes manuales, deshacés y ves el historial.
- **Lote:** procesa todas las fotos y las descarga.
- **Collage:** formatos de historia, vertical, cuadrado, horizontal o medidas a elección.
- **Exportar:** JPG, PNG o WEBP en la resolución original. Los archivos van a la carpeta de Descargas.

**Uso rápido:** arrastrá fotos o una carpeta sobre `MEJORAR.bat`. Los resultados quedan en `PRO PHOTO resultados`, junto a las fotos, con una comparación y un `informe.txt`.

**Por consola:**

```
.venv\Scripts\python motor\mejorar.py foto.jpg --estilo cine --intensidad 80 --formato PNG --enderezar --movimiento
```

## Estructura

```
app/index.html          Interfaz web (editar, lote, collage, exportar)
motor/motor.py          Análisis y correcciones fotográficas
motor/archivos.py       Lectura y escritura (orientación EXIF, perfil de color, nunca sobrescribe)
motor/servidor.py       Servidor local FastAPI (127.0.0.1:8765)
motor/mejorar.py        Uso por consola y arrastrando fotos
motor/modelos/          Detector de caras YuNet (solo para protegerlas)
instalar.bat            Instalación
ABRIR_PRO_PHOTO.bat     Abre la app
MEJORAR.bat             Procesa fotos arrastradas
```

## API local

| Método | Ruta | Uso |
|---|---|---|
| GET | `/api/estado` | Estado del motor y estilos disponibles |
| POST | `/api/analizar` | Diagnóstico y parámetros de una foto |
| POST | `/api/procesar` | Foto mejorada. El informe viaja en el encabezado `X-Informe` |

Campos de `/api/procesar`: `foto`, `estilo`, `intensidad`, `formato`, `calidad`, `enderezar`, `movimiento`, `manuales` (JSON con ajustes) y `vista_previa` (lado máximo en px).

## Privacidad

Todo se procesa en tu PC. Las fotos no se envían a ningún servicio externo.

## Tecnología

Python · OpenCV · NumPy · Pillow · FastAPI · Uvicorn

## Próximo paso

Etapa 5: instalador de un clic para Windows y publicación.
