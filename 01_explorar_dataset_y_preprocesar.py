"""
================================================================================
UNIVERSIDAD POLITÉCNICA METROPOLITANA DE HIDALGO (UPMH)
Maestría en Inteligencia Artificial — Sistemas de Visión Artificial
Proyecto: Reconocimiento automático de placas vehiculares mediante técnicas de
          Visión Artificial y procesamiento de imágenes
Dataset: Car License Plate Detection (images/ y annotations/)
================================================================================
PASO 01 — EXPLORACIÓN DEL DATASET Y PREPROCESAMIENTO:
1. Audita imágenes en 'images/' y anotaciones XML en 'annotations/'.
2. Calcula estadísticas de resolución y dimensiones/relación de aspecto de 'bndbox'.
3. Genera una vista comparativa de:
   - Espacios de color (BGR->RGB, HSV, LAB)
   - Ecualización de histograma (global vs CLAHE)
   - Filtros espaciales: paso bajo, paso banda (DoG) y pasa alto
================================================================================
"""
import csv
import os
import xml.etree.ElementTree as ET
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CARPETA_IMAGES = os.path.join(BASE_DIR, "images")
CARPETA_ANNOTATIONS = os.path.join(BASE_DIR, "annotations")
CARPETA_SALIDA = os.path.join(BASE_DIR, "salidas_paso01")

EXTENSIONES_IMG = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def parsear_anotacion_xml(
    ruta_xml: str,
) -> tuple[str | None, list[tuple[int, int, int, int]]]:
    tree = ET.parse(ruta_xml)
    root = tree.getroot()

    filename_el = root.find("filename")
    filename = (
        filename_el.text.strip()
        if (filename_el is not None and filename_el.text)
        else None
    )

    cajas: list[tuple[int, int, int, int]] = []
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            xmin = int(float((bnd.findtext("xmin") or "0").strip()))
            ymin = int(float((bnd.findtext("ymin") or "0").strip()))
            xmax = int(float((bnd.findtext("xmax") or "0").strip()))
            ymax = int(float((bnd.findtext("ymax") or "0").strip()))
            if xmax > xmin and ymax > ymin:
                cajas.append((xmin, ymin, xmax, ymax))
        except ValueError:
            continue

    return filename, cajas


def resolver_ruta_imagen(filename_xml: str | None, stem_xml: str) -> str | None:
    candidatos_stem: list[str] = [stem_xml]
    if filename_xml:
        base_xml = os.path.basename(filename_xml)
        candidata_exacta = os.path.join(CARPETA_IMAGES, base_xml)
        if os.path.exists(candidata_exacta):
            return candidata_exacta
        stem_xml_alt = os.path.splitext(base_xml)[0]
        if stem_xml_alt and stem_xml_alt not in candidatos_stem:
            candidatos_stem.append(stem_xml_alt)

    for ext in EXTENSIONES_IMG:
        for base_stem in candidatos_stem:
            ruta = os.path.join(CARPETA_IMAGES, base_stem + ext)
            if os.path.exists(ruta):
                return ruta
    return None


def leer_imagen_segura(ruta_img: str | None) -> np.ndarray | None:
    if not ruta_img or not os.path.exists(ruta_img):
        return None
    img = cv2.imread(ruta_img)
    if img is not None:
        return img
    # Respaldo con imdecode por si la ruta contiene caracteres especiales
    try:
        datos = np.fromfile(ruta_img, dtype=np.uint8)
        if datos.size > 0:
            dec = cv2.imdecode(datos, cv2.IMREAD_COLOR)
            return dec
    except OSError:
        return None
    return None


def normalizar_uint8(arr: np.ndarray) -> np.ndarray:
    arr_f = arr.astype(np.float32)
    min_v = float(np.min(arr_f))
    max_v = float(np.max(arr_f))
    if max_v <= min_v:
        return np.zeros(arr_f.shape, dtype=np.uint8)
    escalado = ((arr_f - min_v) / (max_v - min_v)) * 255.0
    return np.clip(escalado, 0.0, 255.0).astype(np.uint8)


def auditar_dataset() -> tuple[list[dict[str, object]], str | None]:
    imgs_archivos = (
        [
            f
            for f in sorted(os.listdir(CARPETA_IMAGES))
            if f.lower().endswith(EXTENSIONES_IMG)
        ]
        if os.path.exists(CARPETA_IMAGES)
        else []
    )

    xml_archivos = (
        [
            f
            for f in sorted(os.listdir(CARPETA_ANNOTATIONS))
            if f.lower().endswith(".xml")
        ]
        if os.path.exists(CARPETA_ANNOTATIONS)
        else []
    )

    print(f"[INFO] Imágenes encontradas en 'images/': {len(imgs_archivos)}")
    print(f"[INFO] Anotaciones XML encontradas en 'annotations/': {len(xml_archivos)}")

    filas_csv: list[dict[str, object]] = []
    ratios_wh: list[float] = []
    anchos_px: list[int] = []
    altos_px: list[int] = []
    primera_img_con_caja: str | None = None
    cache_dims: dict[str, tuple[int, int]] = {}

    for xml_name in xml_archivos:
        ruta_xml = os.path.join(CARPETA_ANNOTATIONS, xml_name)
        stem = os.path.splitext(xml_name)[0]
        fname_xml, cajas = parsear_anotacion_xml(ruta_xml)
        ruta_img = resolver_ruta_imagen(fname_xml, stem)

        img_w, img_h = -1, -1
        if ruta_img:
            if ruta_img in cache_dims:
                img_w, img_h = cache_dims[ruta_img]
            else:
                img = leer_imagen_segura(ruta_img)
                if img is not None:
                    img_h, img_w = img.shape[:2]
                    cache_dims[ruta_img] = (img_w, img_h)

        for idx_c, (xmin, ymin, xmax, ymax) in enumerate(cajas, start=1):
            bw = xmax - xmin
            bh = ymax - ymin
            ratio = bw / float(max(bh, 1))
            anchos_px.append(bw)
            altos_px.append(bh)
            ratios_wh.append(ratio)

            if primera_img_con_caja is None and ruta_img is not None and img_w > 0:
                primera_img_con_caja = ruta_img

            filas_csv.append({
                "xml": xml_name,
                "imagen": os.path.basename(ruta_img) if ruta_img else (fname_xml or ""),
                "idx_placa": idx_c,
                "img_w": img_w,
                "img_h": img_h,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
                "ancho_px": bw,
                "alto_px": bh,
                "ratio_wh": round(ratio, 3),
            })

    if filas_csv:
        ruta_csv = os.path.join(CARPETA_SALIDA, "resumen_dataset.csv")
        with open(ruta_csv, "w", newline="", encoding="utf-8") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=list(filas_csv[0].keys()))
            writer.writeheader()
            writer.writerows(filas_csv)
        print(f"[GUARDADO] Resumen de anotaciones: {ruta_csv}")
        print(
            f"[STATS] Placas anotadas: {len(filas_csv)} | "
            f"Ancho (mediana/min/max): {np.median(anchos_px):.0f} / {min(anchos_px)} / {max(anchos_px)} px | "
            f"Alto (mediana/min/max): {np.median(altos_px):.0f} / {min(altos_px)} / {max(altos_px)} px | "
            f"Relación ancho/alto (mediana): {np.median(ratios_wh):.2f}"
        )

    if primera_img_con_caja is None and imgs_archivos:
        primera_img_con_caja = os.path.join(CARPETA_IMAGES, imgs_archivos[0])

    return filas_csv, primera_img_con_caja


def generar_comparativa_preprocesamiento(ruta_img: str) -> None:
    bgr = leer_imagen_segura(ruta_img)
    if bgr is None:
        print(f"[WARN] No se pudo leer la imagen: {ruta_img}")
        return

    max_lado = 640
    h, w = bgr.shape[:2]
    escala = min(1.0, max_lado / float(max(h, w)))
    if escala < 1.0:
        bgr = cv2.resize(
            bgr, (int(w * escala), int(h * escala)), interpolation=cv2.INTER_AREA
        )

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    canal_l = lab[:, :, 0]
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    eq_global = cv2.equalizeHist(canal_l)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    eq_clahe = clahe.apply(canal_l)

    paso_bajo = cv2.GaussianBlur(eq_clahe, (9, 9), sigmaX=2.0)

    g1 = cv2.GaussianBlur(eq_clahe.astype(np.float32), (0, 0), sigmaX=1.2)
    g2 = cv2.GaussianBlur(eq_clahe.astype(np.float32), (0, 0), sigmaX=4.5)
    paso_banda = normalizar_uint8(g1 - g2)

    alta_frec = eq_clahe.astype(np.float32) - cv2.GaussianBlur(
        eq_clahe.astype(np.float32), (15, 15), sigmaX=5.0
    )
    paso_alto = normalizar_uint8(alta_frec)

    etiquetas = [
        (bgr, "Original (BGR)"),
        (cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), "Espacio HSV"),
        (cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), "Espacio LAB"),
        (cv2.cvtColor(eq_global, cv2.COLOR_GRAY2BGR), "Eq. Histograma Global"),
        (cv2.cvtColor(eq_clahe, cv2.COLOR_GRAY2BGR), "CLAHE (Canal L)"),
        (cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR), "Escala de Grises"),
        (cv2.cvtColor(paso_bajo, cv2.COLOR_GRAY2BGR), "Filtro Paso Bajo (Gauss)"),
        (cv2.cvtColor(paso_banda, cv2.COLOR_GRAY2BGR), "Filtro Paso Banda (DoG)"),
        (cv2.cvtColor(paso_alto, cv2.COLOR_GRAY2BGR), "Filtro Pasa Alto"),
    ]

    celdas: list[np.ndarray] = []
    for img_p, texto in etiquetas:
        copia = img_p.copy()
        cv2.rectangle(copia, (0, 0), (copia.shape[1], 24), (20, 20, 20), -1)
        cv2.putText(
            copia,
            texto,
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        celdas.append(copia)

    fila1 = np.hstack(celdas[0:3])
    fila2 = np.hstack(celdas[3:6])
    fila3 = np.hstack(celdas[6:9])
    mosaico = np.vstack([fila1, fila2, fila3])

    ruta_mosaico = os.path.join(CARPETA_SALIDA, "comparativa_preprocesamiento.png")
    cv2.imwrite(ruta_mosaico, mosaico)
    print(f"[GUARDADO] Mosaico comparativo: {ruta_mosaico}")


def main() -> None:
    print("=== PASO 01: EXPLORACIÓN DEL DATASET Y PREPROCESAMIENTO ===")
    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    _, muestra_img = auditar_dataset()
    if muestra_img:
        generar_comparativa_preprocesamiento(muestra_img)
    else:
        print("[WARN] No se encontraron imágenes para generar la vista comparativa.")


if __name__ == "__main__":
    main()