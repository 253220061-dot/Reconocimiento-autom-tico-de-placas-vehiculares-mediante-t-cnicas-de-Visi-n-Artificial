"""
================================================================================
UNIVERSIDAD POLITÉCNICA METROPOLITANA DE HIDALGO (UPMH)
Maestría en Inteligencia Artificial — Sistemas de Visión Artificial
Proyecto: Reconocimiento automático de placas vehiculares mediante técnicas de
          Visión Artificial y procesamiento de imágenes
Dataset: Car License Plate Detection (images/ y annotations/)
================================================================================
PASO 03 — BINARIZACIÓN, OPERACIONES MORFOLÓGICAS Y SEGMENTACIÓN DE CARACTERES:
1. Carga ROIs de matrículas desde 'salidas_paso02/rois_anotadas/' (o extrae
   desde 'images/' + 'annotations/' / 'candidatos_roi/' si hiciera falta).
2. Normaliza la altura de la ROI a 90 px y aplica CLAHE sobre el canal L (LAB).
3. Aplica binarización adaptativa y Otsu con polaridad automática (caracteres
   en blanco sobre fondo negro) y operaciones morfológicas.
4. Filtra componentes conexos, centra cada glifo en un lienzo de 28x28 px
   conservando proporción y guarda mosaicos, glifos y CSVs de trazabilidad.
================================================================================
"""
import csv
import os
import xml.etree.ElementTree as ET
import cv2
import numpy as np

try:
    from PIL import Image as _PILImage

    HAS_PIL = True
except ImportError:
    _PILImage = None
    HAS_PIL = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CARPETA_IMAGES = os.path.join(BASE_DIR, "images")
CARPETA_ANNOTATIONS = os.path.join(BASE_DIR, "annotations")
CARPETA_ROIS_GT = os.path.join(BASE_DIR, "salidas_paso02", "rois_anotadas")
CARPETA_ROIS_CAND = os.path.join(BASE_DIR, "salidas_paso02", "candidatos_roi")
CARPETA_SALIDA = os.path.join(BASE_DIR, "salidas_paso03")
CARPETA_CHARS = os.path.join(CARPETA_SALIDA, "caracteres_segmentados")

EXTENSIONES_IMG = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def leer_imagen(ruta: str | None) -> np.ndarray | None:
    if not ruta or not os.path.exists(ruta):
        return None
    if HAS_PIL and _PILImage is not None:
        try:
            with _PILImage.open(ruta) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                if rgb.size > 0:
                    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            pass
    try:
        buf = np.fromfile(ruta, dtype=np.uint8)
        if buf.size > 0:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                return dec
    except OSError:
        return None
    return cv2.imread(ruta)


def guardar_imagen_segura(ruta_salida: str, img_bgr: np.ndarray) -> bool:
    if img_bgr is None or img_bgr.size == 0:
        return False
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    if cv2.imwrite(ruta_salida, img_bgr) and os.path.exists(ruta_salida):
        return True
    try:
        ok, buf = cv2.imencode(".png", img_bgr)
        if ok:
            buf.tofile(ruta_salida)
            if os.path.exists(ruta_salida):
                return True
    except OSError:
        pass
    if HAS_PIL and _PILImage is not None:
        try:
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            _PILImage.fromarray(rgb).save(ruta_salida)
            if os.path.exists(ruta_salida):
                return True
        except Exception:
            pass
    return False


def recolectar_rois(max_rois: int = 6) -> list[tuple[str, np.ndarray]]:
    rois: list[tuple[str, np.ndarray]] = []

    if os.path.isdir(CARPETA_ROIS_GT):
        for fname in sorted(os.listdir(CARPETA_ROIS_GT)):
            if fname.lower().endswith(EXTENSIONES_IMG):
                img = leer_imagen(os.path.join(CARPETA_ROIS_GT, fname))
                if img is not None and img.size > 0:
                    rois.append((fname, img))
                    if len(rois) >= max_rois:
                        return rois

    if os.path.isdir(CARPETA_ROIS_CAND) and len(rois) < max_rois:
        for fname in sorted(os.listdir(CARPETA_ROIS_CAND)):
            if fname.lower().endswith(EXTENSIONES_IMG):
                img = leer_imagen(os.path.join(CARPETA_ROIS_CAND, fname))
                if img is not None and img.size > 0:
                    rois.append((f"cand_{fname}", img))
                    if len(rois) >= max_rois:
                        return rois

    if os.path.isdir(CARPETA_ANNOTATIONS) and len(rois) < max_rois:
        for xml_name in sorted(os.listdir(CARPETA_ANNOTATIONS)):
            if not xml_name.lower().endswith(".xml"):
                continue
            try:
                root = ET.parse(os.path.join(CARPETA_ANNOTATIONS, xml_name)).getroot()
            except ET.ParseError:
                continue
            stem = os.path.splitext(xml_name)[0]
            ruta_img = None
            for ext in EXTENSIONES_IMG:
                p = os.path.join(CARPETA_IMAGES, stem + ext)
                if os.path.exists(p):
                    ruta_img = p
                    break
            img_full = leer_imagen(ruta_img)
            if img_full is None:
                continue
            h_f, w_f = img_full.shape[:2]
            for idx_o, obj in enumerate(root.findall("object"), start=1):
                bnd = obj.find("bndbox")
                if bnd is None:
                    continue
                try:
                    x0 = max(0, int(float((bnd.findtext("xmin") or "0").strip())))
                    y0 = max(0, int(float((bnd.findtext("ymin") or "0").strip())))
                    x1 = min(w_f, int(float((bnd.findtext("xmax") or "0").strip())))
                    y1 = min(h_f, int(float((bnd.findtext("ymax") or "0").strip())))
                except ValueError:
                    continue
                if x1 > x0 and y1 > y0:
                    rois.append((f"{stem}_gt{idx_o}.png", img_full[y0:y1, x0:x1]))
                    if len(rois) >= max_rois:
                        return rois

    return rois


def preparar_roi_y_binarizar(roi_bgr: np.ndarray) -> dict[str, np.ndarray]:
    alto_obj = 90
    h, w = roi_bgr.shape[:2]
    escala = alto_obj / float(max(h, 1))
    nuevo_w = max(40, int(round(w * escala)))
    roi_norm = cv2.resize(roi_bgr, (nuevo_w, alto_obj), interpolation=cv2.INTER_CUBIC)

    lab = cv2.cvtColor(roi_norm, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_clahe = clahe.apply(lab[:, :, 0])
    suave = cv2.GaussianBlur(l_clahe, (3, 3), sigmaX=0.8)

    # Binarizacion adaptativa: caracteres oscuros -> blanco (255) sobre fondo negro (0)
    bin_adapt = cv2.adaptiveThreshold(
        suave,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=21,
        C=8,
    )

    # Binarizacion Otsu asegurando polaridad de glifos en blanco (< 50% de pixeles blancos)
    _, otsu_inv = cv2.threshold(
        suave, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    _, otsu_norm = cv2.threshold(
        suave, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    frac_inv = float(np.mean(otsu_inv > 0))
    frac_norm = float(np.mean(otsu_norm > 0))
    if frac_inv <= 0.50:
        bin_otsu = otsu_inv
    elif frac_norm <= 0.50:
        bin_otsu = otsu_norm
    else:
        bin_otsu = otsu_inv if frac_inv < frac_norm else otsu_norm

    bin_base = cv2.bitwise_and(bin_adapt, bin_otsu)
    if float(np.mean(bin_base > 0)) < 0.03:
        bin_base = bin_adapt

    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    k_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    k_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))

    apertura = cv2.morphologyEx(bin_base, cv2.MORPH_OPEN, k_open, iterations=1)
    cierre = cv2.morphologyEx(apertura, cv2.MORPH_CLOSE, k_close, iterations=1)
    erosion = cv2.erode(bin_base, k_erode, iterations=1)
    dilatacion = cv2.dilate(bin_base, k_dilate, iterations=1)

    return {
        "roi_norm": roi_norm,
        "l_clahe": l_clahe,
        "bin_adapt": bin_adapt,
        "bin_otsu": bin_otsu,
        "apertura": apertura,
        "cierre": cierre,
        "erosion": erosion,
        "dilatacion": dilatacion,
    }


def centrar_en_28x28(recorte_bin: np.ndarray, tam_caja: int = 20) -> np.ndarray:
    lienzo = np.zeros((28, 28), dtype=np.uint8)
    if recorte_bin is None or recorte_bin.size == 0:
        return lienzo
    ch, cw = recorte_bin.shape[:2]
    if ch <= 0 or cw <= 0:
        return lienzo

    escala = min(tam_caja / float(cw), tam_caja / float(ch))
    nuevo_w = max(1, int(round(cw * escala)))
    nuevo_h = max(1, int(round(ch * escala)))
    interp = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_CUBIC
    escalado = cv2.resize(recorte_bin, (nuevo_w, nuevo_h), interpolation=interp)
    _, escalado_bin = cv2.threshold(escalado, 127, 255, cv2.THRESH_BINARY)

    x_off = (28 - nuevo_w) // 2
    y_off = (28 - nuevo_h) // 2
    lienzo[y_off : y_off + nuevo_h, x_off : x_off + nuevo_w] = escalado_bin
    return lienzo


def segmentar_caracteres(
    mascara_morf: np.ndarray,
    roi_norm: np.ndarray,
    nombre_roi: str,
    idx_muestra: int,
) -> tuple[np.ndarray, list[dict[str, object]], int]:
    h_m, w_m = mascara_morf.shape[:2]
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
        mascara_morf, connectivity=8
    )
    cc_brutos = max(0, num_labels - 1)

    vis_chars = roi_norm.copy()
    filas_chars: list[dict[str, object]] = []
    candidatos_validos: list[tuple[int, int, int, int, float, float]] = []

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = float(stats[lbl, cv2.CC_STAT_AREA])

        rel_h = bh / float(max(h_m, 1))
        rel_w = bw / float(max(w_m, 1))
        aspect = bw / float(max(bh, 1))
        fill_ratio = area / float(max(bw * bh, 1))

        # Filtrar astillas estrechas, trazos marginales y elementos fuera de escala
        if bw < 12 or bh < 20:
            continue
        if not (0.25 <= rel_h <= 0.92):
            continue
        if not (0.025 <= rel_w <= 0.28):
            continue
        if not (0.22 <= aspect <= 1.45):
            continue
        if fill_ratio < 0.18 or area < 150.0:
            continue
        if x <= 3 or (x + bw) >= (w_m - 3):
            continue

        cx = float(centroids[lbl][0])
        candidatos_validos.append((x, y, bw, bh, area, cx))

    candidatos_validos.sort(key=lambda item: item[5])

    for orden, (x, y, bw, bh, area, cx) in enumerate(candidatos_validos, start=1):
        cv2.rectangle(vis_chars, (x, y), (x + bw, y + bh), (0, 255, 0), 1)
        cv2.putText(
            vis_chars,
            str(orden),
            (x, max(10, y - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        recorte_char = mascara_morf[y : y + bh, x : x + bw]
        recorte_28 = centrar_en_28x28(recorte_char, tam_caja=20)
        nombre_char = f"m{idx_muestra:02d}_ch{orden:02d}_{os.path.splitext(nombre_roi)[0]}.png"
        guardar_imagen_segura(os.path.join(CARPETA_CHARS, nombre_char), recorte_28)

        filas_chars.append({
            "muestra": idx_muestra,
            "roi": nombre_roi,
            "orden": orden,
            "archivo_char": nombre_char,
            "x": x,
            "y": y,
            "ancho": bw,
            "alto": bh,
            "area": int(area),
            "ratio_wh": round(bw / float(max(bh, 1)), 3),
            "rel_alto": round(bh / float(max(h_m, 1)), 3),
            "densidad_bbox": round(area / float(max(bw * bh, 1)), 3),
            "centro_x": round(cx, 1),
        })

    return vis_chars, filas_chars, cc_brutos


def armar_mosaico_paso03(
    datos: dict[str, np.ndarray], vis_chars: np.ndarray, n_chars: int
) -> np.ndarray:
    paneles = [
        (datos["roi_norm"], "ROI Normalizada"),
        (cv2.cvtColor(datos["l_clahe"], cv2.COLOR_GRAY2BGR), "CLAHE (Canal L)"),
        (cv2.cvtColor(datos["bin_adapt"], cv2.COLOR_GRAY2BGR), "Bin. Adaptativa"),
        (cv2.cvtColor(datos["bin_otsu"], cv2.COLOR_GRAY2BGR), "Bin. Otsu"),
        (cv2.cvtColor(datos["apertura"], cv2.COLOR_GRAY2BGR), "Apertura (Ruido)"),
        (cv2.cvtColor(datos["cierre"], cv2.COLOR_GRAY2BGR), "Cierre (Union)"),
        (cv2.cvtColor(datos["erosion"], cv2.COLOR_GRAY2BGR), "Erosion"),
        (cv2.cvtColor(datos["dilatacion"], cv2.COLOR_GRAY2BGR), "Dilatacion"),
        (vis_chars, f"Segmentacion ({n_chars} chars)"),
    ]

    ancho_celda = max(p.shape[1] for p, _ in paneles)
    alto_celda = 90
    barra_h = 20

    celdas: list[np.ndarray] = []
    for img_p, titulo in paneles:
        base = cv2.resize(
            img_p, (ancho_celda, alto_celda), interpolation=cv2.INTER_NEAREST
        )
        barra = np.full((barra_h, ancho_celda, 3), 25, dtype=np.uint8)
        cv2.putText(
            barra,
            titulo,
            (6, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        celdas.append(np.vstack([barra, base]))

    fila1 = np.hstack(celdas[0:3])
    fila2 = np.hstack(celdas[3:6])
    fila3 = np.hstack(celdas[6:9])
    return np.vstack([fila1, fila2, fila3])


def main() -> None:
    print("=== PASO 03: BINARIZACION, MORFOLOGIA Y SEGMENTACION DE CARACTERES ===")
    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    os.makedirs(CARPETA_CHARS, exist_ok=True)

    rois = recolectar_rois(max_rois=6)
    if not rois:
        print("[WARN] No se encontraron ROIs para procesar en el Paso 03.")
        return

    todas_filas: list[dict[str, object]] = []
    filas_resumen: list[dict[str, object]] = []
    mosaicos_ok = 0

    for idx, (nombre_roi, roi_bgr) in enumerate(rois, start=1):
        datos = preparar_roi_y_binarizar(roi_bgr)
        vis_chars, filas, cc_brutos = segmentar_caracteres(
            datos["cierre"], datos["roi_norm"], nombre_roi, idx
        )
        mosaico = armar_mosaico_paso03(datos, vis_chars, len(filas))
        ruta_m = os.path.join(
            CARPETA_SALIDA, f"comparativa_bin_morf_m{idx:02d}.png"
        )
        if guardar_imagen_segura(ruta_m, mosaico):
            mosaicos_ok += 1
            print(
                f"[GUARDADO] {os.path.basename(ruta_m)} | "
                f"ROI: {nombre_roi} | CC brutos: {cc_brutos} | "
                f"Caracteres validos: {len(filas)}"
            )
        filas_resumen.append({
            "muestra": idx,
            "roi": nombre_roi,
            "cc_brutos": cc_brutos,
            "chars_validos": len(filas),
            "descartados": max(0, cc_brutos - len(filas)),
        })
        todas_filas.extend(filas)

    if todas_filas:
        ruta_csv = os.path.join(CARPETA_SALIDA, "caracteres_segmentados.csv")
        with open(ruta_csv, "w", newline="", encoding="utf-8") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=list(todas_filas[0].keys()))
            writer.writeheader()
            writer.writerows(todas_filas)
        print(f"[GUARDADO] CSV caracteres: {ruta_csv}")

    if filas_resumen:
        ruta_res = os.path.join(CARPETA_SALIDA, "resumen_segmentacion_paso03.csv")
        with open(ruta_res, "w", newline="", encoding="utf-8") as f_res:
            writer = csv.DictWriter(f_res, fieldnames=list(filas_resumen[0].keys()))
            writer.writeheader()
            writer.writerows(filas_resumen)
        print(f"[GUARDADO] CSV resumen: {ruta_res}")

    print(
        f"[RESUMEN PASO 03] ROIs procesadas: {len(rois)} | "
        f"Mosaicos: {mosaicos_ok} | Caracteres segmentados: {len(todas_filas)}"
    )


if __name__ == "__main__":
    main()