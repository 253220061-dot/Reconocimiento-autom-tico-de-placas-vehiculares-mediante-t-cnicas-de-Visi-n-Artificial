"""
================================================================================
UNIVERSIDAD POLITÉCNICA METROPOLITANA DE HIDALGO (UPMH)
Maestría en Inteligencia Artificial — Sistemas de Visión Artificial
Proyecto: Reconocimiento automático de placas vehiculares mediante técnicas de
          Visión Artificial y procesamiento de imágenes
Dataset: Car License Plate Detection (images/ y annotations/)
================================================================================
PASO 02 — DETECCIÓN DE BORDES, ESQUINAS, CONTORNOS Y EXTRACCIÓN DE ROI:
1. Aplica preprocesamiento (canal LAB-L + CLAHE + suavizado paso bajo).
2. Calcula bordes (Sobel y Canny) y esquinas (Harris y Shi-Tomasi).
3. Extrae contornos, filtra regiones rectangulares con relación de aspecto
   compatible con matrículas vehiculares y exporta una lámina comparativa
   junto con recortes de ROIs (anotadas y candidatas).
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
CARPETA_SALIDA = os.path.join(BASE_DIR, "salidas_paso02")
CARPETA_ROIS_GT = os.path.join(CARPETA_SALIDA, "rois_anotadas")
CARPETA_ROIS_CAND = os.path.join(CARPETA_SALIDA, "candidatos_roi")

EXTENSIONES_IMG = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def parsear_cajas_xml(
    ruta_xml: str,
) -> tuple[str | None, list[tuple[int, int, int, int]]]:
    tree = ET.parse(ruta_xml)
    root = tree.getroot()
    fn_el = root.find("filename")
    fname = (
        fn_el.text.strip()
        if (fn_el is not None and fn_el.text)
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
    return fname, cajas


def resolver_imagen(fname_xml: str | None, stem: str) -> str | None:
    candidatos = [stem]
    if fname_xml:
        base = os.path.basename(fname_xml)
        exacta = os.path.join(CARPETA_IMAGES, base)
        if os.path.exists(exacta):
            return exacta
        stem_alt = os.path.splitext(base)[0]
        if stem_alt and stem_alt not in candidatos:
            candidatos.append(stem_alt)

    for ext in EXTENSIONES_IMG:
        for s in candidatos:
            p = os.path.join(CARPETA_IMAGES, s + ext)
            if os.path.exists(p):
                return p
    return None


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


def detectar_bordes_y_esquinas(gris_clahe: np.ndarray) -> dict[str, np.ndarray]:
    suave = cv2.GaussianBlur(gris_clahe, (5, 5), sigmaX=1.2)

    sobel_x = cv2.Sobel(suave, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(suave, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(sobel_x, sobel_y)
    max_g = float(np.max(grad_mag))
    sobel_u8 = (
        np.clip((grad_mag / max_g) * 255.0, 0, 255).astype(np.uint8)
        if max_g > 0
        else np.zeros_like(suave)
    )

    med = float(np.median(suave))
    bajo = int(max(15, 0.66 * med))
    alto = int(min(250, 1.33 * med))
    canny = cv2.Canny(suave, bajo, alto)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    bordes_conectados = cv2.dilate(canny, kernel, iterations=1)

    harris = cv2.cornerHarris(
        suave.astype(np.float32), blockSize=2, ksize=3, k=0.04
    )
    harris_dil = cv2.dilate(harris, np.ones((3, 3), np.uint8))
    max_h = float(np.max(harris_dil))
    mask_harris = (
        harris_dil > (0.015 * max_h)
        if max_h > 0
        else np.zeros_like(suave, dtype=bool)
    )

    pts_st = cv2.goodFeaturesToTrack(
        suave, maxCorners=250, qualityLevel=0.01, minDistance=8, blockSize=5
    )

    return {
        "suave": suave,
        "sobel": sobel_u8,
        "canny": canny,
        "bordes_conectados": bordes_conectados,
        "mask_harris": mask_harris,
        "pts_st": pts_st,
    }


def extraer_candidatos_placa(
    bgr: np.ndarray, bordes_conectados: np.ndarray, mask_harris: np.ndarray
) -> list[tuple[int, int, int, int, float]]:
    h_img, w_img = bgr.shape[:2]
    area_img = float(h_img * w_img)
    contornos, _ = cv2.findContours(
        bordes_conectados, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    candidatos: list[tuple[int, int, int, int, float]] = []
    for cnt in contornos:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 20 or bh < 8:
            continue
        area_cnt = float(bw * bh)
        rel_area = area_cnt / max(area_img, 1.0)
        if rel_area < 0.0015 or rel_area > 0.35:
            continue

        ratio = bw / float(max(bh, 1))
        if ratio < 1.3 or ratio > 6.5:
            continue

        rect_area = max(float(cv2.contourArea(cnt)), 1.0)
        extent = rect_area / area_cnt
        if extent < 0.30:
            continue

        n_esquinas = int(np.sum(mask_harris[y : y + bh, x : x + bw]))
        score_ratio = max(0.0, 1.0 - abs(ratio - 3.0) / 3.5)
        score = (
            0.45 * score_ratio
            + 0.30 * min(extent, 1.0)
            + 0.25 * min(n_esquinas / 12.0, 1.0)
        )
        candidatos.append((x, y, bw, bh, round(score, 4)))

    candidatos.sort(key=lambda t: t[4], reverse=True)
    return candidatos[:8]


def generar_comparativa_y_rois(
    ruta_img: str, cajas_gt: list[tuple[int, int, int, int]], idx_muestra: int
) -> tuple[list[dict[str, object]], int, int, int]:
    bgr = leer_imagen(ruta_img)
    if bgr is None:
        print(f"[WARN] No se pudo decodificar la imagen: {ruta_img}")
        return [], 0, 0, 0

    filas: list[dict[str, object]] = []
    h_orig, w_orig = bgr.shape[:2]
    guardados_gt = 0
    guardados_cand = 0
    guardados_mosaico = 0

    for idx_g, (xmin, ymin, xmax, ymax) in enumerate(cajas_gt, start=1):
        x0 = max(0, xmin)
        y0 = max(0, ymin)
        x1 = min(w_orig, xmax)
        y1 = min(h_orig, ymax)
        if x1 > x0 and y1 > y0:
            roi_gt = bgr[y0:y1, x0:x1]
            nombre_gt = f"muestra{idx_muestra:02d}_gt{idx_g}_{os.path.basename(ruta_img)}"
            if guardar_imagen_segura(
                os.path.join(CARPETA_ROIS_GT, nombre_gt), roi_gt
            ):
                guardados_gt += 1

    max_lado = 640
    escala = min(1.0, max_lado / float(max(h_orig, w_orig)))
    vis_base = (
        cv2.resize(
            bgr,
            (int(w_orig * escala), int(h_orig * escala)),
            interpolation=cv2.INTER_AREA,
        )
        if escala < 1.0
        else bgr.copy()
    )

    lab = cv2.cvtColor(vis_base, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    canal_l_clahe = clahe.apply(lab[:, :, 0])

    res = detectar_bordes_y_esquinas(canal_l_clahe)
    candidatos = extraer_candidatos_placa(
        vis_base, res["bordes_conectados"], res["mask_harris"]
    )

    panel_esq = vis_base.copy()
    panel_esq[res["mask_harris"]] = (0, 0, 255)
    if res["pts_st"] is not None:
        for pt in res["pts_st"]:
            px, py = int(pt[0][0]), int(pt[0][1])
            cv2.circle(panel_esq, (px, py), 2, (255, 255, 0), -1)

    panel_cand = vis_base.copy()
    for rank, (x, y, bw, bh, sc) in enumerate(candidatos, start=1):
        cv2.rectangle(panel_cand, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.putText(
            panel_cand,
            f"C{rank}:{sc:.2f}",
            (x, max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
        filas.append({
            "muestra": idx_muestra,
            "imagen": os.path.basename(ruta_img),
            "rank": rank,
            "x": x,
            "y": y,
            "ancho": bw,
            "alto": bh,
            "ratio_wh": round(bw / float(max(bh, 1)), 3),
            "score": sc,
        })

        if rank <= 3:
            roi_c = vis_base[y : y + bh, x : x + bw]
            if roi_c.size > 0:
                nombre_c = f"muestra{idx_muestra:02d}_c{rank}_{os.path.basename(ruta_img)}"
                if guardar_imagen_segura(
                    os.path.join(CARPETA_ROIS_CAND, nombre_c), roi_c
                ):
                    guardados_cand += 1

    for xmin, ymin, xmax, ymax in cajas_gt:
        gx0 = int(xmin * escala)
        gy0 = int(ymin * escala)
        gx1 = int(xmax * escala)
        gy1 = int(ymax * escala)
        cv2.rectangle(panel_cand, (gx0, gy0), (gx1, gy1), (0, 255, 255), 1)

    paneles = [
        (vis_base, "Original + CLAHE (L)"),
        (cv2.cvtColor(res["sobel"], cv2.COLOR_GRAY2BGR), "Gradiente Sobel"),
        (cv2.cvtColor(res["canny"], cv2.COLOR_GRAY2BGR), "Bordes Canny"),
        (
            cv2.cvtColor(res["bordes_conectados"], cv2.COLOR_GRAY2BGR),
            "Bordes Conectados",
        ),
        (panel_esq, "Esquinas (Harris / Shi-Tomasi)"),
        (panel_cand, "Candidatos (Verde) / GT (Amarillo)"),
    ]

    celdas: list[np.ndarray] = []
    for img_p, texto in paneles:
        copia = img_p.copy()
        cv2.rectangle(copia, (0, 0), (copia.shape[1], 24), (20, 20, 20), -1)
        cv2.putText(
            copia,
            texto,
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        celdas.append(copia)

    mosaico = np.vstack([np.hstack(celdas[0:3]), np.hstack(celdas[3:6])])
    ruta_mosaico = os.path.join(
        CARPETA_SALIDA, f"comparativa_bordes_esquinas_m{idx_muestra:02d}.png"
    )
    if guardar_imagen_segura(ruta_mosaico, mosaico):
        guardados_mosaico += 1
        print(f"[GUARDADO] Mosaico Paso 02: {ruta_mosaico}")
    else:
        print(f"[ERROR] No se pudo guardar el mosaico: {ruta_mosaico}")

    return filas, guardados_mosaico, guardados_gt, guardados_cand


def main() -> None:
    print("=== PASO 02: BORDES, ESQUINAS, CONTORNOS Y EXTRACCIÓN DE ROI ===")
    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    os.makedirs(CARPETA_ROIS_GT, exist_ok=True)
    os.makedirs(CARPETA_ROIS_CAND, exist_ok=True)

    xmls = (
        [
            f
            for f in sorted(os.listdir(CARPETA_ANNOTATIONS))
            if f.lower().endswith(".xml")
        ]
        if os.path.exists(CARPETA_ANNOTATIONS)
        else []
    )

    todas_filas: list[dict[str, object]] = []
    muestras_procesadas = 0
    total_mosaicos = 0
    total_gt = 0
    total_cand = 0
    max_muestras = 5

    for xml_name in xmls:
        ruta_xml = os.path.join(CARPETA_ANNOTATIONS, xml_name)
        stem = os.path.splitext(xml_name)[0]
        fname_xml, cajas_gt = parsear_cajas_xml(ruta_xml)
        ruta_img = resolver_imagen(fname_xml, stem)
        if not ruta_img:
            continue

        muestras_procesadas += 1
        filas_m, gm, ggt, gcand = generar_comparativa_y_rois(
            ruta_img, cajas_gt, muestras_procesadas
        )
        todas_filas.extend(filas_m)
        total_mosaicos += gm
        total_gt += ggt
        total_cand += gcand

        if muestras_procesadas >= max_muestras:
            break

    if todas_filas:
        ruta_csv = os.path.join(CARPETA_SALIDA, "candidatos_placa_muestra.csv")
        with open(ruta_csv, "w", newline="", encoding="utf-8") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=list(todas_filas[0].keys()))
            writer.writeheader()
            writer.writerows(todas_filas)
        print(f"[GUARDADO] Candidatos CSV: {ruta_csv}")

    print(
        f"[RESUMEN] Muestras: {muestras_procesadas} | "
        f"Mosaicos guardados: {total_mosaicos} | "
        f"ROIs GT: {total_gt} | ROIs Candidatas: {total_cand}"
    )


if __name__ == "__main__":
    main()