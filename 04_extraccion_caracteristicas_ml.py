"""
================================================================================
UNIVERSIDAD POLITÉCNICA METROPOLITANA DE HIDALGO (UPMH)
Maestría en Inteligencia Artificial — Sistemas de Visión Artificial
Proyecto: Reconocimiento automático de placas vehiculares mediante técnicas de
          Visión Artificial y procesamiento de imágenes
Dataset: Car License Plate Detection (images/ y annotations/)
================================================================================
PASO 04 — EXTRACCIÓN DE CARACTERÍSTICAS Y CLASIFICACIÓN CON MACHINE LEARNING:
1. Carga los caracteres segmentados (28x28 px) desde 'salidas_paso03/caracteres_segmentados/'.
2. Extrae características geométricas, de zonas (4x4), momentos de Hu y
   gradientes (Sobel) para cada glifo.
3. Entrena y compara clasificadores supervisados sobre un conjunto alfanumérico
   (0-9, A-Z) con perturbaciones geométricas y morfológicas (usa scikit-learn si
   está disponible o respaldo basado en NumPy).
4. Predice los caracteres reales segmentados, reconstruye lecturas por ROI y
   guarda tablas CSV y un mosaico comparativo en 'salidas_paso04/'.
================================================================================
"""
import csv
import os
from typing import Any, TypedDict
import cv2
import numpy as np

try:
    from PIL import Image as _PILImage

    HAS_PIL = True
except ImportError:
    _PILImage = None
    HAS_PIL = False

RandomForestClassifier: Any = None
KNeighborsClassifier: Any = None
make_pipeline: Any = None
StandardScaler: Any = None
SVC: Any = None
train_test_split: Any = None
StratifiedKFold: Any = None
cross_val_score: Any = None
accuracy_score: Any = None
f1_score: Any = None

try:
    from sklearn.ensemble import RandomForestClassifier as _RFC
    from sklearn.metrics import accuracy_score as _acc, f1_score as _f1
    from sklearn.model_selection import (
        StratifiedKFold as _SKF,
        cross_val_score as _cvs,
        train_test_split as _tts,
    )
    from sklearn.neighbors import KNeighborsClassifier as _KNN
    from sklearn.pipeline import make_pipeline as _mp
    from sklearn.preprocessing import StandardScaler as _SS
    from sklearn.svm import SVC as _SVC

    RandomForestClassifier = _RFC
    KNeighborsClassifier = _KNN
    make_pipeline = _mp
    StandardScaler = _SS
    SVC = _SVC
    train_test_split = _tts
    StratifiedKFold = _SKF
    cross_val_score = _cvs
    accuracy_score = _acc
    f1_score = _f1
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CARPETA_PASO03 = os.path.join(BASE_DIR, "salidas_paso03")
CARPETA_CHARS = os.path.join(CARPETA_PASO03, "caracteres_segmentados")
CARPETA_SALIDA = os.path.join(BASE_DIR, "salidas_paso04")

CLASES_ALFANUM = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
EXTENSIONES_IMG = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class GlifoCargado(TypedDict):
    archivo_char: str
    roi: str
    muestra: int
    orden: int
    centro_x: float
    glifo: np.ndarray
    feat: np.ndarray


class PrediccionFila(TypedDict):
    muestra: int
    roi: str
    orden: int
    archivo_char: str
    centro_x: float
    modelo: str
    prediccion: str
    confianza: float


def leer_gris_28x28(ruta: str) -> np.ndarray | None:
    img: np.ndarray | None = None
    if HAS_PIL and _PILImage is not None:
        try:
            with _PILImage.open(ruta) as im:
                arr = np.asarray(im.convert("L"), dtype=np.uint8)
                if arr.size > 0:
                    img = arr
        except Exception:
            img = None
    if img is None:
        try:
            buf = np.fromfile(ruta, dtype=np.uint8)
            if buf.size > 0:
                img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        except OSError:
            img = None
    if img is None:
        img = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None
    if img.shape != (28, 28):
        img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
    _, bin_img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return bin_img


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


def extraer_vector_caracteristicas(glifo_28: np.ndarray) -> np.ndarray:
    """Extrae un vector numérico compacto de características geométricas y de gradiente."""
    norm = glifo_28.astype(np.float32) / 255.0
    mascara = (glifo_28 > 127).astype(np.uint8)

    ys, xs = np.where(mascara > 0)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = int(np.min(xs)), int(np.max(xs))
        y0, y1 = int(np.min(ys)), int(np.max(ys))
        bw = max(1, x1 - x0 + 1)
        bh = max(1, y1 - y0 + 1)
        area_fg = float(len(xs))
        densidad_fg = area_fg / float(28 * 28)
        densidad_bbox = area_fg / float(bw * bh)
        ratio_wh = bw / float(bh)
        cx = (float(np.mean(xs)) - 13.5) / 14.0
        cy = (float(np.mean(ys)) - 13.5) / 14.0
    else:
        densidad_fg = 0.0
        densidad_bbox = 0.0
        ratio_wh = 0.0
        cx, cy = 0.0, 0.0

    geom = np.array(
        [densidad_fg, densidad_bbox, ratio_wh, cx, cy], dtype=np.float32
    )

    zonas: list[float] = []
    for r in range(4):
        r0, r1 = r * 7, (r + 1) * 7
        for c in range(4):
            c0, c1 = c * 7, (c + 1) * 7
            zonas.append(float(np.mean(norm[r0:r1, c0:c1])))
    vec_zonas = np.array(zonas, dtype=np.float32)

    hu = cv2.HuMoments(cv2.moments(norm)).flatten()
    hu_log = np.array(
        [
            np.sign(val) * np.log10(max(abs(float(val)), 1e-12))
            for val in hu
        ],
        dtype=np.float32,
    )
    hu_log = np.clip(hu_log, -12.0, 12.0) / 12.0

    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang_mod = np.mod(ang, 180.0)
    hist_grad, _ = np.histogram(ang_mod, bins=8, range=(0.0, 180.0), weights=mag)
    suma_hist = float(np.sum(hist_grad))
    if suma_hist > 1e-6:
        hist_grad = hist_grad / suma_hist
    mag_media = np.array([min(float(np.mean(mag)) * 2.0, 1.0)], dtype=np.float32)

    return np.concatenate(
        [geom, vec_zonas, hu_log, hist_grad.astype(np.float32), mag_media]
    )


def generar_dataset_entrenamiento(
    muestras_por_clase: int = 35, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Genera glifos sintéticos con perturbaciones para entrenar clasificadores."""
    rng = np.random.default_rng(seed)
    fuentes = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
    ]
    X_list: list[np.ndarray] = []
    y_list: list[str] = []

    for idx_c, ch in enumerate(CLASES_ALFANUM):
        for i in range(muestras_por_clase):
            lienzo = np.zeros((28, 28), dtype=np.uint8)
            fuente = fuentes[(idx_c + i) % len(fuentes)]
            escala = float(rng.uniform(0.68, 0.92))
            grosor = int(rng.choice([1, 2]))

            (tw, th), base = cv2.getTextSize(ch, fuente, escala, grosor)
            x_pos = max(2, int((28 - tw) // 2 + rng.integers(-2, 3)))
            y_pos = max(
                th + 2, min(26, int((28 + th) // 2 + rng.integers(-2, 3) - base // 2))
            )
            cv2.putText(
                lienzo,
                ch,
                (x_pos, y_pos),
                fuente,
                escala,
                255,
                grosor,
                cv2.LINE_AA,
            )

            angulo = float(rng.uniform(-8.0, 8.0))
            dx = float(rng.uniform(-1.5, 1.5))
            dy = float(rng.uniform(-1.5, 1.5))
            m_aff = cv2.getRotationMatrix2D((14.0, 14.0), angulo, 1.0)
            m_aff[0, 2] += dx
            m_aff[1, 2] += dy
            lienzo = cv2.warpAffine(
                lienzo,
                m_aff,
                (28, 28),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

            op = int(rng.integers(0, 3))
            k = np.ones((2, 2), np.uint8)
            if op == 1:
                lienzo = cv2.dilate(lienzo, k, iterations=1)
            elif op == 2:
                lienzo = cv2.erode(lienzo, k, iterations=1)

            _, bin_c = cv2.threshold(lienzo, 100, 255, cv2.THRESH_BINARY)
            X_list.append(extraer_vector_caracteristicas(bin_c))
            y_list.append(ch)

    return np.vstack(X_list), np.array(y_list)


def cargar_meta_paso03() -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    ruta_csv = os.path.join(CARPETA_PASO03, "caracteres_segmentados.csv")
    if not os.path.exists(ruta_csv):
        return meta
    with open(ruta_csv, "r", encoding="utf-8", newline="") as f_in:
        reader = csv.DictReader(f_in)
        for fila in reader:
            arch = (fila.get("archivo_char") or "").strip()
            if arch:
                meta[arch] = fila
    return meta


def cargar_glifos_reales() -> list[GlifoCargado]:
    if not os.path.isdir(CARPETA_CHARS):
        return []
    meta_csv = cargar_meta_paso03()
    registros: list[GlifoCargado] = []

    archivos = [
        f
        for f in sorted(os.listdir(CARPETA_CHARS))
        if f.lower().endswith(EXTENSIONES_IMG)
    ]
    for fname in archivos:
        ruta = os.path.join(CARPETA_CHARS, fname)
        glifo = leer_gris_28x28(ruta)
        if glifo is None:
            continue
        info = meta_csv.get(fname, {})
        try:
            muestra = int(float(info.get("muestra", "0") or "0"))
        except ValueError:
            muestra = 0
        try:
            orden = int(float(info.get("orden", str(len(registros) + 1)) or str(len(registros) + 1)))
        except ValueError:
            orden = len(registros) + 1
        try:
            centro_x = float(info.get("centro_x", str(orden * 10.0)) or str(orden * 10.0))
        except ValueError:
            centro_x = orden * 10.0

        registros.append(
            {
                "archivo_char": fname,
                "roi": info.get("roi", "desconocida"),
                "muestra": muestra,
                "orden": orden,
                "centro_x": centro_x,
                "glifo": glifo,
                "feat": extraer_vector_caracteristicas(glifo),
            }
        )
    return registros


def entrenar_y_evaluar_modelos(
    X_train: np.ndarray, y_train: np.ndarray
) -> tuple[list[dict[str, Any]], Any, str]:
    metricas: list[dict[str, Any]] = []

    if HAS_SKLEARN and RandomForestClassifier is not None:
        modelos: dict[str, Any] = {
            "RandomForest": RandomForestClassifier(
                n_estimators=180, random_state=42, n_jobs=-1
            ),
            "SVM_RBF": make_pipeline(
                StandardScaler(),
                SVC(C=4.0, gamma="scale", probability=True, random_state=42),
            ),
            "KNN_k5": make_pipeline(
                StandardScaler(), KNeighborsClassifier(n_neighbors=5)
            ),
        }

        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.2,
            random_state=42,
            stratify=y_train,
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        mejor_nombre = ""
        mejor_score = -1.0
        mejor_modelo: Any = None

        for nombre, clf in modelos.items():
            clf.fit(X_tr, y_tr)
            pred_val = clf.predict(X_val)
            acc_val = float(accuracy_score(y_val, pred_val))
            f1_val = float(f1_score(y_val, pred_val, average="macro"))
            cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy")
            cv_mean = float(np.mean(cv_scores))
            cv_std = float(np.std(cv_scores))

            metricas.append(
                {
                    "modelo": nombre,
                    "backend": "scikit-learn",
                    "acc_validacion": round(acc_val, 4),
                    "f1_macro_validacion": round(f1_val, 4),
                    "cv5_acc_media": round(cv_mean, 4),
                    "cv5_acc_std": round(cv_std, 4),
                }
            )

            if cv_mean > mejor_score:
                mejor_score = cv_mean
                mejor_nombre = nombre
                mejor_modelo = clf

        if mejor_modelo is not None:
            mejor_modelo.fit(X_train, y_train)
            return metricas, mejor_modelo, mejor_nombre

    norm_x = np.linalg.norm(X_train, axis=1, keepdims=True) + 1e-8
    X_unit = X_train / norm_x
    metricas.append(
        {
            "modelo": "Coseno_Prototipos_NumPy",
            "backend": "numpy_fallback",
            "acc_validacion": 0.0,
            "f1_macro_validacion": 0.0,
            "cv5_acc_media": 0.0,
            "cv5_acc_std": 0.0,
        }
    )
    return metricas, (X_unit, y_train), "Coseno_Prototipos_NumPy"


def predecir_glifos(
    modelo_obj: Any, nombre_modelo: str, X_real: np.ndarray
) -> tuple[list[str], list[float]]:
    if HAS_SKLEARN and nombre_modelo != "Coseno_Prototipos_NumPy":
        preds = modelo_obj.predict(X_real)
        if hasattr(modelo_obj, "predict_proba"):
            probs = modelo_obj.predict_proba(X_real)
            confs = [float(np.max(p)) for p in probs]
        else:
            confs = [1.0] * len(preds)
        return [str(p) for p in preds], [round(c, 4) for c in confs]

    X_unit_train, y_train = modelo_obj
    norm_r = np.linalg.norm(X_real, axis=1, keepdims=True) + 1e-8
    X_unit_real = X_real / norm_r
    sim = X_unit_real @ X_unit_train.T
    preds_out: list[str] = []
    confs_out: list[float] = []
    for fila_sim in sim:
        idx_max = int(np.argmax(fila_sim))
        preds_out.append(str(y_train[idx_max]))
        confs_out.append(round(float(np.clip((fila_sim[idx_max] + 1.0) * 0.5, 0.0, 1.0)), 4))
    return preds_out, confs_out


def armar_mosaico_predicciones(
    filas_pred: list[PrediccionFila],
    glifos_map: dict[str, np.ndarray],
    nombre_modelo: str,
    max_celdas: int = 24,
) -> np.ndarray:
    seleccion = filas_pred[:max_celdas]
    if not seleccion:
        lienzo_vacio = np.full((120, 480, 3), 25, dtype=np.uint8)
        cv2.putText(
            lienzo_vacio,
            "Sin caracteres en salidas_paso03/caracteres_segmentados",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return lienzo_vacio

    cols = 6
    rows = int(np.ceil(len(seleccion) / float(cols)))
    celda_w, celda_h, barra_h = 84, 56, 20
    mosaico = np.full((rows * (celda_h + barra_h), cols * celda_w, 3), 20, dtype=np.uint8)

    for idx_s, fila in enumerate(seleccion):
        r = idx_s // cols
        c = idx_s % cols
        x0 = c * celda_w
        y0 = r * (celda_h + barra_h)

        arch = fila["archivo_char"]
        pred_ch = fila["prediccion"]
        conf = fila["confianza"]
        glifo = glifos_map.get(arch, np.zeros((28, 28), dtype=np.uint8))

        barra = np.full((barra_h, celda_w, 3), 35, dtype=np.uint8)
        cv2.putText(
            barra,
            f"{pred_ch} ({conf:.2f})",
            (4, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        vis_g = cv2.resize(
            cv2.cvtColor(glifo, cv2.COLOR_GRAY2BGR),
            (celda_w, celda_h),
            interpolation=cv2.INTER_NEAREST,
        )
        celda = np.vstack([barra, vis_g])
        mosaico[y0 : y0 + celda_h + barra_h, x0 : x0 + celda_w] = celda

    banner_h = 24
    banner = np.full((banner_h, mosaico.shape[1], 3), 15, dtype=np.uint8)
    cv2.putText(
        banner,
        f"Paso 04 - Modelo: {nombre_modelo} | Mostrando {len(seleccion)}/{len(filas_pred)} glifos",
        (8, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([banner, mosaico])


def main() -> None:
    print("=== PASO 04: EXTRACCION DE CARACTERISTICAS Y CLASIFICACION ML ===")
    os.makedirs(CARPETA_SALIDA, exist_ok=True)

    glifos_reales = cargar_glifos_reales()
    if not glifos_reales:
        print(
            "[WARN] No se encontraron caracteres en 'salidas_paso03/caracteres_segmentados/'. "
            "Ejecuta primero el Paso 03."
        )
        return

    print(f"[INFO] Glifos cargados desde Paso 03: {len(glifos_reales)}")
    X_train, y_train = generar_dataset_entrenamiento(muestras_por_clase=35, seed=42)
    metricas, modelo_ganador, nombre_modelo = entrenar_y_evaluar_modelos(
        X_train, y_train
    )
    print(f"[INFO] Modelo seleccionado: {nombre_modelo}")

    X_real = np.vstack([item["feat"] for item in glifos_reales])
    preds, confs = predecir_glifos(modelo_ganador, nombre_modelo, X_real)

    filas_pred: list[PrediccionFila] = []
    filas_feat: list[dict[str, Any]] = []
    glifos_map: dict[str, np.ndarray] = {}

    for item, pred_ch, conf in zip(glifos_reales, preds, confs):
        arch = item["archivo_char"]
        feat_vec = item["feat"]
        glifos_map[arch] = item["glifo"]

        filas_pred.append(
            {
                "muestra": item["muestra"],
                "roi": item["roi"],
                "orden": item["orden"],
                "archivo_char": arch,
                "centro_x": item["centro_x"],
                "modelo": nombre_modelo,
                "prediccion": pred_ch,
                "confianza": conf,
            }
        )

        row_f: dict[str, Any] = {
            "archivo_char": arch,
            "roi": item["roi"],
            "orden": item["orden"],
            "prediccion": pred_ch,
            "confianza": conf,
        }
        for idx_v, val_v in enumerate(feat_vec, start=1):
            row_f[f"f{idx_v:02d}"] = round(float(val_v), 5)
        filas_feat.append(row_f)

    agrupado_roi: dict[tuple[int, str], list[PrediccionFila]] = {}
    for fp in filas_pred:
        clave = (fp["muestra"], fp["roi"])
        agrupado_roi.setdefault(clave, []).append(fp)

    filas_placas: list[dict[str, Any]] = []
    for (m_id, roi_name), lista_c in sorted(agrupado_roi.items()):
        lista_ordenada = sorted(lista_c, key=lambda d: d["centro_x"])
        cadena = "".join(d["prediccion"] for d in lista_ordenada)
        conf_prom = round(
            float(np.mean([d["confianza"] for d in lista_ordenada])), 4
        )
        filas_placas.append(
            {
                "muestra": m_id,
                "roi": roi_name,
                "n_caracteres": len(lista_ordenada),
                "cadena_predicha": cadena,
                "confianza_promedio": conf_prom,
            }
        )

    ruta_metricas = os.path.join(CARPETA_SALIDA, "metricas_modelos_ml.csv")
    with open(ruta_metricas, "w", newline="", encoding="utf-8") as f_m:
        w_m = csv.DictWriter(f_m, fieldnames=list(metricas[0].keys()))
        w_m.writeheader()
        w_m.writerows(metricas)

    ruta_pred = os.path.join(CARPETA_SALIDA, "predicciones_caracteres.csv")
    with open(ruta_pred, "w", newline="", encoding="utf-8") as f_p:
        w_p = csv.DictWriter(f_p, fieldnames=list(filas_pred[0].keys()))
        w_p.writeheader()
        w_p.writerows(filas_pred)

    ruta_feat = os.path.join(CARPETA_SALIDA, "caracteristicas_glifos.csv")
    with open(ruta_feat, "w", newline="", encoding="utf-8") as f_f:
        w_f = csv.DictWriter(f_f, fieldnames=list(filas_feat[0].keys()))
        w_f.writeheader()
        w_f.writerows(filas_feat)

    if filas_placas:
        ruta_placas = os.path.join(CARPETA_SALIDA, "resumen_placas_predichas.csv")
        with open(ruta_placas, "w", newline="", encoding="utf-8") as f_pl:
            w_pl = csv.DictWriter(f_pl, fieldnames=list(filas_placas[0].keys()))
            w_pl.writeheader()
            w_pl.writerows(filas_placas)

    mosaico_pred = armar_mosaico_predicciones(
        filas_pred, glifos_map, nombre_modelo, max_celdas=24
    )
    ruta_mos = os.path.join(CARPETA_SALIDA, "comparativa_clasificacion_paso04.png")
    guardar_imagen_segura(ruta_mos, mosaico_pred)

    print(f"[GUARDADO] Métricas ML: {ruta_metricas}")
    print(f"[GUARDADO] Predicciones: {ruta_pred}")
    print(f"[GUARDADO] Características: {ruta_feat}")
    print(f"[GUARDADO] Mosaico Paso 04: {ruta_mos}")
    for fp_row in filas_placas:
        print(
            f"  -> ROI {fp_row['roi']} ({fp_row['n_caracteres']} chars): "
            f"'{fp_row['cadena_predicha']}' | conf_prom={fp_row['confianza_promedio']}"
        )


if __name__ == "__main__":
    main()