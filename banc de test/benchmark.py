"""
benchmark.py — Benchmark complet vespCV + live review T5/T7 fusionné
====================================================================

MODES :

  Mode annotation :
    python benchmark.py --video mavideo.mp4 --annoter

  Mode benchmark :
    python benchmark.py --video mavideo.mp4 --t_debut 8 --t_fin 17
    python benchmark.py --video mavideo.mp4 --t_debut 8 --t_fin 17 --fp_video abeilles.mp4

  Mode replay :
    python benchmark.py --video mavideo.mp4 --t_debut 8 --t_fin 17 --replay

  Mode live temps réel :
    python benchmark.py --live --source 0
    python benchmark.py --live --source "C:\\videos\\frelon_stationnaire.mp4"

  Mode live review interactif :
    python benchmark.py --video mavideo.mp4 --live_review
    python benchmark.py --video mavideo.mp4 --live_review --seuil_live_review 0.30 --analyse_1_sur 6

CONTROLES LIVE REVIEW :
  SPACE  = pause/play
  v      = frame = vrai frelon
  f      = frame = faux / pas de frelon
  i      = ignore frame
  ←      = frame précédente
  →      = frame suivante
  s      = sauvegarder annotations
  r      = reset buffers T5/T7
  q      = quitter
"""

import sys
import os
import time
import argparse
import json
import tempfile
import random
from collections import deque

sys.path.insert(0, os.path.dirname(__file__))
import mock_gpio

import cv2
import numpy as np
from ultralytics import YOLO
from src.core.config_loader import load_config

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, Image as RLImage
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

SEUILS         = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
SEUIL_DEFAUT   = 0.70
SAMPLE_EVERY   = 3
FRAMES_MAX     = 400
MAX_EXEMPLES   = 5

# Test 5
WINDOW_MS      = 2000
MIN_DETECTIONS = 3
COOLDOWN_MS    = 3000

# Test 6 — DeepSORT
DEEPSORT_MAX_AGE   = 10
DEEPSORT_MIN_HITS  = 3
DUREE_MIN_TRACK_MS = 1500

# Test 7 — Scoring pro
PRO_SEUIL_CONF   = 0.50
PRO_DUREE_MIN_MS = 1500
PRO_WINDOW_MS    = 3000
PRO_GAP_MAX_MS   = 500
PRO_CONF_MOY_MIN = 0.55
PRO_DISP_MAX_PX  = 300

# Visualisation
DISPLAY_W = 960
DISPLAY_H = 540
CAPTURES_DIR = "benchmark_captures"
LIVE_CAPTURES_DIR = "live_captures"

exemples = {"vp": [], "fp": [], "fn": [], "vn": []}
model_global = None

# ─────────────────────────────────────────────────────────────────────────────
# UTILITAIRES VISUELS
# ─────────────────────────────────────────────────────────────────────────────

def dessiner_hud(frame, t_ms, t_debut, t_fin, statut, couleur_statut,
                 details=None, historique_confs=None):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    cv2.rectangle(overlay, (0, 0), (w, 60), (20, 20, 20), -1)
    cv2.putText(overlay, f"t={t_ms/1000:.2f}s",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    cv2.putText(overlay, statut,
                (200, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, couleur_statut, 2)

    barre_y = h - 20
    barre_h = 15
    cv2.rectangle(overlay, (0, barre_y), (w, barre_y + barre_h), (40, 40, 40), -1)

    t_total_ms = max(int(t_fin * 1000), t_ms if t_ms > 0 else 1)
    pos_x = int(w * t_ms / t_total_ms) if t_total_ms > 0 else 0
    cv2.rectangle(overlay, (0, barre_y), (pos_x, barre_y + barre_h), (80, 80, 80), -1)

    zone_x1 = int(w * (t_debut * 1000) / t_total_ms) if t_total_ms > 0 else 0
    zone_x2 = int(w * (t_fin   * 1000) / t_total_ms) if t_total_ms > 0 else 0
    cv2.rectangle(overlay, (zone_x1, barre_y), (zone_x2, barre_y + barre_h), (0, 200, 200), -1)
    cv2.putText(overlay, "ZONE FRELON",
                (zone_x1 + 2, barre_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

    cv2.line(overlay, (pos_x, barre_y - 5), (pos_x, barre_y + barre_h + 5), (0, 0, 255), 2)

    if details:
        y_base = h - 45
        for line in details[:5]:
            cv2.putText(overlay, line,
                        (10, y_base), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (200, 200, 200), 1)
            y_base -= 20

    if historique_confs and len(historique_confs) >= 2:
        gw, gh = 200, 60
        gx, gy = w - gw - 10, 65
        cv2.rectangle(overlay, (gx, gy), (gx + gw, gy + gh), (30, 30, 30), -1)
        cv2.putText(overlay, "conf", (gx + 2, gy + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

        n = min(len(historique_confs), 40)
        confs = historique_confs[-n:]
        step = gw / max(n - 1, 1)

        for i in range(1, len(confs)):
            x1 = int(gx + (i - 1) * step)
            x2 = int(gx + i * step)
            y1 = int(gy + gh - confs[i - 1] * gh)
            y2 = int(gy + gh - confs[i] * gh)
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 200, 100), 1)

        seuil_y = int(gy + gh - SEUIL_DEFAUT * gh)
        cv2.line(overlay, (gx, seuil_y), (gx + gw, seuil_y), (0, 0, 200), 1)

    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    return frame


def sauver_capture(frame, t_ms, test_id, type_ev, raison="", idx_ev=0):
    os.makedirs(CAPTURES_DIR, exist_ok=True)
    img = frame.copy()
    h, w = img.shape[:2]

    couleur = (0, 200, 0) if type_ev == "VRAI" else (0, 0, 200)

    cv2.rectangle(img, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.putText(img, f"[{test_id}] {type_ev} | t={t_ms/1000:.2f}s",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)
    cv2.putText(img, raison,
                (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.rectangle(img, (0, 0), (w - 1, h - 1), couleur, 4)

    fname = f"{CAPTURES_DIR}/{test_id}_{type_ev}_{t_ms}ms_ev{idx_ev}.jpg"
    cv2.imwrite(fname, img)
    return fname


def sauver_capture_live(frame, t_ms, type_ev, raison="", idx_ev=0):
    os.makedirs(LIVE_CAPTURES_DIR, exist_ok=True)
    img = frame.copy()
    h, w = img.shape[:2]

    couleur = (0, 220, 0) if type_ev == "VRAI" else (0, 0, 220)

    cv2.rectangle(img, (0, 0), (w, 55), (20, 20, 20), -1)
    cv2.putText(img, f"[LIVE] {type_ev} | t={t_ms/1000:.2f}s",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, couleur, 2)
    cv2.putText(img, raison,
                (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.rectangle(img, (0, 0), (w - 1, h - 1), couleur, 4)

    fname = f"{LIVE_CAPTURES_DIR}/live_{type_ev}_{t_ms}ms_ev{idx_ev}.jpg"
    cv2.imwrite(fname, img)
    return fname


def sauver_exemple(frame, results, type_det, idx, seuil, class_names):
    if len(exemples[type_det]) >= MAX_EXEMPLES:
        return
    img = frame.copy()
    couleur = {
        "vp": (0, 200, 0),
        "fp": (0, 0, 255),
        "fn": (0, 165, 255),
        "vn": (120, 120, 120)
    }[type_det]
    for b in results.boxes:
        conf = float(b.conf[0])
        if conf < seuil:
            continue
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        cv2.rectangle(img, (x1, y1), (x2, y2), couleur, 2)
        cv2.putText(img, f"{class_names[int(b.cls[0])]} {conf:.2f}",
                    (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, couleur, 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), (20, 20, 20), -1)
    cv2.putText(img, f"{type_det.upper()} | frame={idx}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur, 2)
    os.makedirs("benchmark_examples", exist_ok=True)
    path = f"benchmark_examples/{type_det}_{idx}.jpg"
    cv2.imwrite(path, img)
    exemples[type_det].append(path)

# ─────────────────────────────────────────────────────────────────────────────
# MODE ANNOTATION
# ─────────────────────────────────────────────────────────────────────────────

def annoter_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Impossible d'ouvrir : {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Chargement ({total_frames} frames)...")
    frames_all = []

    while True:
        ret, f = cap.read()
        if not ret:
            break
        frames_all.append(f)
    cap.release()

    print(f"{len(frames_all)} frames.\n")
    print("  O / Espace  -> frelon VISIBLE")
    print("  N / X       -> frelon NON VISIBLE")
    print("  I           -> IGNORER (doute)")
    print("  Z           -> frame precedente")
    print("  Q           -> sauvegarder et quitter\n")

    annotations = {}
    idx = 0

    while idx < len(frames_all):
        frame = frames_all[idx].copy()
        t_ms = int(idx / fps * 1000)
        statut = annotations.get(idx, None)

        if statut is True:
            label, couleur = "VISIBLE [O]", (0, 200, 0)
        elif statut is False:
            label, couleur = "NON VISIBLE [N]", (0, 0, 200)
        elif statut == "ignore":
            label, couleur = "IGNORE [I]", (0, 200, 200)
        else:
            label, couleur = "? Non annote", (0, 165, 255)

        display = cv2.resize(frame, (960, 540))
        cv2.rectangle(display, (0, 0), (960, 55), (30, 30, 30), -1)
        cv2.putText(display, f"Frame {idx}/{len(frames_all)-1}  t={t_ms/1000:.2f}s",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
        cv2.putText(display, label, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.75, couleur, 2)
        progress = int(960 * idx / max(len(frames_all)-1, 1))
        cv2.rectangle(display, (0, 536), (progress, 540), (0, 200, 0), -1)
        annotees = sum(1 for v in annotations.values() if v is not None)
        cv2.putText(display, f"Annotees: {annotees}/{len(frames_all)}",
                    (700, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        cv2.imshow("Annotation -- O=visible  N=non visible  I=ignorer  Z=retour  Q=fin", display)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord('o'), ord('O'), 32):
            annotations[idx] = True
            idx += 1
        elif key in (ord('n'), ord('N'), ord('x'), ord('X')):
            annotations[idx] = False
            idx += 1
        elif key in (ord('i'), ord('I')):
            annotations[idx] = "ignore"
            idx += 1
        elif key in (ord('z'), ord('Z')):
            idx = max(0, idx - 1)
        elif key in (ord('q'), ord('Q')):
            print(f"\nArret frame {idx}.")
            break

    cv2.destroyAllWindows()
    nom_base = os.path.splitext(os.path.basename(video_path))[0]
    output_json = f"annotations_{nom_base}.json"

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({
            "video": video_path,
            "fps": fps,
            "annotations": {str(k): v for k, v in annotations.items()}
        }, f, indent=2, ensure_ascii=False)

    v = sum(1 for x in annotations.values() if x is True)
    nv = sum(1 for x in annotations.values() if x is False)
    ig = sum(1 for x in annotations.values() if x == "ignore")
    print(f"\nSauvegarde : {output_json}")
    print(f"  Visible={v}  Non visible={nv}  Ignores={ig}")

# ─────────────────────────────────────────────────────────────────────────────
# UTILITAIRES
# ─────────────────────────────────────────────────────────────────────────────

def charger_annotations(video_path):
    nom_base = os.path.splitext(os.path.basename(video_path))[0]
    json_path = f"annotations_{nom_base}.json"
    if not os.path.exists(json_path):
        return None, None
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    if "annotations" in data:
        return {int(k): v for k, v in data["annotations"].items()}, data.get("fps", 25)
    return {int(k): v for k, v in data.items()}, 25


def extraire_frames(video_path, max_frames=FRAMES_MAX, sample_every=SAMPLE_EVERY):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  Impossible : {video_path}")
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  {os.path.basename(video_path)} -- {total}fr | {fps:.1f}fps | {total/fps:.1f}s")
    frames, idx = [], 0
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % sample_every == 0:
            frames.append((idx, frame.copy()))
        idx += 1
    cap.release()
    print(f"  {len(frames)} frames extraites")
    return frames


def detect_vvel_results(results, class_names, seuil):
    detections = []
    for b in results.boxes:
        cls_id = int(b.cls[0])
        conf = float(b.conf[0])
        nom = class_names[cls_id]
        if nom != "vvel":
            continue
        if conf < seuil:
            continue
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        detections.append({
            "bbox": (x1, y1, x2, y2),
            "conf": conf,
            "cx": cx,
            "cy": cy
        })
    detections.sort(key=lambda d: d["conf"], reverse=True)
    return detections


def calcul_stats_live_review(frames_data, annotations):
    vp = fp = fn = vn = 0
    for idx, d in frames_data.items():
        ann = annotations.get(idx, None)
        if ann is None or ann == "ignore":
            continue
        pred = d["pred"]
        if ann is True and pred:
            vp += 1
        elif ann is True and not pred:
            fn += 1
        elif ann is False and pred:
            fp += 1
        elif ann is False and not pred:
            vn += 1

    precision = vp / (vp + fp) if (vp + fp) else 0.0
    rappel = vp / (vp + fn) if (vp + fn) else 0.0
    f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) else 0.0

    return {
        "vp": vp,
        "fp": fp,
        "fn": fn,
        "vn": vn,
        "precision": precision,
        "rappel": rappel,
        "f1": f1
    }


def draw_live_review_panel(frame, idx, total, detections, annotation, stats,
                           t5_ok, t7_ok, t7_reason,
                           nb_det_total, nb_events_t5, nb_events_t7,
                           seuil, analyse_1_sur, infer_moy_ms):
    h, w = frame.shape[:2]
    panel_w = 430
    canvas = np.zeros((h, w + panel_w, 3), dtype=np.uint8)
    canvas[:, :w] = frame

    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        conf = d["conf"]
        color = (0, 255, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            f"vvel {conf:.2f}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    x0 = w + 20

    cv2.putText(canvas, f"FRAME : {idx}/{total-1}",
                (x0, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    txt = "NON ANNOTE"
    color = (180,180,180)
    if annotation is True:
        txt = "VRAI FRELON"
        color = (0,255,0)
    elif annotation is False:
        txt = "PAS FRELON"
        color = (0,0,255)
    elif annotation == "ignore":
        txt = "IGNORE"
        color = (0,165,255)

    cv2.putText(canvas, txt,
                (x0, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)

    y = 145
    lines = [
        f"Detections YOLO : {nb_det_total}",
        f"T5 events       : {nb_events_t5}",
        f"T7 events       : {nb_events_t7}",
        f"Seuil           : {seuil:.2f}",
        f"Analyse 1/{analyse_1_sur}",
        f"Infer moy       : {infer_moy_ms:.0f} ms",
        "",
        f"VP : {stats['vp']}",
        f"FP : {stats['fp']}",
        f"FN : {stats['fn']}",
        f"VN : {stats['vn']}",
        "",
        f"Precision : {stats['precision']:.2f}",
        f"Rappel    : {stats['rappel']:.2f}",
        f"F1-score  : {stats['f1']:.2f}",
        "",
        f"TEST5 : {'OK' if t5_ok else 'NO'}",
        f"TEST7 : {'OK' if t7_ok else 'NO'}",
    ]

    for line in lines:
        cv2.putText(canvas, line,
                    (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220,220,220), 2)
        y += 28

    y += 10
    cv2.putText(canvas, "Raison T7 :", (x0, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,220,220), 2)
    y += 26

    for l in decouper_texte(t7_reason, 40)[:3]:
        cv2.putText(canvas, l,
                    (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)
        y += 20

    y += 15
    controls = [
        "SPACE = pause/play",
        "v = vrai",
        "f = faux",
        "i = ignore",
        "<- -> = navigation",
        "s = save",
        "r = reset buffers",
        "q = quit"
    ]

    for c in controls:
        cv2.putText(canvas, c,
                    (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150,150,150), 1)
        y += 24

    return canvas


def decouper_texte(txt, largeur=40):
    mots = str(txt).split()
    lignes = []
    cur = ""
    for m in mots:
        if len(cur) + len(m) + 1 <= largeur:
            cur = f"{cur} {m}".strip()
        else:
            lignes.append(cur)
            cur = m
    if cur:
        lignes.append(cur)
    return lignes

# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 & 2 — Precision / Rappel
# ─────────────────────────────────────────────────────────────────────────────

def test_precision_rappel(model, frames_all, config,
                          annotations=None, t_debut=None, t_fin=None, fps=25):
    class_names = config['class_names']
    resultats = {}
    mode_annot = annotations is not None
    print(f"\n Test 1 & 2 -- Precision / Rappel ({'annotations' if mode_annot else 'timestamps'})")

    for seuil in SEUILS:
        vp = fp = fn = vn = 0
        for idx, frame in frames_all:
            if mode_annot:
                visible = annotations.get(idx, None)
                if visible is None or visible == "ignore":
                    continue
            else:
                visible = (t_debut <= idx / fps <= t_fin)

            results = model(frame, verbose=False)[0]
            vvel_det = any(
                class_names[int(b.cls[0])] == "vvel" and float(b.conf[0]) >= seuil
                for b in results.boxes
            )

            if visible and vvel_det:
                vp += 1
                td = "vp"
            elif visible and not vvel_det:
                fn += 1
                td = "fn"
            elif not visible and vvel_det:
                fp += 1
                td = "fp"
            else:
                vn += 1
                td = "vn"

            if seuil == SEUIL_DEFAUT and random.random() < 0.15:
                sauver_exemple(frame, results, td, idx, seuil, class_names)

        precision = vp / (vp + fp) if (vp + fp) > 0 else 0.0
        rappel = vp / (vp + fn) if (vp + fn) > 0 else 0.0
        f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) > 0 else 0.0
        specificite = vn / (vn + fp) if (vn + fp) > 0 else 0.0

        resultats[seuil] = {
            "vp": vp, "fp": fp, "fn": fn, "vn": vn,
            "precision": precision, "rappel": rappel,
            "f1": f1, "specificite": specificite,
            "mode": "annotations" if mode_annot else "timestamps"
        }
        print(f"  seuil={seuil:.2f} | VP={vp:3d} FP={fp:3d} FN={fn:3d} VN={vn:3d} | "
              f"P={precision:.2f} R={rappel:.2f} F1={f1:.2f}")
    return resultats

# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — Performance temporelle
# ─────────────────────────────────────────────────────────────────────────────

def test_performance(model, frames, n_mesures=50):
    print(f"\n Test 3 -- Performance ({n_mesures} mesures)")
    temps = []
    for _, frame in frames[:n_mesures]:
        t0 = time.perf_counter()
        model(frame, verbose=False)
        temps.append((time.perf_counter() - t0) * 1000)
    moy = np.mean(temps)
    med = np.median(temps)
    tmin = np.min(temps)
    tmax = np.max(temps)
    p95 = np.percentile(temps, 95)
    print(f"  PC  -- moy={moy:.0f}ms med={med:.0f}ms min={tmin:.0f}ms max={tmax:.0f}ms p95={p95:.0f}ms")
    print(f"  Pi4 -- moy~{moy*2.5:.0f}ms p95~{p95*2.5:.0f}ms")
    return {
        "temps_ms": temps, "moy": moy, "med": med, "min": tmin, "max": tmax, "p95": p95,
        "pi_moy": moy * 2.5, "pi_p95": p95 * 2.5, "n": len(temps),
        "det_5s_pc": 5000 / moy, "det_5s_pi": 5000 / (moy * 2.5)
    }

# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — Faux positifs non-cibles
# ─────────────────────────────────────────────────────────────────────────────

def test_faux_positifs(model, frames_neutres, config):
    print(f"\n Test 4 -- Faux positifs sur {len(frames_neutres)} frames non-cibles")
    class_names = config['class_names']
    compteurs = {n: 0 for n in class_names}
    compteurs["aucune"] = 0
    total = len(frames_neutres)

    for _, frame in frames_neutres:
        dets = []
        for b in model(frame, verbose=False)[0].boxes:
            cls_id = int(b.cls[0])
            conf = float(b.conf[0])
            nom = class_names[cls_id]
            if conf >= SEUIL_DEFAUT:
                dets.append(nom)
                compteurs[nom] = compteurs.get(nom, 0) + 1
        if not dets:
            compteurs["aucune"] += 1

    vvel_fp = compteurs.get("vvel", 0)
    taux_fp = vvel_fp / total if total > 0 else 0.0
    print(f"  Faux positifs vvel : {vvel_fp} ({taux_fp*100:.1f}%)")
    return {"total": total, "vvel_fp": vvel_fp, "taux_fp": taux_fp, "compteurs": compteurs}

# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — NOUVELLE VERSION
# ─────────────────────────────────────────────────────────────────────────────

def test_evenementiel(model, video_path, config, t_debut, t_fin,
                      window_ms=WINDOW_MS, min_detections=MIN_DETECTIONS,
                      seuil=SEUIL_DEFAUT, cooldown_ms=COOLDOWN_MS,
                      display=True, annotations=None, fps_annotations=None):
    print(f"\n Test 5 -- Robustesse temporelle evenementielle [nouvelle logique]")
    print(f"   Fenetre={window_ms}ms | Min det.={min_detections} | Seuil={seuil}")
    print(f"   Verite terrain : {'annotations' if annotations is not None else 'fenetre temporelle'}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    fps_ref = fps_annotations if fps_annotations is not None else fps
    class_names = config['class_names']

    historique = deque()
    evenements = []
    t_premiere_confirm = None
    derniere_confirm_ms = -cooldown_ms
    detections_zone = []
    historique_confs = []
    frame_idx = 0
    captures_t5 = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_ms = int(frame_idx / fps * 1000)
        frame_disp = frame.copy()

        if annotations is not None:
            frame_idx_annot = int(t_ms / 1000 * fps_ref)
            dans_zone = (annotations.get(frame_idx_annot, None) is True)
        else:
            dans_zone = (t_debut * 1000) <= t_ms <= (t_fin * 1000)

        detections = []
        if frame_idx % SAMPLE_EVERY == 0:
            results = model(frame, verbose=False)[0]
            detections = detect_vvel_results(results, class_names, seuil)

            for d in detections:
                historique.append(t_ms)
                historique_confs.append(d["conf"])
                if dans_zone:
                    detections_zone.append(d["conf"])

                x1, y1, x2, y2 = d["bbox"]
                cv2.rectangle(frame_disp, (x1, y1), (x2, y2), (0, 255, 100), 3)
                cv2.putText(frame_disp, f"vvel {d['conf']:.2f}",
                            (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)

        while historique and (t_ms - historique[0] > window_ms):
            historique.popleft()

        statut_txt = "EN ATTENTE"
        couleur_st = (150, 150, 150)
        if len(historique) >= min_detections:
            statut_txt = f"FENETRE: {len(historique)} det."
            couleur_st = (0, 200, 200)

        if len(historique) >= min_detections and t_ms - derniere_confirm_ms >= cooldown_ms:
            est_vrai = dans_zone
            ev = {"t_ms": t_ms, "type": "vrai" if est_vrai else "faux", "n_detections": len(historique)}
            evenements.append(ev)
            derniere_confirm_ms = t_ms
            if est_vrai and t_premiere_confirm is None:
                t_premiere_confirm = t_ms

            statut_txt = "VRAI EVENEMENT !" if est_vrai else "FAUX POSITIF"
            couleur_st = (0, 200, 0) if est_vrai else (0, 0, 220)

            frame_capture = cv2.resize(frame_disp, (DISPLAY_W, DISPLAY_H))
            raison = f"{len(historique)} det. dans {window_ms}ms"
            cap_path = sauver_capture(frame_capture, t_ms, "T5",
                                      "VRAI" if est_vrai else "FAUX", raison, len(evenements))
            captures_t5.append({"path": cap_path, "t_ms": t_ms, "type": "vrai" if est_vrai else "faux"})
            print(f"  [{t_ms:6d}ms] {'OK VRAI' if est_vrai else 'FAUX'} -- {len(historique)} det. -> {cap_path}")

        if display:
            mode_vt = "annot" if annotations is not None else "temps"
            details = [
                f"Historique fenetre: {len(historique)}/{min_detections}",
                f"Detections zone: {len(detections_zone)} [{mode_vt}]",
                f"Seuil: {seuil}"
            ]
            frame_show = cv2.resize(frame_disp, (DISPLAY_W, DISPLAY_H))
            frame_show = dessiner_hud(frame_show, t_ms, t_debut, t_fin,
                                      statut_txt, couleur_st, details, historique_confs)
            cv2.imshow("Test 5 -- Fenetre glissante (Q=quitter)", frame_show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        frame_idx += 1

    cap.release()
    if display:
        cv2.destroyAllWindows()

    vrais = [e for e in evenements if e["type"] == "vrai"]
    faux = [e for e in evenements if e["type"] == "faux"]
    duree_tracking_ms = 0
    if len(vrais) >= 2:
        duree_tracking_ms = vrais[-1]["t_ms"] - vrais[0]["t_ms"]
    elif len(vrais) == 1:
        duree_tracking_ms = window_ms
    trous = sum(1 for i in range(1, len(vrais)) if vrais[i]["t_ms"] - vrais[i - 1]["t_ms"] > window_ms)
    conf_moy = float(np.mean(detections_zone)) if detections_zone else 0.0
    conf_min = float(np.min(detections_zone)) if detections_zone else 0.0
    conf_max = float(np.max(detections_zone)) if detections_zone else 0.0
    delai = ((t_premiere_confirm - t_debut * 1000) if t_premiere_confirm is not None else None)

    print(f"\n  Resultat : {'DETECTE' if vrais else 'NON DETECTE'}")
    if delai is not None:
        print(f"  Delai : {delai:.0f}ms")
    print(f"  Vrais / Faux : {len(vrais)} / {len(faux)}")
    print(f"  Captures sauvegardees : {len(captures_t5)} dans {CAPTURES_DIR}/")

    return {
        "evenement_detecte": len(vrais) > 0,
        "t_premiere_confirm": t_premiere_confirm,
        "delai_ms": delai,
        "vrais": len(vrais),
        "faux": len(faux),
        "duree_tracking_ms": duree_tracking_ms,
        "trous": trous,
        "conf_moy": conf_moy,
        "conf_min": conf_min,
        "conf_max": conf_max,
        "n_detections_zone": len(detections_zone),
        "window_ms": window_ms,
        "min_detections": min_detections,
        "seuil": seuil,
        "evenements": evenements,
        "captures": captures_t5
    }

# ─────────────────────────────────────────────────────────────────────────────
# TEST 6 — DeepSORT
# ─────────────────────────────────────────────────────────────────────────────

def test_deepsort(model, video_path, config, t_debut, t_fin,
                  display=True, annotations=None, fps_annotations=None):
    print(f"\n Test 6 -- DeepSORT Tracking")
    print(f"   Max age={DEEPSORT_MAX_AGE} | Min hits={DEEPSORT_MIN_HITS} | Duree min={DUREE_MIN_TRACK_MS}ms")
    print(f"   Verite terrain : {'annotations' if annotations is not None else 'fenetre temporelle'}")

    try:
        from deep_sort_realtime.deepsort_tracker import DeepSort
    except ImportError:
        print("  DeepSORT non installe : pip install deep-sort-realtime")
        return None

    def couleur_track(tid, palette):
        try:
            idx = int(tid) % len(palette)
        except (ValueError, TypeError):
            idx = abs(hash(str(tid))) % len(palette)
        return palette[idx]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    fps_ref = fps_annotations if fps_annotations is not None else fps
    class_names = config['class_names']
    tracker = DeepSort(max_age=DEEPSORT_MAX_AGE, n_init=DEEPSORT_MIN_HITS)

    track_memory = {}
    id_switches = 0
    frame_idx = 0
    prev_ids = set()
    captures_t6 = []
    historique_confs = []

    palette = [
        (255, 100, 0), (0, 200, 255), (200, 0, 255), (0, 255, 100),
        (255, 200, 0), (100, 0, 255), (0, 100, 255), (255, 0, 100)
    ]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_ms = int(frame_idx / fps * 1000)
        frame_disp = frame.copy()

        if annotations is not None:
            frame_idx_annot = int(t_ms / 1000 * fps_ref)
            dans_zone = (annotations.get(frame_idx_annot, None) is True)
        else:
            dans_zone = (t_debut * 1000) <= t_ms <= (t_fin * 1000)

        if frame_idx % SAMPLE_EVERY == 0:
            results = model(frame, verbose=False)[0]
            detections = []

            for b in results.boxes:
                cls_id = int(b.cls[0])
                conf = float(b.conf[0])
                nom = class_names[cls_id]

                if nom == "vvel" and conf >= SEUIL_DEFAUT:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "vvel"))
                    historique_confs.append(conf)

            tracks = tracker.update_tracks(detections, frame=frame)
            current_ids = set()

            for track in tracks:
                if not track.is_confirmed():
                    continue

                tid = track.track_id
                bbox = track.to_ltrb()
                x1, y1, x2, y2 = map(int, bbox)
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                current_ids.add(tid)

                col = couleur_track(tid, palette)

                if tid not in track_memory:
                    track_memory[tid] = {
                        "first_ms": t_ms,
                        "last_ms": t_ms,
                        "confs": [],
                        "positions": [(cx, cy)],
                        "frames_vvel": 1,
                        "dans_zone": dans_zone,
                        "ann_true": 1 if dans_zone else 0,
                        "ann_false": 1 if dans_zone is False else 0
                    }
                else:
                    tm = track_memory[tid]
                    tm["last_ms"] = t_ms
                    tm["frames_vvel"] += 1
                    tm["positions"].append((cx, cy))

                    if dans_zone is True:
                        tm["ann_true"] += 1
                        tm["dans_zone"] = True
                    elif dans_zone is False:
                        tm["ann_false"] += 1

                    track_conf = None
                    for b in results.boxes:
                        if class_names[int(b.cls[0])] == "vvel" and float(b.conf[0]) >= SEUIL_DEFAUT:
                            track_conf = float(b.conf[0])
                            break
                    if track_conf is not None:
                        tm["confs"].append(track_conf)

                tm = track_memory[tid]
                cv2.rectangle(frame_disp, (x1, y1), (x2, y2), col, 3)
                cv2.putText(frame_disp, f"ID#{tid}",
                            (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, col, 2)

                positions = tm["positions"]
                for i in range(1, len(positions)):
                    cv2.line(frame_disp,
                             (int(positions[i - 1][0]), int(positions[i - 1][1])),
                             (int(positions[i][0]), int(positions[i][1])),
                             col, 2)

            lost = prev_ids - current_ids
            appeared = current_ids - prev_ids
            if lost and appeared:
                id_switches += min(len(lost), len(appeared))
            prev_ids = current_ids

        n_tracks_actifs = len(prev_ids)
        statut_txt = f"Tracks actifs: {n_tracks_actifs}" if n_tracks_actifs > 0 else "Aucun track"
        couleur_st = (0, 200, 0) if (dans_zone and n_tracks_actifs > 0) else (150, 150, 150)

        if display:
            mode_vt = "annot" if annotations is not None else "temps"
            details = [
                f"Tracks totaux : {len(track_memory)}",
                f"ID switches   : {id_switches}",
                f"Dans zone [{mode_vt}] : {'OUI' if dans_zone else 'NON'}"
            ]
            frame_show = cv2.resize(frame_disp, (DISPLAY_W, DISPLAY_H))
            frame_show = dessiner_hud(frame_show, t_ms, t_debut, t_fin,
                                      statut_txt, couleur_st, details, historique_confs)
            cv2.imshow("Test 6 -- DeepSORT Tracking (Q=quitter)", frame_show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        frame_idx += 1

    cap.release()
    if display:
        cv2.destroyAllWindows()

    tracks_valides = []
    tracks_faux = []
    tracks_trop_courts = []

    for tid, tm in track_memory.items():
        duree_ms = tm["last_ms"] - tm["first_ms"]
        conf_moy = float(np.mean(tm["confs"])) if tm["confs"] else 0.0

        total_ann = tm["ann_true"] + tm["ann_false"]
        ratio_true = (tm["ann_true"] / total_ann) if total_ann > 0 else 0.0

        positions = tm["positions"]
        stabilite_px = float(np.std([p[0] for p in positions]) + np.std([p[1] for p in positions])) if len(positions) >= 2 else 0.0

        tm["duree_ms"] = duree_ms
        tm["conf_moy"] = conf_moy
        tm["stabilite_px"] = stabilite_px
        tm["ratio_true"] = ratio_true

        if duree_ms < DUREE_MIN_TRACK_MS:
            tracks_trop_courts.append(tid)
        elif ratio_true >= 0.5:
            tracks_valides.append(tid)
        else:
            tracks_faux.append(tid)

    print(f"\n  Tracks totaux : {len(track_memory)}")
    print(f"  Valides (zone+duree+annotations) : {len(tracks_valides)}")
    print(f"  Faux (hors annotations)          : {len(tracks_faux)}")
    print(f"  Trop courts                      : {len(tracks_trop_courts)}")
    print(f"  ID switches                      : {id_switches}")

    return {
        "n_tracks_total": len(track_memory),
        "n_tracks_valides": len(tracks_valides),
        "n_tracks_faux": len(tracks_faux),
        "n_tracks_trop_courts": len(tracks_trop_courts),
        "id_switches": id_switches,
        "tracks_valides_ids": tracks_valides,
        "tracks_faux_ids": tracks_faux,
        "track_memory": track_memory,
        "detection_confirmee": len(tracks_valides) > 0,
        "captures": captures_t6
    }

# ─────────────────────────────────────────────────────────────────────────────
# TEST 7 — NOUVELLE VERSION
# ─────────────────────────────────────────────────────────────────────────────

def test_scoring_pro(model, video_path, config, t_debut, t_fin,
                     display=True, annotations=None, fps_annotations=None):
    print(f"\n Test 7 -- Scoring evenementiel pro [nouvelle logique]")
    print(f"   Fenetre={PRO_WINDOW_MS}ms | Duree min={PRO_DUREE_MIN_MS}ms "
          f"| Gap max={PRO_GAP_MAX_MS}ms | Conf moy min={PRO_CONF_MOY_MIN}")
    print(f"   Verite terrain : {'annotations' if annotations is not None else 'fenetre temporelle'}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    fps_ref = fps_annotations if fps_annotations is not None else fps
    class_names = config['class_names']
    historique = deque()
    evenements = []
    dernier_ev_ms = -PRO_WINDOW_MS * 3
    t_premier_ok = None
    frame_idx = 0
    captures_t7 = []
    historique_confs = []

    def evaluer_fenetre(hist_window):
        if not hist_window:
            return False, "vide"
        duree = hist_window[-1][0] - hist_window[0][0]
        if duree < PRO_DUREE_MIN_MS:
            return False, f"duree {duree}ms<{PRO_DUREE_MIN_MS}ms"
        conf_moy = np.mean([d[1] for d in hist_window])
        if conf_moy < PRO_CONF_MOY_MIN:
            return False, f"conf_moy {conf_moy:.2f}<{PRO_CONF_MOY_MIN}"
        for i in range(1, len(hist_window)):
            gap = hist_window[i][0] - hist_window[i - 1][0]
            if gap > PRO_GAP_MAX_MS:
                return False, f"trou {gap}ms>{PRO_GAP_MAX_MS}ms"
        if len(hist_window) >= 3:
            xs = [d[2] for d in hist_window if d[2] is not None]
            ys = [d[3] for d in hist_window if d[3] is not None]
            if xs and ys:
                dispersion = np.std(xs) + np.std(ys)
                if dispersion > PRO_DISP_MAX_PX:
                    return False, f"zone instable {dispersion:.0f}px"
        return True, f"duree={hist_window[-1][0]-hist_window[0][0]}ms conf={np.mean([d[1] for d in hist_window]):.2f}"

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t_ms = int(frame_idx / fps * 1000)
        frame_disp = frame.copy()

        if annotations is not None:
            frame_idx_annot = int(t_ms / 1000 * fps_ref)
            dans_zone = (annotations.get(frame_idx_annot, None) is True)
        else:
            dans_zone = (t_debut * 1000) <= t_ms <= (t_fin * 1000)

        if frame_idx % SAMPLE_EVERY == 0:
            results = model(frame, verbose=False)[0]
            detections = detect_vvel_results(results, class_names, PRO_SEUIL_CONF)
            for d in detections:
                historique.append((t_ms, d["conf"], d["cx"], d["cy"]))
                historique_confs.append(d["conf"])
                x1, y1, x2, y2 = d["bbox"]
                cv2.rectangle(frame_disp, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
                cv2.putText(frame_disp, f"vvel {d['conf']:.2f}",
                            (int(x1), max(20, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        while historique and (t_ms - historique[0][0] > PRO_WINDOW_MS):
            historique.popleft()

        hist_window = list(historique)
        ok, raison = evaluer_fenetre(hist_window)

        statut_txt = "En analyse..."
        couleur_st = (100, 100, 100)
        if hist_window:
            duree_actuelle = hist_window[-1][0] - hist_window[0][0] if len(hist_window) > 1 else 0
            statut_txt = f"Buf: {len(hist_window)} pts | {duree_actuelle}ms"
            couleur_st = (0, 180, 200)
        if ok:
            statut_txt = "CRITERES OK"
            couleur_st = (0, 255, 100)

        if ok and t_ms - dernier_ev_ms >= PRO_WINDOW_MS:
            est_vrai = dans_zone
            evenements.append({"t_ms": t_ms, "type": "vrai" if est_vrai else "faux", "raison": raison})
            dernier_ev_ms = t_ms
            if est_vrai and t_premier_ok is None:
                t_premier_ok = t_ms

            statut_txt = "VRAI DECLENCHEMENT !" if est_vrai else "FAUX DECLENCHEMENT !"
            couleur_st = (0, 220, 0) if est_vrai else (0, 0, 220)

            for d in hist_window:
                cv2.circle(frame_disp, (int(d[2]), int(d[3])), 6, (0, 255, 200), -1)

            frame_capture = cv2.resize(frame_disp, (DISPLAY_W, DISPLAY_H))
            cap_path = sauver_capture(frame_capture, t_ms, "T7",
                                      "VRAI" if est_vrai else "FAUX",
                                      raison, len(evenements))
            captures_t7.append({"path": cap_path, "t_ms": t_ms, "type": "vrai" if est_vrai else "faux"})
            print(f"  [{t_ms:6d}ms] {'VRAI' if est_vrai else 'FAUX'} -- {raison} -> {cap_path}")

        if display:
            n_buf = len(hist_window)
            duree_buf = (hist_window[-1][0] - hist_window[0][0]) if len(hist_window) > 1 else 0
            mode_vt = "annot" if annotations is not None else "temps"
            details = [
                f"Buffer: {n_buf} pts | duree: {duree_buf}ms/{PRO_DUREE_MIN_MS}ms",
                f"Raison courante: {raison[:50]}",
                f"Zone [{mode_vt}]: {'OUI' if dans_zone else 'NON'}"
            ]
            frame_show = cv2.resize(frame_disp, (DISPLAY_W, DISPLAY_H))
            frame_show = dessiner_hud(frame_show, t_ms, t_debut, t_fin,
                                      statut_txt, couleur_st, details, historique_confs)
            cv2.imshow("Test 7 -- Scoring pro (Q=quitter)", frame_show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        frame_idx += 1

    cap.release()
    if display:
        cv2.destroyAllWindows()

    vrais = [e for e in evenements if e["type"] == "vrai"]
    faux = [e for e in evenements if e["type"] == "faux"]
    delai = ((t_premier_ok - t_debut * 1000) if t_premier_ok is not None else None)

    print(f"\n  Vrais : {len(vrais)} | Faux : {len(faux)}")
    if delai is not None:
        print(f"  Delai : {delai:.0f}ms")
    print(f"  Captures : {len(captures_t7)} dans {CAPTURES_DIR}/")

    return {
        "detection_confirmee": len(vrais) > 0,
        "vrais": len(vrais),
        "faux": len(faux),
        "delai_ms": delai,
        "evenements": evenements,
        "captures": captures_t7,
        "parametres": {
            "seuil_conf": PRO_SEUIL_CONF,
            "duree_min_ms": PRO_DUREE_MIN_MS,
            "window_ms": PRO_WINDOW_MS,
            "gap_max_ms": PRO_GAP_MAX_MS,
            "conf_moy_min": PRO_CONF_MOY_MIN
        }
    }

# ─────────────────────────────────────────────────────────────────────────────
# MODE LIVE — NOUVEAU
# ─────────────────────────────────────────────────────────────────────────────

def analyser_source_live(source,
                         model,
                         config,
                         analyse_1_sur=6,
                         seuil_live=0.30,
                         window_ms=2000,
                         min_detections=3,
                         cooldown_ms=3000,
                         pro_window_ms=3000,
                         pro_gap_max_ms=500,
                         pro_duree_min_ms=1500,
                         pro_conf_moy_min=0.55,
                         display=True,
                         save_events=True):
    print("\n MODE LIVE -- Analyse temps reel")
    print(f"   Source             : {source}")
    print(f"   Analyse 1 frame /N : {analyse_1_sur}")
    print(f"   Seuil YOLO live    : {seuil_live}")
    print(f"   T5 fenetre         : {window_ms}ms / min {min_detections} detections")
    print(f"   T7 pro             : duree>={pro_duree_min_ms}ms | gap<={pro_gap_max_ms}ms | conf_moy>={pro_conf_moy_min}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ Impossible d'ouvrir la source : {source}")
        return None

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    is_file = total_frames > 0

    print(f"   FPS source         : {fps_src:.1f}")
    print(f"   Type               : {'fichier video' if is_file else 'camera/flux live'}")
    print("   Commandes          : Q=quitter | ESPACE=pause | S=capture | R=reset buffers")

    class_names = config['class_names']

    historique_t5 = deque()
    historique_t7 = deque()
    historique_confs = []

    last_boxes_live = []
    frame_idx = 0
    nb_detections = 0
    nb_events_t5 = 0
    nb_events_t7 = 0
    last_confirm_t5_ms = -cooldown_ms
    last_confirm_t7_ms = -pro_window_ms
    start_perf = time.perf_counter()
    infer_times_ms = []
    captures = []

    def evaluer_fenetre_pro(hist_window):
        if not hist_window:
            return False, "vide"
        duree = hist_window[-1][0] - hist_window[0][0]
        if duree < pro_duree_min_ms:
            return False, f"duree {duree}ms<{pro_duree_min_ms}ms"
        conf_moy = float(np.mean([d[1] for d in hist_window]))
        if conf_moy < pro_conf_moy_min:
            return False, f"conf_moy {conf_moy:.2f}<{pro_conf_moy_min:.2f}"
        for i in range(1, len(hist_window)):
            gap = hist_window[i][0] - hist_window[i - 1][0]
            if gap > pro_gap_max_ms:
                return False, f"gap {gap}ms>{pro_gap_max_ms}ms"
        if len(hist_window) >= 3:
            xs = [d[2] for d in hist_window]
            ys = [d[3] for d in hist_window]
            dispersion = float(np.std(xs) + np.std(ys))
            if dispersion > PRO_DISP_MAX_PX:
                return False, f"dispersion {dispersion:.0f}px>{PRO_DISP_MAX_PX}"
        return True, f"ok duree={duree}ms conf={conf_moy:.2f}"

    while True:
        loop_t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        t_ms = int(frame_idx / fps_src * 1000) if is_file else int((time.perf_counter() - start_perf) * 1000)
        frame_disp = frame.copy()

        current_live_boxes = []

        if frame_idx % analyse_1_sur == 0:
            inf_t0 = time.perf_counter()
            results = model(frame, verbose=False)[0]
            infer_times_ms.append((time.perf_counter() - inf_t0) * 1000)

            current_live_boxes = []
            detections = detect_vvel_results(results, class_names, seuil_live)

            for d in detections:
                nb_detections += 1
                x1, y1, x2, y2 = d["bbox"]
                conf = d["conf"]
                cx = d["cx"]
                cy = d["cy"]
                current_live_boxes.append((x1, y1, x2, y2, conf, cx, cy))

                historique_t5.append(t_ms)
                historique_t7.append((t_ms, conf, cx, cy))
                historique_confs.append(conf)

            last_boxes_live = current_live_boxes

        while historique_t5 and (t_ms - historique_t5[0] > window_ms):
            historique_t5.popleft()

        while historique_t7 and (t_ms - historique_t7[0][0] > pro_window_ms):
            historique_t7.popleft()

        for (x1, y1, x2, y2, conf, cx, cy) in last_boxes_live:
            cv2.rectangle(frame_disp, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame_disp, f"VVEL {conf:.2f}",
                        (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        statut_txt = "SURVEILLANCE"
        couleur_st = (170, 170, 170)
        details = []

        if len(historique_t5) >= min_detections:
            statut_txt = f"T5 PRE-ALERTE ({len(historique_t5)})"
            couleur_st = (0, 200, 200)

        if len(historique_t5) >= min_detections and (t_ms - last_confirm_t5_ms >= cooldown_ms):
            nb_events_t5 += 1
            last_confirm_t5_ms = t_ms
            statut_txt = "T5 EVENEMENT"
            couleur_st = (0, 220, 255)
            raison = f"T5: {len(historique_t5)} det dans {window_ms}ms"
            print(f"[{t_ms:6d}ms] T5 -> {raison}")

        ok_t7, raison_t7 = evaluer_fenetre_pro(list(historique_t7))
        if ok_t7:
            statut_txt = "T7 CRITERES OK"
            couleur_st = (0, 255, 100)

        if ok_t7 and (t_ms - last_confirm_t7_ms >= pro_window_ms):
            nb_events_t7 += 1
            last_confirm_t7_ms = t_ms
            statut_txt = "DECLENCHEMENT PRO"
            couleur_st = (0, 220, 0)

            for d in list(historique_t7):
                cv2.circle(frame_disp, (int(d[2]), int(d[3])), 5, (0, 255, 200), -1)

            raison = f"T7: {raison_t7}"
            print(f"[{t_ms:6d}ms] ✅ DECLENCHEMENT PRO -> {raison}")

            if save_events:
                cap_img = cv2.resize(frame_disp, (DISPLAY_W, DISPLAY_H))
                path = sauver_capture_live(cap_img, t_ms, "VRAI", raison, nb_events_t7)
                captures.append({"path": path, "t_ms": t_ms, "type": "vrai", "raison": raison})

        moy_inf = float(np.mean(infer_times_ms[-20:])) if infer_times_ms else 0.0
        fps_aff = 1000.0 / moy_inf if moy_inf > 0 else 0.0

        details.append(f"Detections YOLO : {nb_detections}")
        details.append(f"T5 buffer      : {len(historique_t5)}/{min_detections}")
        details.append(f"T7 buffer      : {len(historique_t7)} pts")
        details.append(f"Infer moy      : {moy_inf:.0f}ms  (~{fps_aff:.1f} inf/s)")

        if display:
            frame_show = cv2.resize(frame_disp, (DISPLAY_W, DISPLAY_H))
            t_fin_visu = max(20.0, (t_ms / 1000.0) + 1.0)
            frame_show = dessiner_hud(frame_show, t_ms, 0, t_fin_visu,
                                      statut_txt, couleur_st, details, historique_confs)

            cv2.putText(frame_show, f"T5 ev: {nb_events_t5}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
            cv2.putText(frame_show, f"T7 ev: {nb_events_t7}",
                        (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)
            cv2.putText(frame_show, f"Analyse 1/{analyse_1_sur}",
                        (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

            cv2.imshow("LIVE vespCV -- Q quitter | ESPACE pause | S capture | R reset", frame_show)

            if is_file:
                delay = max(1, int(1000 / max(fps_src, 1)))
                elapsed_ms = (time.perf_counter() - loop_t0) * 1000
                wait_ms = max(1, delay - int(elapsed_ms))
            else:
                wait_ms = 1

            key = cv2.waitKey(wait_ms) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                print("⏸ Pause")
                while True:
                    k2 = cv2.waitKey(100) & 0xFF
                    if k2 == ord(' '):
                        break
                    elif k2 == ord('q'):
                        cap.release()
                        cv2.destroyAllWindows()
                        return {
                            "detections": nb_detections,
                            "events_t5": nb_events_t5,
                            "events_t7": nb_events_t7,
                            "infer_moy_ms": moy_inf,
                            "captures": captures
                        }
            elif key == ord('s'):
                os.makedirs(LIVE_CAPTURES_DIR, exist_ok=True)
                snap = cv2.resize(frame_disp, (DISPLAY_W, DISPLAY_H))
                snap_path = os.path.join(LIVE_CAPTURES_DIR, f"snapshot_{t_ms}ms.jpg")
                cv2.imwrite(snap_path, snap)
                print(f"📸 Snapshot : {snap_path}")
            elif key == ord('r'):
                historique_t5.clear()
                historique_t7.clear()
                historique_confs.clear()
                print("🔄 Buffers reset")
        else:
            if is_file:
                delay = max(0, 1.0 / max(fps_src, 1) - (time.perf_counter() - loop_t0))
                if delay > 0:
                    time.sleep(delay)

        frame_idx += 1

    cap.release()
    if display:
        cv2.destroyAllWindows()

    moy_inf = float(np.mean(infer_times_ms)) if infer_times_ms else 0.0
    p95_inf = float(np.percentile(infer_times_ms, 95)) if infer_times_ms else 0.0

    print("=" * 60)
    print("FIN MODE LIVE")
    print(f"Detections YOLO : {nb_detections}")
    print(f"Evenements T5   : {nb_events_t5}")
    print(f"Evenements T7   : {nb_events_t7}")
    print(f"Inference moy   : {moy_inf:.1f} ms")
    print(f"Inference p95   : {p95_inf:.1f} ms")
    print(f"Captures live   : {len(captures)}")
    print("=" * 60)

    return {
        "detections": nb_detections,
        "events_t5": nb_events_t5,
        "events_t7": nb_events_t7,
        "infer_moy_ms": moy_inf,
        "infer_p95_ms": p95_inf,
        "captures": captures
    }

# ─────────────────────────────────────────────────────────────────────────────
# MODE LIVE REVIEW — NOUVEAU
# ─────────────────────────────────────────────────────────────────────────────

def mode_live_review(video_path, model, config,
                     seuil=0.30, analyse_1_sur=6,
                     display_w=1280, display_h=720):
    print("\n MODE LIVE REVIEW -- Validation interactive T5/T7")
    print(f"   Video             : {video_path}")
    print(f"   Seuil YOLO        : {seuil}")
    print(f"   Analyse 1 frame/N : {analyse_1_sur}")

    annotations, fps_annotations = charger_annotations(video_path)
    if annotations is None:
        annotations = {}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Impossible d'ouvrir la vidéo")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    class_names = config["class_names"]

    frames_data = {}
    paused = False
    idx = 0
    displayed_idx = 0

    history_t5 = deque()
    history_t7 = deque()
    historique_confs = []
    last_detections = []
    last_results = None

    nb_det_total = 0
    nb_events_t5 = 0
    nb_events_t7 = 0
    last_confirm_t5_ms = -COOLDOWN_MS
    last_confirm_t7_ms = -PRO_WINDOW_MS
    infer_times_ms = []

    print("Annotations chargées :", len(annotations))

    def evaluer_t7(hist_window):
        if not hist_window:
            return False, "vide"
        duree = hist_window[-1][0] - hist_window[0][0]
        if duree < PRO_DUREE_MIN_MS:
            return False, f"duree {duree}ms<{PRO_DUREE_MIN_MS}ms"
        conf_moy = float(np.mean([x[1] for x in hist_window]))
        if conf_moy < PRO_CONF_MOY_MIN:
            return False, f"conf_moy {conf_moy:.2f}<{PRO_CONF_MOY_MIN:.2f}"
        for i in range(1, len(hist_window)):
            gap = hist_window[i][0] - hist_window[i - 1][0]
            if gap > PRO_GAP_MAX_MS:
                return False, f"gap {gap}ms>{PRO_GAP_MAX_MS}ms"
        if len(hist_window) >= 3:
            xs = [x[2] for x in hist_window]
            ys = [x[3] for x in hist_window]
            dispersion = float(np.std(xs) + np.std(ys))
            if dispersion > PRO_DISP_MAX_PX:
                return False, f"dispersion {dispersion:.0f}px>{PRO_DISP_MAX_PX}px"
        return True, f"ok duree={duree}ms conf={conf_moy:.2f}"

    while True:
        if not paused:
            idx = max(0, min(idx, total - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                break

            displayed_idx = idx
            t_ms = int(displayed_idx / fps * 1000)

            if displayed_idx % analyse_1_sur == 0:
                t0 = time.perf_counter()
                last_results = model(frame, verbose=False)[0]
                infer_times_ms.append((time.perf_counter() - t0) * 1000)
                last_detections = detect_vvel_results(last_results, class_names, seuil)

                for d in last_detections:
                    nb_det_total += 1
                    history_t5.append(t_ms)
                    history_t7.append((t_ms, d["conf"], d["cx"], d["cy"]))
                    historique_confs.append(d["conf"])

            while history_t5 and (t_ms - history_t5[0] > WINDOW_MS):
                history_t5.popleft()

            while history_t7 and (t_ms - history_t7[0][0] > PRO_WINDOW_MS):
                history_t7.popleft()

            detections = list(last_detections)
            pred = len(detections) > 0
            frames_data[displayed_idx] = {"pred": pred}

            t5_ok = len(history_t5) >= MIN_DETECTIONS
            if t5_ok and (t_ms - last_confirm_t5_ms >= COOLDOWN_MS):
                nb_events_t5 += 1
                last_confirm_t5_ms = t_ms
                print(f"[{t_ms:6d}ms] T5 -> {len(history_t5)} detections dans {WINDOW_MS}ms")

            t7_ok, t7_reason = evaluer_t7(list(history_t7))
            if t7_ok and (t_ms - last_confirm_t7_ms >= PRO_WINDOW_MS):
                nb_events_t7 += 1
                last_confirm_t7_ms = t_ms
                print(f"[{t_ms:6d}ms] ✅ T7 -> {t7_reason}")

            stats = calcul_stats_live_review(frames_data, annotations)
            annotation = annotations.get(displayed_idx, None)

            frame_show = cv2.resize(frame.copy(), (display_w, display_h))
            canvas = draw_live_review_panel(
                frame_show,
                displayed_idx,
                total,
                detections,
                annotation,
                stats,
                t5_ok,
                t7_ok,
                t7_reason,
                nb_det_total,
                nb_events_t5,
                nb_events_t7,
                seuil,
                analyse_1_sur,
                float(np.mean(infer_times_ms[-20:])) if infer_times_ms else 0.0
            )

            cv2.imshow("vespCV Benchmark LIVE REVIEW", canvas)
            idx += 1

        key = cv2.waitKey(1 if not paused else 30) & 0xFF

        if key == ord('q'):
            break
        elif key == 32:
            paused = not paused
        elif key == ord('v'):
            annotations[displayed_idx] = True
            print(f"[ANNOT] frame {displayed_idx} = VRAI FRELON")
        elif key == ord('f'):
            annotations[displayed_idx] = False
            print(f"[ANNOT] frame {displayed_idx} = PAS FRELON")
        elif key == ord('i'):
            annotations[displayed_idx] = "ignore"
            print(f"[ANNOT] frame {displayed_idx} = IGNORE")
        elif key == ord('s'):
            nom_base = os.path.splitext(os.path.basename(video_path))[0]
            output_json = f"annotations_{nom_base}.json"
            with open(output_json, "w", encoding="utf-8") as f:
                json.dump({
                    "video": video_path,
                    "fps": fps,
                    "annotations": {str(k): v for k, v in annotations.items()}
                }, f, indent=2, ensure_ascii=False)
            print(f"Annotations sauvegardées : {output_json}")
        elif key == ord('r'):
            history_t5.clear()
            history_t7.clear()
            historique_confs.clear()
            nb_events_t5 = 0
            nb_events_t7 = 0
            last_confirm_t5_ms = -COOLDOWN_MS
            last_confirm_t7_ms = -PRO_WINDOW_MS
            print("Buffers T5/T7 reset")
        elif key == 81:
            idx = max(0, displayed_idx - 30)
            paused = True
        elif key == 83:
            idx = min(total - 1, displayed_idx + 30)
            paused = True

    nom_base = os.path.splitext(os.path.basename(video_path))[0]
    output_json = f"annotations_{nom_base}.json"
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({
            "video": video_path,
            "fps": fps,
            "annotations": {str(k): v for k, v in annotations.items()}
        }, f, indent=2, ensure_ascii=False)

    cap.release()
    cv2.destroyAllWindows()

    stats = calcul_stats_live_review(frames_data, annotations)
    print("\nBenchmark live review terminé")
    print(f"VP={stats['vp']} FP={stats['fp']} FN={stats['fn']} VN={stats['vn']}")
    print(f"P={stats['precision']:.3f} R={stats['rappel']:.3f} F1={stats['f1']:.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# MODE REPLAY
# ─────────────────────────────────────────────────────────────────────────────

def mode_replay(video_path, t5, t6, t7, config, t_debut, t_fin):
    print("\n MODE REPLAY -- Visualisation combinee")
    print("   Q=quitter | ESPACE=pause | +/- vitesse")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Impossible d'ouvrir la video")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    class_names = config['class_names']

    evt5 = {e["t_ms"] // 100 * 100: e for e in t5["evenements"]} if t5 else {}
    evt7 = {e["t_ms"] // 100 * 100: e for e in t7["evenements"]} if t7 else {}

    frame_idx = 0
    speed = 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_ms = int(frame_idx / fps * 1000)

        if frame_idx % SAMPLE_EVERY == 0:
            results = model_global(frame, verbose=False)[0]
            detections = detect_vvel_results(results, class_names, SEUIL_DEFAUT)
            for d in detections:
                x1, y1, x2, y2 = d["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 150), 2)
                cv2.putText(frame, f"YOLO {d['conf']:.2f}",
                            (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 150), 2)

        tkey = t_ms // 100 * 100
        ev5 = evt5.get(tkey)
        ev7 = evt7.get(tkey)

        overlay_lines = []
        if ev5:
            col = (0, 200, 0) if ev5["type"] == "vrai" else (0, 0, 200)
            overlay_lines.append((f"T5 {ev5['type'].upper()} -- {ev5.get('n_detections', '?')} det.", col))
        if ev7:
            col = (0, 200, 0) if ev7["type"] == "vrai" else (0, 0, 200)
            overlay_lines.append((f"T7 {ev7['type'].upper()} -- {ev7.get('raison', '')[:40]}", col))

        for i, (txt, col) in enumerate(overlay_lines):
            cv2.putText(frame, txt, (10, 80 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

        frame_show = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))
        statut_txt = f"REPLAY x{speed} {'ZONE FRELON' if t_debut * 1000 <= t_ms <= t_fin * 1000 else ''}"
        couleur_st = (0, 200, 200) if t_debut * 1000 <= t_ms <= t_fin * 1000 else (150, 150, 150)
        frame_show = dessiner_hud(frame_show, t_ms, t_debut, t_fin, statut_txt, couleur_st)

        cv2.imshow("REPLAY -- Q quitter | ESPACE pause | +/- vitesse", frame_show)
        delay = max(1, int(1000 / fps / speed))
        key = cv2.waitKey(delay) & 0xFF

        if key == ord('q'):
            break
        elif key == 32:
            while cv2.waitKey(100) & 0xFF != 32:
                pass
        elif key == ord('+'):
            speed = min(speed * 2, 8)
        elif key == ord('-'):
            speed = max(speed // 2, 1)

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

# ─────────────────────────────────────────────────────────────────────────────
# GRAPHES
# ─────────────────────────────────────────────────────────────────────────────

def graph_precision_rappel(resultats_pr, tmpdir):
    seuils = list(resultats_pr.keys())
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(seuils, [resultats_pr[s]["precision"] for s in seuils], 'o-', color='#2196F3', label='Precision', lw=2)
    ax.plot(seuils, [resultats_pr[s]["rappel"] for s in seuils], 's-', color='#4CAF50', label='Rappel', lw=2)
    ax.plot(seuils, [resultats_pr[s]["f1"] for s in seuils], '^-', color='#FF9800', label='F1-score', lw=2)
    ax.axvline(x=SEUIL_DEFAUT, color='red', linestyle='--', alpha=0.6, label=f"Seuil defaut {SEUIL_DEFAUT}")
    ax.set_xlabel("Seuil de confiance")
    ax.set_ylabel("Score (0-1)")
    ax.set_title("Precision / Rappel / F1 selon le seuil")
    ax.legend(loc='lower left')
    ax.set_ylim(0, 1.05)
    ax.set_xticks(seuils)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p = os.path.join(tmpdir, "graph_pr.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def graph_matrice_confusion(resultats_pr, tmpdir):
    r = resultats_pr[SEUIL_DEFAUT]
    mat = np.array([[r["vp"], r["fn"]], [r["fp"], r["vn"]]])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(mat, cmap='Blues')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predit positif", "Predit negatif"])
    ax.set_yticklabels(["Reel positif", "Reel negatif"])
    ax.set_title(f"Matrice de confusion -- seuil {SEUIL_DEFAUT}")
    lbl = [["VP", "FN"], ["FP", "VN"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{lbl[i][j]}\n{mat[i, j]}",
                    ha='center', va='center',
                    color='white' if mat[i, j] > mat.max() / 2 else 'black',
                    fontsize=14, fontweight='bold')
    fig.tight_layout()
    p = os.path.join(tmpdir, "graph_cm.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def graph_performance(perf, tmpdir):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(perf["temps_ms"], bins=20, color='#3F51B5', alpha=0.8, edgecolor='white')
    ax.axvline(perf["moy"], color='#FF5722', linestyle='--', lw=2, label=f"Moyenne {perf['moy']:.0f} ms")
    ax.axvline(perf["p95"], color='#FF9800', linestyle=':', lw=2, label=f"P95 {perf['p95']:.0f} ms")
    ax.set_xlabel("Temps d'inference (ms)")
    ax.set_ylabel("Nombre de frames")
    ax.set_title("Distribution des temps d'inference PC")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p = os.path.join(tmpdir, "graph_perf.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def graph_faux_positifs(fp_res, tmpdir):
    compteurs = {k: v for k, v in fp_res["compteurs"].items() if v > 0}
    if not compteurs:
        return None
    labels = list(compteurs.keys())
    vals = list(compteurs.values())
    couleurs = ['#F44336' if l == 'vvel' else '#9E9E9E' for l in labels]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(labels, vals, color=couleurs, edgecolor='white')
    ax.set_ylabel("Detections")
    ax.set_title("Detections sur frames non-cibles")
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    p = os.path.join(tmpdir, "graph_fp.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def graph_comparaison_tests(t5, t6, t7, tmpdir):
    labels = ["Test 5\nfenetre simple", "Test 6\nDeepSORT", "Test 7\nscoring pro"]
    vrais = [t5["vrais"] if t5 else 0, t6["n_tracks_valides"] if t6 else 0, t7["vrais"] if t7 else 0]
    faux = [t5["faux"] if t5 else 0, t6["n_tracks_faux"] if t6 else 0, t7["faux"] if t7 else 0]
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w/2, vrais, w, label="Vrais evenements", color='#4CAF50')
    ax.bar(x + w/2, faux, w, label="Faux evenements", color='#F44336')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Nombre d'evenements")
    ax.set_title("Comparaison des 3 approches evenementielles")
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    p = os.path.join(tmpdir, "graph_compare.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p

# ─────────────────────────────────────────────────────────────────────────────
# RAPPORT PDF
# ─────────────────────────────────────────────────────────────────────────────

def generer_rapport(resultats_pr, perf, fp_res, t5, t6, t7, graphs,
                    video_cible, video_fp, t_debut, t_fin, annotations, output_path):
    from datetime import datetime

    doc = SimpleDocTemplate(output_path, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()
    gris = colors.HexColor("#EEEEEE")
    vert = colors.HexColor("#388E3C")
    rouge = colors.HexColor("#D32F2F")
    orange = colors.HexColor("#F57C00")
    bleu_h = colors.HexColor("#283593")

    def h1(txt):
        return Paragraph(txt, ParagraphStyle("h1x", parent=styles["Heading1"],
                                             fontSize=13, textColor=bleu_h,
                                             spaceBefore=14, spaceAfter=6))
    def h2(txt):
        return Paragraph(txt, ParagraphStyle("h2x", parent=styles["Heading2"],
                                             fontSize=10, textColor=colors.HexColor("#37474F"),
                                             spaceBefore=8, spaceAfter=4))
    def p(txt):
        return Paragraph(txt, styles["Normal"])
    def sm(txt):
        return Paragraph(txt, ParagraphStyle("smx", parent=styles["Normal"],
                                             fontSize=8, textColor=colors.grey))

    def mk_table(data, col_widths, hc=None):
        hc = hc or colors.HexColor("#37474F")
        t = Table(data, colWidths=col_widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), hc),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, gris]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BDBDBD")),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ]))
        return t

    def inserer_captures(captures_list, max_par_ligne=3, legende_fn=None):
        if not captures_list:
            return []
        elements = []
        valides = []
        for c in captures_list:
            if isinstance(c, dict) and os.path.exists(c.get("path", "")):
                valides.append(c)
            elif isinstance(c, str) and os.path.exists(c):
                valides.append(c)
        if not valides:
            return elements

        row = []
        all_rows = []
        for c in valides:
            path = c["path"] if isinstance(c, dict) else c
            t_ms = c.get("t_ms", 0) if isinstance(c, dict) else 0
            typ = c.get("type", "?") if isinstance(c, dict) else "?"
            try:
                img = RLImage(path, width=5.2*cm, height=3.3*cm)
                leg_txt = f"t={t_ms/1000:.2f}s | {typ.upper()}"
                if legende_fn:
                    leg_txt = legende_fn(c)
                cell = [img, Paragraph(f"<font color='grey' size='7'>{leg_txt}</font>", styles["Normal"])]
                row.append(cell)
            except Exception:
                pass
            if len(row) == max_par_ligne:
                all_rows.append(row)
                row = []
        if row:
            while len(row) < max_par_ligne:
                row.append("")
            all_rows.append(row)

        for r in all_rows:
            elements.append(Table(r, colWidths=[5.5*cm]*max_par_ligne))
            elements.append(Spacer(1, 0.2*cm))
        return elements

    story = []
    story.append(Spacer(1, 1.5*cm))
    story.append(Paragraph("Rapport de Benchmark", ParagraphStyle(
        "titre", parent=styles["Title"], fontSize=22, textColor=bleu_h, spaceAfter=6)))
    story.append(Paragraph("Systeme de detection Vespa velutina", styles["Heading2"]))
    story.append(Paragraph("vespCV -- YOLOv11 + DeepSORT + Scoring pro", styles["Normal"]))
    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width="100%", thickness=2, color=bleu_h))
    story.append(Spacer(1, 0.3*cm))
    story.append(sm(f"Genere le {datetime.now().strftime('%d/%m/%Y a %H:%M')} | "
                    f"Video : {os.path.basename(video_cible)} | Zone frelon : {t_debut}s-{t_fin}s"))
    story.append(sm("Verite terrain : annotations manuelles" if annotations else "Verite terrain : fenetre temporelle"))
    story.append(Spacer(1, 0.8*cm))

    story.append(h1("Resume executif"))
    rdef = resultats_pr.get(SEUIL_DEFAUT, {})
    pdef = rdef.get("precision", 0)
    rcdef = rdef.get("rappel", 0)
    f1def = rdef.get("f1", 0)

    dett5 = bool(t5 and t5["evenement_detecte"])
    dett6 = bool(t6 and t6["detection_confirmee"])
    dett7 = bool(t7 and t7["detection_confirmee"])
    fauxok = fp_res["taux_fp"] < 0.05
    perfok = perf["pi_moy"] < 1000
    fauxt5 = t5["faux"] if t5 else 0
    fauxt7 = t7["faux"] if t7 else 0

    score = sum([f1def >= 0.75, dett5 or dett7, fauxok, perfok])
    if score >= 3:
        verdict, vc, vt = "FAVORABLE", vert, "Performances terrain suffisantes."
    elif score >= 2:
        verdict, vc, vt = "CONDITIONNEL - optimisation recommandee", orange, "Performances acceptables. Ajustements conseilles avant deploiement."
    else:
        verdict, vc, vt = "INSUFFISANT", rouge, "Performances insuffisantes."

    vttable = Table([[Paragraph(f"Verdict : <b>{verdict}</b>",
                                 ParagraphStyle("vx", parent=styles["Normal"], fontSize=12, textColor=vc, fontName="Helvetica-Bold"))]],
                    colWidths=[17*cm])
    vttable.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F5F5F5")),
        ("BOX", (0,0), (-1,-1), 1.5, vc),
        ("PADDING", (0,0), (-1,-1), 10)
    ]))
    story.append(vttable)
    story.append(Spacer(1, 0.3*cm))
    story.append(p(vt))
    story.append(Spacer(1, 0.4*cm))

    ok = lambda b: "OK" if b else "KO"
    sumdata = [
        ["Metrique", "Valeur", "Cible", "Statut"],
        ["Precision (seuil defaut)", f"{pdef*100:.1f}%", ">=80%", ok(pdef >= 0.80)],
        ["Rappel (seuil defaut)", f"{rcdef*100:.1f}%", ">=70%", ok(rcdef >= 0.70)],
        ["F1-score (seuil defaut)", f"{f1def*100:.1f}%", ">=75%", ok(f1def >= 0.75)],
        ["Detection T5 (fenetre simple)", "OUI" if dett5 else "NON", "OUI", ok(dett5)],
        ["Detection T6 (DeepSORT)", "OUI" if dett6 else "NON", "OUI", ok(dett6)],
        ["Detection T7 (scoring pro)", "OUI" if dett7 else "NON", "OUI", ok(dett7)],
        ["Faux evenements T5 - T7", f"{fauxt5} -> {fauxt7}", "T7<T5", ok(fauxt7 < fauxt5 or fauxt5 == 0)],
        ["Temps inference Pi4 (estime)", f"{perf['pi_moy']:.0f} ms", "<1000ms", ok(perfok)],
        ["Taux FP non-cibles", f"{fp_res['taux_fp']*100:.1f}%", "<5%", ok(fauxok)],
    ]
    st = mk_table(sumdata, [7*cm, 3.5*cm, 2.5*cm, 4*cm], bleu_h)
    for i, row in enumerate(sumdata[1:], 1):
        c = vert if row[3] == "OK" else rouge
        st.setStyle(TableStyle([
            ("TEXTCOLOR", (3, i), (3, i), c),
            ("FONTNAME", (3, i), (3, i), "Helvetica-Bold")
        ]))
    story.append(st)

    story.append(PageBreak())
    story.append(h1("Test 1 & 2 -- Precision, Rappel par seuil"))
    story.append(p(f"Verite terrain : <b>{'annotations manuelles' if annotations else 'fenetre temporelle'}</b>."))
    story.append(Spacer(1, 0.4*cm))

    prdata = [["Seuil", "VP", "FP", "FN", "VN", "Precision", "Rappel", "F1", "Specificite"]]
    for s in SEUILS:
        r = resultats_pr[s]
        prdata.append([
            f"{s:.2f}", str(r["vp"]), str(r["fp"]), str(r["fn"]), str(r["vn"]),
            f"{r['precision']*100:.1f}%", f"{r['rappel']*100:.1f}%",
            f"{r['f1']*100:.1f}%", f"{r['specificite']*100:.1f}%"
        ])
    t2 = mk_table(prdata, [1.8*cm]*9)
    idxdef = SEUILS.index(SEUIL_DEFAUT) + 1
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, idxdef), (-1, idxdef), colors.HexColor("#E3F2FD")),
        ("FONTNAME", (0, idxdef), (-1, idxdef), "Helvetica-Bold")
    ]))
    story.append(t2)
    story.append(Spacer(1, 0.2*cm))
    story.append(sm(f"Ligne bleue = seuil defaut ({SEUIL_DEFAUT}). VP=Vrai Positif | FP=Faux Positif | FN=Faux Negatif | VN=Vrai Negatif."))
    story.append(Spacer(1, 0.4*cm))

    if graphs.get("pr"):
        story.append(RLImage(graphs["pr"], width=15*cm, height=7*cm))
    if graphs.get("cm"):
        story.append(Spacer(1, 0.3*cm))
        story.append(RLImage(graphs["cm"], width=9*cm, height=7*cm))

    bests = max(resultats_pr, key=lambda s: resultats_pr[s]["f1"])
    story.append(Spacer(1, 0.3*cm))
    story.append(h2("Interpretation"))
    story.append(p(f"Meilleur F1 au seuil <b>{bests:.2f}</b> : <b>{resultats_pr[bests]['f1']*100:.1f}%</b>. "
                   f"Au seuil {SEUIL_DEFAUT} : P={pdef*100:.1f}% R={rcdef*100:.1f}%."))

    story.append(PageBreak())
    story.append(h1("Test 3 -- Performance temporelle"))
    story.append(p(f"Temps d'inference sur <b>{perf['n']} frames</b>."))
    story.append(Spacer(1, 0.4*cm))
    p3data = [
        ["Mesure", "PC (mesure)", "Raspberry Pi 4 (estime x2.5)"],
        ["Moyenne", f"{perf['moy']:.0f} ms", f"{perf['pi_moy']:.0f} ms"],
        ["Mediane", f"{perf['med']:.0f} ms", f"{perf['med']*2.5:.0f} ms"],
        ["Minimum", f"{perf['min']:.0f} ms", f"{perf['min']*2.5:.0f} ms"],
        ["Maximum", f"{perf['max']:.0f} ms", f"{perf['max']*2.5:.0f} ms"],
        ["P95", f"{perf['p95']:.0f} ms", f"{perf['pi_p95']:.0f} ms"],
        ["Det/5s", f"{perf['det_5s_pc']:.0f}", f"{perf['det_5s_pi']:.0f}"],
    ]
    story.append(mk_table(p3data, [7*cm, 5*cm, 5*cm]))
    story.append(Spacer(1, 0.2*cm))
    story.append(sm("Facteur Pi4 base sur benchmarks YOLO ARM Cortex-A72."))
    if graphs.get("perf"):
        story.append(Spacer(1, 0.3*cm))
        story.append(RLImage(graphs["perf"], width=15*cm, height=6.5*cm))

    story.append(PageBreak())
    story.append(h1("Test 4 -- Faux positifs insectes non-cibles"))
    if fp_res["total"] == 0:
        story.append(p("Aucune video non-cible fournie. Relancer avec --fp_video."))
    else:
        story.append(p(f"<b>{fp_res['total']} frames</b> non-cibles au seuil {SEUIL_DEFAUT}."))
        story.append(Spacer(1, 0.4*cm))
        fpdata = [["Classe", "Occurrences", "% frames"]]
        for nom, cnt in sorted(fp_res["compteurs"].items(), key=lambda x: x[1], reverse=True):
            if cnt <= 0:
                continue
            fpdata.append([nom, str(cnt), f"{cnt/fp_res['total']*100:.1f}%"])
        story.append(mk_table(fpdata, [7*cm, 5*cm, 5*cm]))
        if graphs.get("fp"):
            story.append(Spacer(1, 0.3*cm))
            story.append(RLImage(graphs["fp"], width=12*cm, height=5.5*cm))
        taux = fp_res["taux_fp"] * 100
        story.append(Spacer(1, 0.3*cm))
        story.append(p(f"Taux FP vvel : <b>{taux:.1f}%</b>."))

    story.append(PageBreak())
    story.append(h1("Test 5 -- Robustesse temporelle fenetre glissante simple"))
    if t5:
        story.append(p(f"Fenetre <b>{t5['window_ms']}ms</b>, min <b>{t5['min_detections']} det.</b>, seuil <b>{t5['seuil']}</b>."))
        story.append(Spacer(1, 0.4*cm))
        delai_txt5 = f"{t5['delai_ms']:.0f} ms" if t5["delai_ms"] is not None else "N/A"
        t5data = [
            ["Metrique", "Valeur"],
            ["Evenement detecte", "OUI" if t5["evenement_detecte"] else "NON"],
            ["Delai confirmation", delai_txt5],
            ["Vrais", str(t5["vrais"])],
            ["Faux", str(t5["faux"])],
            ["Duree tracking", f"{t5['duree_tracking_ms']/1000:.1f}s"],
            ["Trous", str(t5["trous"])],
            ["Conf moy zone", f"{t5['conf_moy']:.2f}"],
        ]
        tt5 = mk_table(t5data, [10*cm, 7*cm])
        c5 = vert if t5["evenement_detecte"] else rouge
        tt5.setStyle(TableStyle([
            ("TEXTCOLOR", (1, 1), (1, 1), c5),
            ("FONTNAME", (1, 1), (1, 1), "Helvetica-Bold")
        ]))
        story.append(tt5)

        if t5.get("captures"):
            story.append(Spacer(1, 0.4*cm))
            story.append(h2("Preuves visuelles des evenements detectes"))
            story.append(p("Chaque capture montre la frame exacte au moment du declenchement."))
            story.append(Spacer(1, 0.2*cm))
            for el in inserer_captures(t5["captures"]):
                story.append(el)

    story.append(PageBreak())
    story.append(h1("Test 6 -- Tracking DeepSORT"))
    if t6:
        story.append(p(f"Chaque frelon detecte recoit un <b>ID unique</b> et est suivi dans le temps. "
                       f"Track valide = zone frelon + duree >= <b>{DUREE_MIN_TRACK_MS}ms</b>."))
        story.append(Spacer(1, 0.4*cm))
        t6data = [
            ["Metrique", "Valeur"],
            ["Tracks totaux", str(t6["n_tracks_total"])],
            ["Tracks valides (zone+duree)", str(t6["n_tracks_valides"])],
            ["Tracks faux (hors zone)", str(t6["n_tracks_faux"])],
            ["Tracks trop courts", str(t6["n_tracks_trop_courts"])],
            ["ID switches", str(t6["id_switches"])],
            ["Detection confirmee", "OUI" if t6["detection_confirmee"] else "NON"],
        ]
        tt6 = mk_table(t6data, [10*cm, 7*cm])
        c6 = vert if t6["detection_confirmee"] else rouge
        tt6.setStyle(TableStyle([
            ("TEXTCOLOR", (1, 6), (1, 6), c6),
            ("FONTNAME", (1, 6), (1, 6), "Helvetica-Bold")
        ]))
        story.append(tt6)

    story.append(PageBreak())
    story.append(h1("Test 7 -- Scoring evenementiel pro"))
    story.append(p("Logique embarquee finale pour le Raspberry Pi. 4 criteres combines avant tout declenchement du piege."))
    story.append(Spacer(1, 0.3*cm))
    if t7:
        params = t7["parametres"]
        critdata = [
            ["Critere", "Valeur", "Explication"],
            ["Duree presence minimale", f"{params['duree_min_ms']}ms", "Frelon stationnaire vs abeille en transit"],
            ["Confiance moyenne", f"{params['conf_moy_min']}", "Evite les detections ambigues"],
            ["Trou maximal tolere", f"{params['gap_max_ms']}ms", "Pas d'interruption dans la sequence"],
            ["Zone coherente", f"{PRO_DISP_MAX_PX}px dispersion", "Vol stationnaire / position stable"],
        ]
        story.append(mk_table(critdata, [4.5*cm, 3.5*cm, 9*cm]))
        story.append(Spacer(1, 0.4*cm))

        delai_txt7 = f"{t7['delai_ms']:.0f} ms" if t7["delai_ms"] is not None else "N/A"
        t7data = [
            ["Metrique", "Valeur"],
            ["Detection confirmee", "OUI" if t7["detection_confirmee"] else "NON"],
            ["Delai confirmation", delai_txt7],
            ["Vrais declenchements", str(t7["vrais"])],
            ["Faux declenchements", str(t7["faux"])],
        ]
        tt7 = mk_table(t7data, [10*cm, 7*cm])
        c7 = vert if t7["detection_confirmee"] else rouge
        tt7.setStyle(TableStyle([
            ("TEXTCOLOR", (1, 1), (1, 1), c7),
            ("FONTNAME", (1, 1), (1, 1), "Helvetica-Bold")
        ]))
        story.append(tt7)

        story.append(Spacer(1, 0.4*cm))
        story.append(h2("Gain vs Test 5"))
        compdata = [
            ["", "Test 5", "Test 7", "Gain"],
            ["Vrais", str(t5["vrais"] if t5 else 0), str(t7["vrais"]), ""],
            ["Faux", str(t5["faux"] if t5 else 0), str(t7["faux"]), f"-{(t5['faux'] if t5 else 0) - t7['faux']}"],
        ]
        story.append(mk_table(compdata, [5*cm, 4*cm, 4*cm, 4*cm]))
        if graphs.get("compare"):
            story.append(Spacer(1, 0.3*cm))
            story.append(RLImage(graphs["compare"], width=15*cm, height=6*cm))

    doc.build(story)
    print(f"PDF genere : {output_path}")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global model_global, SEUIL_DEFAUT, SAMPLE_EVERY

    parser = argparse.ArgumentParser(description="Benchmark Live vespCV")
    parser.add_argument("--video", default=None)
    parser.add_argument("--fp_video", default=None)
    parser.add_argument("--t_debut", type=float, default=8.0)
    parser.add_argument("--t_fin", type=float, default=17.0)
    parser.add_argument("--annoter", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Mode visualisation combinee")
    parser.add_argument("--no_display", action="store_true", help="Desactive fenetre temps reel")
    parser.add_argument("--output", default="benchmark_rapport.pdf")
    parser.add_argument("--seuil_test", type=float, default=None, help="Seuil pour tests 5/6/7")
    parser.add_argument("--sample_every", type=int, default=None, help="Override SAMPLE_EVERY")

    parser.add_argument("--live", action="store_true", help="Mode analyse temps reel")
    parser.add_argument("--source", default=0, help="Source live 0, 1, rtsp..., ou chemin video")
    parser.add_argument("--analyse_1_sur", type=int, default=6, help="Infere 1 frame sur N en mode live")
    parser.add_argument("--seuil_live", type=float, default=0.30, help="Seuil YOLO en mode live")
    parser.add_argument("--live_window_ms", type=int, default=2000)
    parser.add_argument("--live_min_det", type=int, default=3)
    parser.add_argument("--live_cooldown_ms", type=int, default=3000)
    parser.add_argument("--live_pro_window_ms", type=int, default=3000)
    parser.add_argument("--live_pro_gap_ms", type=int, default=500)
    parser.add_argument("--live_pro_duree_ms", type=int, default=1500)
    parser.add_argument("--live_pro_conf", type=float, default=0.55)

    parser.add_argument("--live_review", action="store_true", help="Mode validation interactive T5/T7 sur video")
    parser.add_argument("--seuil_live_review", type=float, default=0.30)
    parser.add_argument("--display_w", type=int, default=1280)
    parser.add_argument("--display_h", type=int, default=720)

    args = parser.parse_args()

    config = load_config()

    print("=" * 60)
    print("vespCV -- Vespa velutina Detection System")
    print("=" * 60)
    print(f"Modele : {config['model_path']}")

    model = YOLO(config["model_path"])
    model_global = model

    if args.seuil_test is not None:
        SEUIL_DEFAUT = float(args.seuil_test)
        print(f"Seuil test override : {SEUIL_DEFAUT}")

    if args.sample_every is not None:
        SAMPLE_EVERY = int(args.sample_every)
        print(f"SAMPLE_EVERY override : {SAMPLE_EVERY}")

    display = not args.no_display

    # Mode live caméra / flux / vidéo
    if args.live:
        source = args.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        analyser_source_live(
            source=source,
            model=model,
            config=config,
            analyse_1_sur=args.analyse_1_sur,
            seuil_live=args.seuil_live,
            window_ms=args.live_window_ms,
            min_detections=args.live_min_det,
            cooldown_ms=args.live_cooldown_ms,
            pro_window_ms=args.live_pro_window_ms,
            pro_gap_max_ms=args.live_pro_gap_ms,
            pro_duree_min_ms=args.live_pro_duree_ms,
            pro_conf_moy_min=args.live_pro_conf,
            display=display,
            save_events=True
        )
        return

    # Les autres modes exigent une vidéo
    if not args.video:
        print("--video est obligatoire hors mode --live")
        sys.exit(1)

    if not os.path.exists(args.video):
        print(f"Video introuvable : {args.video}")
        sys.exit(1)

    if args.annoter:
        annoter_video(args.video)
        return

    if args.live_review:
        mode_live_review(
            video_path=args.video,
            model=model,
            config=config,
            seuil=args.seuil_live_review,
            analyse_1_sur=args.analyse_1_sur,
            display_w=args.display_w,
            display_h=args.display_h
        )
        return

    if args.replay:
        results_json = args.output.replace(".pdf", ".json")
        if os.path.exists(results_json):
            with open(results_json, encoding="utf-8") as f:
                saved = json.load(f)
            t5 = saved.get("t5")
            t6 = saved.get("t6")
            t7 = saved.get("t7")
        else:
            t5 = t6 = t7 = None
            print("Pas de resultats sauvegardes, replay sans annotations.")
        mode_replay(args.video, t5, t6, t7, config, args.t_debut, args.t_fin)
        return

    annotations, fps_annotations = charger_annotations(args.video)
    if annotations is not None:
        nvis = sum(1 for v in annotations.values() if v is True)
        print(f"Annotations chargees : {nvis} frames visibles | fps annot={fps_annotations}")
    else:
        print("Pas d'annotations trouvees -- fallback fenetre temporelle pour T5/T6/T7")

    print("\nExtraction des frames...")
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames_cibles, frames_neutres = [], []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % SAMPLE_EVERY == 0:
            t = idx / fps
            if args.t_debut <= t <= args.t_fin:
                frames_cibles.append((idx, frame.copy()))
            else:
                frames_neutres.append((idx, frame.copy()))
        idx += 1
    cap.release()

    frames_cibles = frames_cibles[:FRAMES_MAX]
    frames_neutres = frames_neutres[:FRAMES_MAX]
    frames_all_bench = frames_cibles + frames_neutres
    print(f"{len(frames_cibles)} frames cibles | {len(frames_neutres)} frames neutres")

    print("\nLancement des tests...")
    resultats_pr = test_precision_rappel(model, frames_all_bench, config,
                                         annotations=annotations,
                                         t_debut=args.t_debut, t_fin=args.t_fin, fps=fps)

    perf = test_performance(model, frames_cibles if frames_cibles else frames_all_bench)

    if args.fp_video and os.path.exists(args.fp_video):
        print("\nExtraction video non-cible...")
        frames_fp = extraire_frames(args.fp_video)
        fp_res = test_faux_positifs(model, frames_fp, config)
    else:
        fp_res = {"total": 0, "vvel_fp": 0, "taux_fp": 0.0, "compteurs": {"aucune": 0}}

    t5 = test_evenementiel(model, args.video, config, args.t_debut, args.t_fin,
                           seuil=SEUIL_DEFAUT, display=display,
                           annotations=annotations, fps_annotations=fps_annotations)

    t6 = test_deepsort(model, args.video, config, args.t_debut, args.t_fin,
                       display=display, annotations=annotations, fps_annotations=fps_annotations)

    t7 = test_scoring_pro(model, args.video, config, args.t_debut, args.t_fin,
                          display=display, annotations=annotations, fps_annotations=fps_annotations)

    results_json = args.output.replace(".pdf", ".json")
    try:
        with open(results_json, "w", encoding="utf-8") as f:
            json.dump({"t5": t5, "t6": t6, "t7": t7}, f, default=str, indent=2, ensure_ascii=False)
        print(f"Resultats sauvegardes : {results_json}")
    except Exception as e:
        print(f"Sauvegarde JSON impossible : {e}")

    print("\nGeneration des graphiques...")
    tmp = tempfile.mkdtemp()
    graphs = {
        "pr": graph_precision_rappel(resultats_pr, tmp),
        "cm": graph_matrice_confusion(resultats_pr, tmp),
        "perf": graph_performance(perf, tmp),
        "fp": graph_faux_positifs(fp_res, tmp),
        "compare": graph_comparaison_tests(t5, t6, t7, tmp)
    }

    print("\nGeneration du rapport PDF...")
    generer_rapport(resultats_pr, perf, fp_res, t5, t6, t7, graphs,
                    args.video, args.fp_video or "", args.t_debut, args.t_fin,
                    annotations, args.output)

    r = resultats_pr[SEUIL_DEFAUT]
    print("=" * 60)
    print(f"RESULTATS AU SEUIL {SEUIL_DEFAUT}")
    print(f"P={r['precision']*100:.1f}% R={r['rappel']*100:.1f}% F1={r['f1']*100:.1f}%")
    print(f"PC={perf['moy']:.0f}ms | Pi4~={perf['pi_moy']:.0f}ms")
    print(f"FP non-cibles={fp_res['taux_fp']*100:.1f}%")
    if t5:
        print(f"T5: {t5['vrais']} vrais / {t5['faux']} faux")
    if t6:
        print(f"T6: {t6['n_tracks_valides']} tracks valides | {t6['id_switches']} ID switches")
    if t7:
        print(f"T7: {'OUI' if t7['detection_confirmee'] else 'NON'} | {t7['vrais']} vrais / {t7['faux']} faux")
    print(f"Captures : {CAPTURES_DIR}")
    print(f"Rapport  : {args.output}")
    print(f"Replay   : python benchmark.py --video \"{args.video}\" --t_debut {args.t_debut} --t_fin {args.t_fin} --replay")
    print("=" * 60)


if __name__ == "__main__":
    main()