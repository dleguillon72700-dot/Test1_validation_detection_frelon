"""
Simulation pipeline VIDÉO v2 — vitesse normale + seuil abaissé pour test
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import mock_gpio

import cv2
from ultralytics import YOLO
from src.core.config_loader import load_config

def tester_video(video_path, seuil_conf=0.30, analyse_1_sur=6):
    config = load_config()
    model  = YOLO(config['model_path'])

    images_folder = config.get('images_folder', 'data/images')
    os.makedirs(images_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Impossible d'ouvrir la vidéo")
        return

    fps_video    = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n📹 {os.path.basename(video_path)}")
    print(f"   {total_frames} frames | {fps_video:.1f} fps | {total_frames/fps_video:.1f}s")
    print(f"   Seuil conf : {seuil_conf} | Analyse 1 frame sur {analyse_1_sur}")
    print("=" * 60)

    frame_idx      = 0
    nb_detections  = 0
    last_results   = None  # garde les derniers résultats entre les frames non analysées

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        temps_ms = int(frame_idx / fps_video * 1000)

        # ── Inférence 1 frame sur N ──────────────────────────────────────────
        if frame_idx % analyse_1_sur == 0:
            last_results = model(frame, verbose=False)[0]

        label_frame = ""

        if last_results is not None:
            for box in last_results.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                nom    = config['class_names'][cls_id]

                # Affiche tout ce que le modèle voit >= 20%
                if conf >= 0.20 and frame_idx % analyse_1_sur == 0:
                    print(f"  [{temps_ms:6d}ms] vu: {nom} conf={conf:.2f}")

                if nom == "vvel" and conf >= seuil_conf:
                    nb_detections += 1
                    coords = box.xyxy[0].tolist()
                    x1,y1,x2,y2 = map(int, coords)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 3)
                    label_frame = f"VVEL {conf:.2f}"
                    print(f"  [{temps_ms:6d}ms] 🐝 FRELON ! conf={conf:.2f}")
                    cv2.imwrite(
                        os.path.join(images_folder, f"detection_vvel_{temps_ms}ms.jpg"),
                        frame
                    )

        # ── Affichage ────────────────────────────────────────────────────────
        frame_display = cv2.resize(frame, (960, 540))

        # Barre statut
        cv2.rectangle(frame_display, (0,0), (960,45), (30,30,30), -1)
        cv2.putText(frame_display, f"{temps_ms/1000:.2f}s",
                    (10,32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200,200,200), 2)
        cv2.putText(frame_display, f"Det: {nb_detections}",
                    (160,32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200,200,200), 2)
        if label_frame:
            cv2.putText(frame_display, label_frame,
                        (320,32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

        cv2.imshow("Pipeline Frelon — [Q] quitter  [ESPACE] pause", frame_display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            print("⏸ Pause")
            while cv2.waitKey(100) & 0xFF != ord(' '):
                pass

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "="*60)
    print(f"✅ Fin  |  🐝 détections vvel : {nb_detections}")
    print(f"📁 Images : {images_folder}")
    print("="*60)

if __name__ == "__main__":
    VIDEO = r"C:\Users\Dimitri\vespcv\audio_test\frelon_stationnaire.mp4"
    if not os.path.exists(VIDEO):
        print(f"❌ Vidéo introuvable : {VIDEO}")
    else:
        tester_video(VIDEO)