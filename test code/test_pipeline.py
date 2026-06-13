"""
Simulation du pipeline complet :
Barrois (détection acoustique FFT) → vespCV (confirmation IA webcam)
"""

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt
import cv2
import time
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import mock_gpio

from src.core.config_loader import load_config
from src.core.detector import DetectionController

# ─── Paramètres du filtre acoustique (Barrois) ───────────────────────────────

FRELON_FREQ_HZ   = 230   # fréquence fondamentale du vol stationnaire
FREQ_TOLERANCE   = 0.10  # ±10 % autour de 230 Hz
SEUIL_AMPLITUDE  = 0.015 # seuil d'énergie pour valider la détection
CONFIRMATIONS    = 5      # nombre de fenêtres positives consécutives requises

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = fs / 2
    low  = lowcut  / nyq
    high = highcut / nyq
    return butter(order, [low, high], btype='band', output='sos')

def analyser_fenetre_fft(fenetre, fs):
    """
    Applique le filtre FFT style Barrois sur une fenêtre audio.
    Retourne True si la fréquence de vol du frelon est détectée.
    """
    lowcut  = FRELON_FREQ_HZ * (1 - FREQ_TOLERANCE)
    highcut = FRELON_FREQ_HZ * (1 + FREQ_TOLERANCE)

    # Filtre passe-bande autour de 230 Hz
    sos     = butter_bandpass(lowcut, highcut, fs)
    filtré  = sosfilt(sos, fenetre)

    # Énergie dans la bande filtrée
    energie = np.sqrt(np.mean(filtré ** 2))

    # FFT pour afficher le pic dominant
    fft_vals = np.abs(np.fft.rfft(fenetre))
    freqs    = np.fft.rfftfreq(len(fenetre), 1 / fs)
    pic_freq = freqs[np.argmax(fft_vals)]

    return energie > SEUIL_AMPLITUDE, energie, pic_freq

def detecter_frelon_dans_wav(chemin_wav):
    """
    Parcourt le fichier WAV par fenêtres de 50ms.
    Retourne True si CONFIRMATIONS fenêtres consécutives dépassent le seuil.
    """
    print(f"\n🔊 Analyse audio : {os.path.basename(chemin_wav)}")
    data, fs = sf.read(chemin_wav)

    # Mono si stéréo
    if data.ndim > 1:
        data = data.mean(axis=1)

    taille_fenetre = int(fs * 0.05)  # 50 ms
    compteur       = 0
    nb_fenetres    = len(data) // taille_fenetre

    for i in range(nb_fenetres):
        fenetre = data[i * taille_fenetre : (i + 1) * taille_fenetre]
        detecté, energie, pic = analyser_fenetre_fft(fenetre, fs)

        t_ms = int(i * 50)
        if detecté:
            compteur += 1
            print(f"  [{t_ms:5d}ms] ✅ Signal frelon détecté — "
                  f"énergie={energie:.4f}  pic={pic:.1f}Hz  "
                  f"(confirmation {compteur}/{CONFIRMATIONS})")
            if compteur >= CONFIRMATIONS:
                print(f"\n  🚨 ALARME ACOUSTIQUE déclenchée après {t_ms}ms !")
                return True
        else:
            if compteur > 0:
                print(f"  [{t_ms:5d}ms] ❌ Signal perdu (compteur remis à 0) "
                      f"énergie={energie:.4f}  pic={pic:.1f}Hz")
            compteur = 0

    print("  ➡️  Pas de détection dans ce fichier.")
    return False

# ─── Capture + inférence vespCV ──────────────────────────────────────────────

def capturer_et_detecter():
    """
    Déclenché par l'alarme acoustique.
    Capture une image webcam et lance l'inférence YOLO.
    """
    print("\n📷 Alarme acoustique reçue → capture webcam en cours...")

    config = load_config()
    images_folder = config.get('images_folder', 'data/images')
    os.makedirs(images_folder, exist_ok=True)
    image_path = os.path.join(images_folder, 'image_for_detection.jpg')

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  ❌ Webcam inaccessible")
        return

    time.sleep(0.5)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("  ❌ Echec de capture")
        return

    cv2.imwrite(image_path, frame)
    print(f"  ✅ Image capturée : {image_path}")

    # Inférence YOLO
    from ultralytics import YOLO
    model = YOLO(config['model_path'])
    results = model(frame)[0]

    détections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        nom    = config['class_names'][cls_id]
        détections.append((nom, conf))

    if détections:
        for nom, conf in détections:
            statut = "🐝 FRELON CONFIRMÉ !" if nom == "vvel" else f"autre insecte : {nom}"
            print(f"  🔍 Détection IA → {statut}  (confiance : {conf:.2f})")
            if nom == "vvel":
                print("  ⚡ [GPIO SIMULÉ] Signal de piège déclenché !")
    else:
        print("  ➡️  Aucune détection visuelle — fausse alarme acoustique ignorée.")

# ─── Pipeline principal ───────────────────────────────────────────────────────

def main():
    fichiers_wav = [
        "audio_test/Son-2019-08-16-09-39_bruit_rue+frelon_1.wav",
        "audio_test/Son-2019-08-16-09-39_bruit_rue+frelon_2.wav",
    ]

    print("=" * 60)
    print("  SIMULATION PIPELINE COMPLET")
    print("  Barrois (FFT acoustique) → vespCV (IA visuelle)")
    print("=" * 60)

    for wav in fichiers_wav:
        if not os.path.exists(wav):
            print(f"\n⚠️  Fichier manquant : {wav}")
            continue

        alarme = detecter_frelon_dans_wav(wav)

        if alarme:
            capturer_et_detecter()
        
        print("\n" + "-" * 60)

    print("\n✅ Simulation terminée.")

if __name__ == "__main__":
    main()