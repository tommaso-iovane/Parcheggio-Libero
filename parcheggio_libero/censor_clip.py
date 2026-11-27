"""Estrae un tratto di video e ne pixela le targhe. Gira nel venv della skill (cv2, onnxruntime).

    censor_clip.py VIDEO --start S --frames N --out OUT.mp4 --scripts DIR [--threads T]

Usa le funzioni di censor_plates.py della skill: rilevamento su un fotogramma ogni 2 (fotogramma
intero + due riquadri nella fascia bassa), tracce interpolate e allargate, poi mosaico a blocchi di
circa 30 px sorgente. Il risultato ha esattamente N fotogrammi, a partire da S, senza audio.
Stampa su stdout una riga JSON: {"tracks": n}.
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import warnings

BLOCK_PX = 30


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "json", video],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"]), s["r_frame_rate"]


def pixelate(img, box):
    import cv2
    h, w = img.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, int(round(box[2]))), min(h, int(round(box[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(1, (x2 - x1) // BLOCK_PX), max(1, (y2 - y1) // BLOCK_PX)),
                       interpolation=cv2.INTER_AREA)
    img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()

    warnings.filterwarnings("ignore")
    logging.disable(logging.INFO)
    sys.path.insert(0, a.scripts)
    import censor_plates as cp
    import ort_runtime

    w, h, rate = probe(a.video)
    clip = {"path": a.video, "source_in": round(a.start * cp.TICKS), "frames": a.frames, "w": w, "h": h}

    # 1. rilevamento (un fotogramma ogni `stride`, sempre l'ultimo)
    det = ort_runtime.create("yolo-v9-s-608-license-plate-end2end", a.conf, a.threads)
    frames = []
    for f, img in enumerate(cp.read_frames(clip)):
        frames.append(cp.detect_frame(det, img, "lower") if f % a.stride == 0 or f == a.frames - 1 else None)
    n = len(frames)
    if n and frames[-1] is None:  # il video è finito prima del previsto: analizza comunque l'ultimo
        frames[-1] = []
    tracks = cp.build_tracks(frames, w, h)
    per_frame = [[] for _ in range(n)]
    for t in tracks:
        for i, box in enumerate(t["boxes"]):
            if 0 <= t["start"] + i < n:
                per_frame[t["start"] + i].append(box)

    # 2. seconda decodifica: mosaico sulle targhe e codifica quasi senza perdite
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{w}x{h}", "-r", rate, "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "14", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    clip["frames"] = n
    for f, img in enumerate(cp.read_frames(clip)):
        img = img.copy()
        for box in per_frame[f] if f < n else []:
            pixelate(img, box)
        enc.stdin.write(img.tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("codifica della clip censurata fallita")
    print(json.dumps({"tracks": len(tracks), "frames": n}))


if __name__ == "__main__":
    main()
