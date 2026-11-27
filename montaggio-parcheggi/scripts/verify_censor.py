"""Verifica il video esportato: cerca targhe ancora nitide (non censurate) fotogramma per fotogramma.

    verify_censor.py VIDEO.mp4 --out DIR [--stride 2] [--min-width 45] [--conf 0.45]

Rileva le targhe sul fotogramma intero e su due riquadri quadrati (in alto e in basso nel formato verticale, 4:5 o 9:16).
Una rilevazione conta come "targa scoperta" se è abbastanza grande da essere leggibile
(--min-width px nel video finale) e NON è pixelata: il mosaico lascia blocchi piatti, quindi si
misura il dettaglio fine (varianza del laplaciano) dentro il riquadro.
Scrive DIR/residui.json (eventi: inizio/fine in secondi del video, riquadro, nitidezza) e
DIR/residui_NN.jpg (fotogrammi con le targhe scoperte cerchiate in rosso) ed esce con codice 1 se
ne trova, 0 se il video è pulito.
"""
import argparse
import json
import os
import subprocess
import sys


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
                         capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s.get("codec_type") == "video")
    num, den = (int(x) for x in v["r_frame_rate"].split("/"))
    return int(v["width"]), int(v["height"]), num / den, float(info["format"]["duration"])


def detail(roi):
    """Dettaglio fine di una zona: mediana della differenza media tra righe (e colonne) adiacenti.
    In un mosaico righe e colonne vicine sono identiche dentro ogni blocco (valore ~0-2, solo rumore
    di compressione); sulle lettere di una targa leggibile cambiano a ogni riga (valori > 5)."""
    import numpy as np
    if roi.shape[0] < 6 or roi.shape[1] < 6:
        return 0.0
    r = roi.astype(np.float32)
    rows = np.abs(np.diff(r, axis=0)).mean(axis=1)
    cols = np.abs(np.diff(r, axis=1)).mean(axis=0)
    return round(float(max(np.median(rows), np.median(cols))), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-width", type=int, default=45, help="larghezza minima (px nel video) di una targa leggibile")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--sharp", type=float, default=5.0, help="dettaglio fine sopra cui la targa è nitida (mosaico ~0-2)")
    a = ap.parse_args()

    import logging
    import warnings
    warnings.filterwarnings("ignore")
    logging.disable(logging.INFO)
    import cv2
    import numpy as np

    w, h, fps, dur = probe(a.video)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ort_runtime
    det = ort_runtime.create("yolo-v9-s-608-license-plate-end2end", a.conf, None)  # targhe: sempre CPU
    print(f"runtime: {ort_runtime.describe()}", flush=True)
    side = min(w, h)
    tiles = [(0, 0, w, h)]
    if h > w:  # verticale: due quadrati, alto e basso
        tiles += [(0, 0, side, side), (0, h - side, side, side)]
    else:
        tiles += [(0, 0, side, side), (w - side, 0, side, side)]
    os.makedirs(a.out, exist_ok=True)
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", a.video, "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE)
    hits, frames_with = [], {}
    k = 0
    while True:
        buf = p.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        if k % a.stride == 0:
            img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            found = []
            for tx, ty, tw, th in tiles:
                crop = img if (tw, th) == (w, h) else np.ascontiguousarray(img[ty:ty + th, tx:tx + tw])
                for r in det.predict(crop):
                    b = r.bounding_box
                    x0, y0, x1, y1 = b.x1 + tx, b.y1 + ty, b.x2 + tx, b.y2 + ty
                    if x1 - x0 < a.min_width:
                        continue
                    if any(min(x1, f[2]) - max(x0, f[0]) > 0.5 * (x1 - x0) and min(y1, f[3]) - max(y0, f[1]) > 0 for f in found):
                        continue
                    roi = gray[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
                    sharp = detail(roi)
                    found.append([x0, y0, x1, y1, round(float(r.confidence), 3), round(sharp, 1)])
            for f in found:
                if f[5] >= a.sharp:
                    hits.append({"t": round(k / fps, 3), "box": f[:4], "conf": f[4], "sharp": f[5]})
                    frames_with.setdefault(k, (img.copy(), []))[1].append(f)
        k += 1
    p.wait()
    # raggruppa in eventi (stessa zona, fotogrammi vicini)
    events = []
    for hgt in hits:
        for e in events:
            lb = e["last_box"]
            if hgt["t"] - e["end"] <= 0.5 and abs((hgt["box"][0] + hgt["box"][2]) - (lb[0] + lb[2])) < 3 * (lb[2] - lb[0]):
                e["end"] = hgt["t"]
                e["last_box"] = hgt["box"]
                e["n"] += 1
                e["max_conf"] = max(e["max_conf"], hgt["conf"])
                e["max_sharp"] = max(e["max_sharp"], hgt["sharp"])
                break
        else:
            events.append({"start": hgt["t"], "end": hgt["t"], "box": hgt["box"], "last_box": hgt["box"], "n": 1,
                           "max_conf": hgt["conf"], "max_sharp": hgt["sharp"]})
    for e in events:
        e.pop("last_box")
    with open(os.path.join(a.out, "residui.json"), "w") as f:
        json.dump({"video": a.video, "events": events}, f, indent=1)
    # provini: un fotogramma per evento, targa scoperta cerchiata
    tiles_img = []
    for e in events:
        kf = min(frames_with, key=lambda kk: abs(kk / fps - e["start"]))
        img, boxes = frames_with[kf]
        img = img.copy()
        for b in boxes:
            cv2.rectangle(img, (b[0] - 10, b[1] - 10), (b[2] + 10, b[3] + 10), (0, 0, 255), 6)
        t = cv2.resize(img, (360, int(360 * h / w)), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"{e['start']:.1f}-{e['end']:.1f}s", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        tiles_img.append(t)
    for s in range(0, len(tiles_img), 8):
        g = tiles_img[s:s + 8]
        g += [np.zeros_like(tiles_img[0])] * (8 - len(g))
        cv2.imwrite(os.path.join(a.out, f"residui_{s // 8:02d}.jpg"), np.vstack([np.hstack(g[:4]), np.hstack(g[4:])]))
    print(f"{a.video}: {dur:.1f} s, {k} fotogrammi; targhe nitide trovate: {len(hits)} rilevazioni in {len(events)} eventi")
    for e in events:
        print(f"  {e['start']:6.2f}-{e['end']:6.2f} s  riquadro {e['box']}  conf {e['max_conf']}  nitidezza {e['max_sharp']}  ({e['n']} fotogrammi)")
    sys.exit(1 if events else 0)


if __name__ == "__main__":
    main()
