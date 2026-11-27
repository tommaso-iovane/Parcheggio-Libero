"""Fogli provini e picchi audio per cercare gli episodi in un video lungo (GoPro).

    scan_video.py VIDEO --out DIR [--every 2] [--start S] [--end S] [--cols 4] [--rows 4] [--thumb 480]

Scrive DIR/<nome>_sheet_NNN.jpg (miniature con il tempo sorgente in secondi, "t=123.5") e
DIR/<nome>_audio_peaks.txt: i momenti in cui l'audio supera di molto il livello circostante
(clacson, frenate, urla), utili per trovare i "close call". Usare --start/--end con --every
piccolo (0.25) per rifinire i punti di attacco e di stacco di un episodio.
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                         capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s.get("codec_type") == "video")
    has_audio = any(s.get("codec_type") == "audio" for s in info["streams"])
    return int(v["width"]), int(v["height"]), float(info["format"]["duration"]), has_audio


def sheets(path, out, every, start, end, cols, rows, thumb):
    w, h, dur, _ = probe(path)
    end = min(end if end is not None else dur, dur)
    tw, th = thumb, int(round(thumb * h / w))
    name = os.path.splitext(os.path.basename(path))[0]
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", f"{start}", "-to", f"{end}", "-i", path, "-an",
           "-vf", f"fps=1/{every},scale={tw}:{th}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    per = cols * rows
    tiles, n_sheet, k = [], 0, 0
    written = []

    def flush():
        nonlocal tiles, n_sheet
        if not tiles:
            return
        tiles += [np.zeros((th, tw, 3), np.uint8)] * (per - len(tiles))
        grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
        f = os.path.join(out, f"{name}_sheet_{n_sheet:03d}.jpg")
        cv2.imwrite(f, grid, [cv2.IMWRITE_JPEG_QUALITY, 82])
        written.append(f)
        tiles, n_sheet = [], n_sheet + 1

    while True:
        buf = p.stdout.read(tw * th * 3)
        if len(buf) < tw * th * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(th, tw, 3).copy()
        t = start + k * every
        label = f"t={t:.2f}" if every < 1 else f"t={t:.1f}"
        cv2.putText(img, label, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, label, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(img)
        k += 1
        if len(tiles) == per:
            flush()
    flush()
    p.wait()
    return written, dur


def audio_peaks(path, out, start, end, top=40):
    _, _, dur, has_audio = probe(path)
    if not has_audio:
        return None
    end = min(end if end is not None else dur, dur)
    sr = 8000
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{start}", "-to", f"{end}", "-i", path, "-vn",
                          "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    win = sr // 10  # 100 ms
    n = len(a) // win
    if n < 20:
        return None
    rms = np.sqrt(np.mean(a[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    half = 50  # ±5 s di contesto
    base = np.array([np.median(db[max(0, i - half): i + half + 1]) for i in range(n)])
    excess = db - base
    events = []
    i = 0
    while i < n:
        if excess[i] > 8:
            j = i
            while j + 1 < n and excess[j + 1] > 6:
                j += 1
            k = i + int(np.argmax(excess[i:j + 1]))
            events.append((float(excess[k]), start + k * 0.1, (j - i + 1) * 0.1))
            i = j + 1
        else:
            i += 1
    events.sort(reverse=True)
    name = os.path.splitext(os.path.basename(path))[0]
    f = os.path.join(out, f"{name}_audio_peaks.txt")
    with open(f, "w") as fh:
        fh.write("# t (s sorgente)\t+dB sul contesto\tdurata (s)\n")
        for ex, t, d in sorted(events[:top], key=lambda e: e[1]):
            fh.write(f"{t:.1f}\t+{ex:.1f}\t{d:.1f}\n")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--thumb", type=int, default=480)
    ap.add_argument("--no-audio", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    written, dur = sheets(a.video, a.out, a.every, a.start, a.end, a.cols, a.rows, a.thumb)
    print(f"{a.video}: {dur:.1f} s, {len(written)} fogli in {a.out}")
    if not a.no_audio:
        f = audio_peaks(a.video, a.out, a.start, a.end)
        print("picchi audio:", f or "nessuna traccia audio")


if __name__ == "__main__":
    main()
