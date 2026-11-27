"""Censura automatica delle targhe in una sequenza FilmCraft (effetto Mosaico + maschere animate).

Due fasi, sul file .fcproj SALVATO (FilmCraft non deve avere modifiche non salvate):

  censor_plates.py detect --project P.fcproj --sequence ID|NOME --work DIR [--conf 0.2] [--sheet-step 10]
                         [--stride 2] [--tiles lower|all|none] [--jobs 3] [--only CLIP,CLIP]
      Per ogni clip video della sequenza decodifica i fotogrammi sorgente usati, rileva le targhe
      (YOLOv9 ONNX, fotogramma intero + 5 riquadri sovrapposti per le targhe piccole), le collega
      in tracce nel tempo e scrive:
        DIR/detections.json   cache delle rilevazioni (riusata se la clip non è cambiata)
        DIR/tracks.json       tracce: per clip, [{start, boxes, conf, hits}]
        DIR/sheets/*.jpg      fogli di controllo: un fotogramma ogni --sheet-step, zone censurate
                              pixelate e numerate "#n" (n = indice della traccia nella clip)

  censor_plates.py apply --project P.fcproj --sequence ID|NOME --work DIR [--drop CLIP:N ...]
      Scrive nel progetto, per ogni clip con tracce, un effetto "mosaic" con una maschera per targa
      ("Targa 1", "Targa 2", …): percorso con un keyframe per fotogramma, opacità 0/100 (hold)
      fuori/dentro l'intervallo in cui la targa è visibile. Gli effetti mosaic creati in precedenza
      da questo script vengono sostituiti. --drop CLIP:N scarta la traccia #N della clip CLIP
      (falsi positivi visti nei fogli). Prima di scrivere salva una copia DIR/<progetto>.bak-AAAAMMGG-HHMMSS.
      Dopo: riaprire il progetto in FilmCraft (file.open) e controllare con render_frame.

Le maschere sono nello spazio pixel della sorgente e i keyframe in tempo sorgente, quindi la
censura resta giusta con qualsiasi scala/posizione (anche nel formato verticale 4:5 dezoomato o nel crop 9:16).
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from fractions import Fraction

TICKS = 254_016_000_000  # tick FilmCraft al secondo
MASK_PREFIX = "Targa "
MAX_GAP = 8  # fotogrammi senza rilevazione prima di chiudere una traccia
EXTEND = 3  # fotogrammi aggiunti prima/dopo ogni traccia (targa sfocata o tagliata dal bordo)


# ---------------------------------------------------------------- progetto

def load_project(path):
    with open(path) as f:
        return json.load(f)


def find_sequence(doc, key):
    items = doc["project"]["items"]
    for sid, it in items.items():
        seq = it.get("kind", {}).get("Sequence")
        if seq is not None and (sid == str(key) or it.get("name") == key):
            return sid, it, seq
    sys.exit(f"sequenza {key!r} non trovata nel progetto")


def clips_of(doc, seq):
    """Clip video della sequenza con i dati della sorgente."""
    items = doc["project"]["items"]
    out = []
    for track in seq.get("video_tracks", []):
        for c in track.get("items", []):
            media = items.get(str(c.get("item")), {}).get("kind", {}).get("Media")
            if not media or "File" not in media.get("media", {}):
                continue
            info = media.get("info", {})
            v = info.get("video")
            if not v:
                continue
            rate = (media.get("interpret") or {}).get("frame_rate") or v["frame_rate"]
            fps = Fraction(rate["num"], rate["den"])
            if c.get("reverse"):
                print(f"clip {c['id']}: riprodotta al contrario, saltata (censurarla a mano)", file=sys.stderr)
                continue
            speed = float(c.get("speed") or 1.0)
            tpf = Fraction(TICKS) / fps  # tick per fotogramma sorgente
            span = Fraction(c["duration"]) * Fraction(speed).limit_denominator(1000)
            n = max(1, math.ceil(span / tpf))
            out.append({
                "clip": c["id"], "path": media["media"]["File"]["path"], "w": int(v["width"]), "h": int(v["height"]),
                "source_in": int(c["source_in"]), "tpf": tpf, "frames": n, "ref": c,
            })
    return out


# ---------------------------------------------------------------- rilevamento

def nms(boxes, thr=0.4):
    keep = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        ok = True
        for k in keep:
            ix = max(0, min(b[2], k[2]) - max(b[0], k[0]))
            iy = max(0, min(b[3], k[3]) - max(b[1], k[1]))
            a = (b[2] - b[0]) * (b[3] - b[1])
            ak = (k[2] - k[0]) * (k[3] - k[1])
            if ix * iy / max(1, min(a, ak)) > thr:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep


def tile_boxes(w, h, tiles):
    """Riquadri sovrapposti in cui cercare anche le targhe piccole (oltre al fotogramma intero).
    "lower": due riquadri nella fascia bassa, dove stanno le targhe dei veicoli vicini (camera bassa);
    "all": quattro angoli + centro (più lento, per riprese con camera alta)."""
    if tiles == "none":
        return []
    tw, th = int(w * 0.6), int(h * 0.6)
    if tiles == "lower":
        return [(0, h - th, tw, th), (w - tw, h - th, tw, th)]
    tw, th = int(w * 0.575), int(h * 0.585)
    return [(0, 0, tw, th), (w - tw, 0, tw, th), (0, h - th, tw, th), (w - tw, h - th, tw, th),
            ((w - tw) // 2, (h - th) // 2, tw, th)]


def detect_frame(det, img, tiles="lower"):
    import numpy as np
    h, w = img.shape[:2]
    out = [[r.bounding_box.x1, r.bounding_box.y1, r.bounding_box.x2, r.bounding_box.y2, float(r.confidence)]
           for r in det.predict(img)]
    for tx, ty, tw, th in tile_boxes(w, h, tiles):
        for r in det.predict(np.ascontiguousarray(img[ty:ty + th, tx:tx + tw])):
            bb = r.bounding_box
            out.append([bb.x1 + tx, bb.y1 + ty, bb.x2 + tx, bb.y2 + ty, float(r.confidence)])
    return nms(out)


def detect_clip(args):
    """Processo separato: rileva le targhe su un fotogramma ogni `stride` di una clip."""
    c, conf, stride, tiles, threads = args
    import logging
    import warnings
    warnings.filterwarnings("ignore")
    logging.disable(logging.INFO)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ort_runtime
    det = ort_runtime.create("yolo-v9-s-608-license-plate-end2end", conf, threads)  # targhe: sempre CPU
    t0 = time.time()
    frames = [detect_frame(det, img, tiles) if f % stride == 0 or f == c["frames"] - 1 else None
              for f, img in enumerate(read_frames(c))]
    return c["clip"], frames, time.time() - t0


def read_frames(c):
    """Fotogrammi sorgente della clip (BGR), dal source_in in avanti."""
    import numpy as np
    w, h = c["w"], c["h"]
    start = c["source_in"] / TICKS
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", f"{start:.6f}", "-i", c["path"], "-frames:v",
                          str(c["frames"]), "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    try:
        for _ in range(c["frames"]):
            buf = p.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.wait()


# ---------------------------------------------------------------- tracciamento

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0


def predict(t, f):
    (fa, a), (fb, b) = (t["obs"][-2] if len(t["obs"]) > 1 else t["obs"][-1]), t["obs"][-1]
    if fb == fa:
        return b
    k = (f - fb) / (fb - fa)
    return [b[i] + (b[i] - a[i]) * k for i in range(4)]


def link(frames):
    tracks, done = [], []
    for f, boxes in enumerate(frames):
        if boxes is None:  # fotogramma non analizzato (--stride): verrà interpolato
            continue
        for t in list(tracks):
            if f - t["obs"][-1][0] > MAX_GAP:
                tracks.remove(t)
                done.append(t)
        pairs = []
        for ti, t in enumerate(tracks):
            p = predict(t, f)
            pw = p[2] - p[0]
            pc = ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2)
            gap = f - t["obs"][-1][0]
            for bi, b in enumerate(boxes):
                bc = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                d = math.hypot(pc[0] - bc[0], pc[1] - bc[1])
                if iou(p, b) > 0.05 or d < max(40, 0.9 * pw) * (1 + 0.3 * gap):
                    pairs.append((-iou(p, b), d, ti, bi))
        pairs.sort()
        tused, bused = set(), set()
        for _, _, ti, bi in pairs:
            if ti in tused or bi in bused:
                continue
            tused.add(ti)
            bused.add(bi)
            tracks[ti]["obs"].append((f, boxes[bi][:4]))
            tracks[ti]["conf"] = max(tracks[ti]["conf"], boxes[bi][4])
        for bi, b in enumerate(boxes):
            if bi not in bused:
                tracks.append({"obs": [(f, b[:4])], "conf": b[4]})
    return done + tracks


def densify(t, n, w, h):
    obs = t["obs"]
    f0, f1 = obs[0][0], obs[-1][0]
    boxes = {f0: obs[0][1], f1: obs[-1][1]}
    for (fa, a), (fb, b) in zip(obs, obs[1:]):
        for f in range(fa, fb + 1):
            k = (f - fa) / (fb - fa) if fb > fa else 0
            boxes[f] = [a[i] + (b[i] - a[i]) * k for i in range(4)]
    seq = [boxes[f] for f in range(f0, f1 + 1)]
    sm = []
    for i in range(len(seq)):  # media mobile a 3 per togliere il tremolio del rilevatore
        win = seq[max(0, i - 1): i + 2]
        sm.append([sum(b[j] for b in win) / len(win) for j in range(4)])
    v0 = [sm[0][j] - sm[1][j] for j in range(4)] if len(sm) > 1 else [0] * 4
    v1 = [sm[-1][j] - sm[-2][j] for j in range(4)] if len(sm) > 1 else [0] * 4
    pre = [[sm[0][j] + v0[j] * k for j in range(4)] for k in range(EXTEND, 0, -1) if f0 - k >= 0]
    post = [[sm[-1][j] + v1[j] * k for j in range(4)] for k in range(1, EXTEND + 1) if f1 + k < n]
    out = []
    for b in pre + sm + post:
        bw, bh = b[2] - b[0], b[3] - b[1]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hw = bw * 0.62 + 6  # margine generoso: la maschera deve coprire tutta la targa
        hh = max(bh * 0.75, bw * 0.14) + 6
        out.append([round(max(-50, cx - hw), 1), round(max(-50, cy - hh), 1),
                    round(min(w + 50, cx + hw), 1), round(min(h + 50, cy + hh), 1)])
    return {"start": f0 - len(pre), "boxes": out, "conf": round(t["conf"], 3), "hits": len(obs)}


def build_tracks(frames, w, h):
    keep = []
    for t in link(frames):
        if t["conf"] >= 0.5 or (len(t["obs"]) >= 3 and t["conf"] >= 0.3):
            keep.append(densify(t, len(frames), w, h))
    keep.sort(key=lambda t: (t["start"], t["boxes"][0][0]))
    return keep


# ---------------------------------------------------------------- fogli di controllo

def write_sheets(c, tracks, sheet_dir, step):
    import cv2
    import numpy as np
    w, h = c["w"], c["h"]
    tw, th = 640, int(round(640 * h / w))
    thumbs = []
    for f, frame in enumerate(read_frames(c)):
        if f % step:
            continue
        img = frame.copy()
        for n, t in enumerate(tracks):
            k = f - t["start"]
            if 0 <= k < len(t["boxes"]):
                x0, y0, x1, y1 = (int(v) for v in t["boxes"][k])
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
                if x1 > x0 and y1 > y0:
                    roi = img[y0:y1, x0:x1]
                    small = cv2.resize(roi, (max(1, (x1 - x0) // 30), max(1, (y1 - y0) // 30)), interpolation=cv2.INTER_AREA)
                    img[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
                    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 4)
                    cv2.putText(img, f"#{n}", (x0, max(30, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
        th_img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(th_img, f"clip {c['clip']} f{f}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(th_img, f"clip {c['clip']} f{f}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        thumbs.append(th_img)
    files = []
    for s in range(0, len(thumbs), 9):
        group = thumbs[s:s + 9]
        group += [np.zeros((th, tw, 3), np.uint8)] * (9 - len(group))
        grid = np.vstack([np.hstack(group[r * 3:r * 3 + 3]) for r in range(3)])
        f = os.path.join(sheet_dir, f"clip{c['clip']}_{s // 9}.jpg")
        cv2.imwrite(f, grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
        files.append(f)
    return files


# ---------------------------------------------------------------- comandi

def cmd_detect(a):
    doc = load_project(a.project)
    _, _, seq = find_sequence(doc, a.sequence)
    clips = clips_of(doc, seq)
    os.makedirs(a.work, exist_ok=True)
    sheet_dir = os.path.join(a.work, "sheets")
    shutil.rmtree(sheet_dir, ignore_errors=True)
    os.makedirs(sheet_dir)
    cache_path = os.path.join(a.work, "detections.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    # la cache vale finché non cambia il materiale (file, punto d'attacco, durata, soglia); le impostazioni
    # di velocità (--stride/--tiles) non la invalidano: per rifare una clip più accurata si usa --only
    keys = {str(c["clip"]): f"{c['path']}|{c['source_in']}|{c['frames']}|{a.conf}" for c in clips}
    only = {x.strip() for x in a.only.split(",")} if a.only else set()
    todo = [c for c in clips if str(c["clip"]) in only
            or cache.get(str(c["clip"]), {}).get("key", "").rsplit("|", 2)[0] != keys[str(c["clip"])]]
    if todo:
        jobs = max(1, min(a.jobs, len(todo)))
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ort_runtime
        threads = ort_runtime.threads_per_job(jobs)
        print(f"rilevamento su {len(todo)} clip, {jobs} processi x {threads} thread ({ort_runtime.describe()}), "
              f"1 fotogramma ogni {a.stride}, riquadri: {a.tiles}", flush=True)
        t0 = time.time()
        args = [({k: v for k, v in c.items() if k != "ref"}, a.conf, a.stride, a.tiles, threads) for c in todo]
        with mp.get_context("spawn").Pool(jobs) as pool:
            for clip, frames, secs in pool.imap_unordered(detect_clip, args):
                cache[str(clip)] = {"key": keys[str(clip)] + f"|{a.stride}|{a.tiles}", "frames": frames}
                with open(cache_path, "w") as f:
                    json.dump(cache, f)
                print(f"clip {clip}: {len(frames)} fotogrammi in {secs:.0f} s", flush=True)
        print(f"rilevamento: {time.time() - t0:.0f} s", flush=True)
    tracks = {}
    for c in clips:
        frames = cache[str(c["clip"])]["frames"]
        tracks[str(c["clip"])] = build_tracks(frames, c["w"], c["h"])
        write_sheets(c, tracks[str(c["clip"])], sheet_dir, a.sheet_step)
        summary = ", ".join(f"#{n}: f{t['start']}+{len(t['boxes'])} conf {t['conf']}" for n, t in enumerate(tracks[str(c["clip"])]))
        print(f"clip {c['clip']}: {len(tracks[str(c['clip'])])} targhe [{summary}]", flush=True)
    with open(os.path.join(a.work, "tracks.json"), "w") as f:
        json.dump(tracks, f)
    print(f"tracce: {sum(len(v) for v in tracks.values())}; fogli di controllo in {sheet_dir}")


def keyframe(time_, value, interp="Linear"):
    return {"time": int(time_), "value": value, "interp": interp, "out_influence": 1 / 3, "in_influence": 1 / 3}


def rect_path(b):
    x0, y0, x1, y1 = b
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return {"Path": {"vertices": [{"p": {"x": float(x), "y": float(y)}} for x, y in pts], "closed": True}}


def is_ours(effect):
    return effect.get("effect") == "mosaic" and any(m.get("name", "").startswith(MASK_PREFIX) for m in effect.get("masks", []))


def cmd_apply(a):
    doc = load_project(a.project)
    _, _, seq = find_sequence(doc, a.sequence)
    with open(os.path.join(a.work, "tracks.json")) as f:
        tracks = json.load(f)
    drops = {}
    for d in a.drop or []:
        clip, _, n = d.partition(":")
        drops.setdefault(clip, set()).add(int(n))
    os.makedirs(a.work, exist_ok=True)  # la copia di sicurezza va nella cartella di lavoro, non accanto al progetto
    backup = os.path.join(a.work, f"{os.path.basename(a.project)}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(a.project, backup)
    total = 0
    for c in clips_of(doc, seq):
        ref = c["ref"]
        ref["effects"] = [e for e in ref.get("effects", []) if not is_ours(e)]
        ts = [t for n, t in enumerate(tracks.get(str(c["clip"]), [])) if n not in drops.get(str(c["clip"]), set())]
        if not ts:
            continue
        sin, tpf, nframes = c["source_in"], c["tpf"], c["frames"]
        masks = []
        for i, t in enumerate(ts):
            start, boxes = t["start"], t["boxes"]
            end = start + len(boxes)
            at = lambda k: sin + round(k * tpf)  # noqa: E731
            op = []
            if start > 0:
                op.append(keyframe(at(0), {"Float": 0.0}, "Hold"))
            op.append(keyframe(at(start), {"Float": 100.0}, "Hold"))
            if end < nframes:
                op.append(keyframe(at(end), {"Float": 0.0}, "Hold"))
            masks.append({
                "name": f"{MASK_PREFIX}{i + 1}",
                "path": {"value": rect_path(boxes[0]), "keyframes": [keyframe(at(start + k), rect_path(b)) for k, b in enumerate(boxes)]},
                "feather": {"value": {"Float": 4.0}},
                "opacity": {"value": {"Float": 100.0}, "keyframes": op},
                "expansion": {"value": {"Float": 0.0}},
                "inverted": False,
                "mode": "Add",
                "track_method": "Position",
            })
        total += len(masks)
        ref["effects"].append({
            "effect": "mosaic",
            "enabled": True,
            "params": {
                "horizontal": {"value": {"Float": float(max(8, round(c["w"] / 30)))}},  # blocchi da ~30 px sorgente
                "vertical": {"value": {"Float": float(max(8, round(c["h"] / 30)))}},
                "sharp": {"value": {"Bool": False}},
                "softness": {"value": {"Float": 0.0}},
            },
            "masks": masks,
        })
    with open(a.project, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    print(f"maschere scritte: {total}; copia di sicurezza: {backup}")
    print("ora riaprire il progetto in FilmCraft (file.open) e controllare con render_frame")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--project", required=True)
    d.add_argument("--sequence", required=True)
    d.add_argument("--work", required=True)
    d.add_argument("--conf", type=float, default=0.2)
    d.add_argument("--sheet-step", type=int, default=10)
    d.add_argument("--stride", type=int, default=2, help="analizza 1 fotogramma ogni N (gli altri si interpolano)")
    d.add_argument("--tiles", choices=["none", "lower", "all"], default="lower",
                   help="riquadri aggiuntivi per le targhe piccole")
    d.add_argument("--jobs", type=int, default=3, help="clip analizzate in parallelo")
    d.add_argument("--only", help="id di clip separati da virgola: rianalizza solo queste (es. con --stride 1 --tiles all)")
    p = sub.add_parser("apply")
    p.add_argument("--project", required=True)
    p.add_argument("--sequence", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--drop", action="append", metavar="CLIP:N")
    a = ap.parse_args()
    {"detect": cmd_detect, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
