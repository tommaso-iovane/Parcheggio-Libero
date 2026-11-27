"""Indirizzo (via, civico, città) di istanti di un video GoPro, da GPX o dal GPS registrato nel video.

    geolocate.py VIDEO --times 12.5 300 …            stampa posizione e indirizzo per ogni istante (s sorgente)
    geolocate.py VIDEO --episodes episodi.json        aggiunge lat/lon/indirizzo/maps a ogni episodio del file
                                                      (usa "t" se c'è, altrimenti il centro tra "start" ed "end")
    opzioni: --gpx FILE (forza un GPX)  --no-gpx  --tz Europe/Rome  --json OUT

Fonte della posizione, in ordine:
 1. un file .gpx nella cartella del video (o indicato con --gpx) con nome uguale o diverso di un solo
    carattere (GH010028.gpx ↔ GH020028.mp4), MA solo se i suoi orari coprono l'istante richiesto.
    GoPro numera i capitoli GH01…, GH02…: un GPX del capitolo precedente non copre il video successivo.
 2. il GPS registrato nel video stesso (traccia "GoPro MET", formato GPMF): GoPro lo scrive sempre
    quando il GPS è acceso ed è già allineato ai fotogrammi.
L'ora UTC d'inizio del video si ricava dal GPS del video (GPSU); in mancanza, da creation_time, che
le GoPro scrivono in ora locale marcata come UTC (--tz per correggerla).

Geocoding inverso: Nominatim (OpenStreetMap), gratuito, max 1 richiesta/s, risultati in cache
(~/.cache/montaggio-parcheggi/geocode.json). Nessun dato personale viene inviato: solo le coordinate.
"""
import argparse
import datetime as dt
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

CACHE = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "montaggio-parcheggi", "geocode.json")
USER_AGENT = "montaggio-parcheggi-skill/1.0 (FilmCraft video tool)"
_last_request = [0.0]


# ---------------------------------------------------------------- video

def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", video],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def gpmf_stream(info):
    for s in info["streams"]:
        if s.get("codec_tag_string") == "gpmd" or "GoPro MET" in s.get("tags", {}).get("handler_name", ""):
            return s["index"]
    return None


def _walk(buf, out):
    i = 0
    while i + 8 <= len(buf):
        key = buf[i:i + 4]
        typ, ssize = buf[i + 4], buf[i + 5]
        rep = struct.unpack(">H", buf[i + 6:i + 8])[0]
        n = ssize * rep
        data = buf[i + 8:i + 8 + n]
        if typ == 0:
            _walk(data, out)
        elif key == b"SCAL":
            fmt = {ord("l"): "i", ord("L"): "I", ord("s"): "h", ord("S"): "H"}.get(typ)
            if fmt:
                out["scal"] = struct.unpack(">" + fmt * (n // struct.calcsize(fmt)), data)
        elif key == b"GPSU":
            out["gpsu"] = data.decode("latin1", "replace")
        elif key == b"GPSF" and n >= 4:
            out["fix"] = struct.unpack(">I", data[:4])[0]
        elif key == b"GPSP" and n >= 2:
            out["dop"] = struct.unpack(">H", data[:2])[0] / 100
        elif key == b"GPS5" and typ == ord("l"):
            vals = struct.unpack(">" + "i" * (n // 4), data)
            out["gps5"] = [vals[k:k + 5] for k in range(0, len(vals) - 4, 5)]
            out["gps_scal"] = out.get("scal")
        i += 8 + ((n + 3) & ~3)


def parse_gpsu(s):
    m = re.match(r"(\d\d)(\d\d)(\d\d)(\d\d)(\d\d)(\d\d(?:\.\d+)?)", s.strip())
    if not m:
        return None
    y, mo, d, h, mi, sec = m.groups()
    return dt.datetime(2000 + int(y), int(mo), int(d), int(h), int(mi), tzinfo=dt.timezone.utc) + dt.timedelta(seconds=float(sec))


def video_gps(video, info):
    """[(t_video_s, lat, lon, utc)] dal GPS interno (solo campioni con fix 2D/3D e DOP accettabile)."""
    idx = gpmf_stream(info)
    if idx is None:
        return []
    pk = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(idx), "-show_entries",
                         "packet=pts_time,duration_time,size", "-of", "csv=p=0", video], capture_output=True, text=True).stdout.split()
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", video, "-map", f"0:{idx}", "-codec", "copy", "-f", "data", "-"],
                         capture_output=True).stdout
    pts, off = [], 0
    for line in pk:
        parts = line.split(",")
        if len(parts) < 3:
            continue
        try:
            t, d, size = float(parts[0]), float(parts[1]), int(parts[2])
        except ValueError:
            continue
        out = {}
        _walk(raw[off:off + size], out)
        off += size
        s = out.get("gps_scal")
        samples = out.get("gps5") or []
        if not samples or not s or len(s) < 2 or out.get("fix", 0) < 2 or out.get("dop", 99) > 10:
            continue
        utc0 = parse_gpsu(out.get("gpsu", ""))
        for i, g in enumerate(samples):
            ts = t + d * i / len(samples)
            utc = utc0 + dt.timedelta(seconds=d * i / len(samples)) if utc0 else None
            speed = g[3] / s[3] if len(s) > 3 and s[3] else None  # velocità 2D, m/s
            pts.append((ts, g[0] / s[0], g[1] / s[1], utc, speed))
    return pts


def speed_profile(video, step=0.5):
    """[(t, m/s)] velocità GPS mediata su finestre di `step` s; [] se il video non ha GPS."""
    pts = [(p[0], p[4]) for p in video_gps(video, probe(video)) if p[4] is not None]
    if not pts:
        return []
    out, k, acc = [], 0, []
    t_end = pts[-1][0]
    t = 0.0
    while t <= t_end:
        acc = []
        while k < len(pts) and pts[k][0] < t + step:
            if pts[k][0] >= t:
                acc.append(pts[k][1])
            k += 1
        if acc:
            out.append((round(t + step / 2, 3), sum(acc) / len(acc)))
        t += step
    return out


def video_start_utc(info, gps, tz):
    for p in gps:
        if p[3]:
            return p[3] - dt.timedelta(seconds=p[0]), "GPS del video"
    ct = info["format"].get("tags", {}).get("creation_time")
    if not ct:
        return None, "sconosciuta"
    naive = dt.datetime.fromisoformat(ct.replace("Z", "")).replace(tzinfo=None)
    try:
        from zoneinfo import ZoneInfo
        return naive.replace(tzinfo=ZoneInfo(tz)).astimezone(dt.timezone.utc), f"creation_time come ora locale {tz}"
    except Exception:
        return naive.replace(tzinfo=dt.timezone.utc), "creation_time come UTC"


# ---------------------------------------------------------------- gpx

def similar_gpx(video):
    folder = os.path.dirname(os.path.abspath(video))
    base = os.path.splitext(os.path.basename(video))[0].lower()
    out = []
    for f in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(f)
        if ext.lower() != ".gpx":
            continue
        s = stem.lower()
        diff = sum(a != b for a, b in zip(s, base)) if len(s) == len(base) else 99
        if diff <= 1:
            out.append((diff, os.path.join(folder, f)))
    return [p for _, p in sorted(out)]


def read_gpx(path):
    pts = []
    for el in ET.parse(path).getroot().iter():
        if not el.tag.endswith("trkpt"):
            continue
        t = next((c.text for c in el if c.tag.endswith("time")), None)
        pdop = next((c.text for c in el if c.tag.endswith("pdop")), None)
        if not t or (pdop and float(pdop) > 10):
            continue
        utc = dt.datetime.fromisoformat(t.strip().replace("Z", "+00:00"))
        pts.append((utc, float(el.get("lat")), float(el.get("lon"))))
    pts.sort()
    return pts


def interp(points, key):
    """points: lista ordinata di (chiave, lat, lon, …); interpolazione lineare in `key`."""
    if not points or key < points[0][0] or key > points[-1][0]:
        return None
    lo, hi = 0, len(points) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if points[mid][0] <= key:
            lo = mid
        else:
            hi = mid
    a, b = points[lo], points[hi]
    span = (b[0] - a[0]).total_seconds() if isinstance(key, dt.datetime) else b[0] - a[0]
    k = 0 if span == 0 else ((key - a[0]).total_seconds() if isinstance(key, dt.datetime) else key - a[0]) / span
    return a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k


# ---------------------------------------------------------------- geocoding

def load_cache():
    try:
        return json.load(open(CACHE))
    except (OSError, ValueError):
        return {}


def reverse(lat, lon, cache):
    key = f"{lat:.5f},{lon:.5f}"
    if key in cache:
        return cache[key]
    wait = 1.1 - (time.time() - _last_request[0])
    if wait > 0:
        time.sleep(wait)
    url = "https://nominatim.openstreetmap.org/reverse?" + urllib.parse.urlencode(
        {"format": "jsonv2", "lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "zoom": 18, "addressdetails": 1, "accept-language": "it"})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.load(r)
    except Exception as e:  # rete assente, limite superato…
        _last_request[0] = time.time()
        return {"error": str(e)}
    _last_request[0] = time.time()
    a = data.get("address", {})
    road = a.get("road") or a.get("pedestrian") or a.get("cycleway") or a.get("square") or a.get("footway") or ""
    city = a.get("city") or a.get("town") or a.get("village") or a.get("municipality") or ""
    street = " ".join(x for x in (road, a.get("house_number", "")) if x)
    res = {"via": road, "civico": a.get("house_number", ""), "quartiere": a.get("suburb") or a.get("quarter") or "",
           "citta": city, "indirizzo": ", ".join(x for x in (street, city) if x) or data.get("display_name", "")}
    cache[key] = res
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(cache, open(CACHE, "w"), ensure_ascii=False, indent=0)
    return res


# ---------------------------------------------------------------- main

def locate(video, times, gpx=None, use_gpx=True, tz="Europe/Rome"):
    info = probe(video)
    dur = float(info["format"]["duration"])
    vgps = video_gps(video, info)
    start, how = video_start_utc(info, vgps, tz)
    sources = []
    gpx_files = [gpx] if gpx else (similar_gpx(video) if use_gpx else [])
    notes = [f"inizio video: {start.isoformat() if start else '?'} ({how})"]
    for g in gpx_files:
        pts = read_gpx(g)
        if not pts:
            notes.append(f"{os.path.basename(g)}: nessun punto valido")
            continue
        if start and (pts[-1][0] < start or pts[0][0] > start + dt.timedelta(seconds=dur)):
            notes.append(f"{os.path.basename(g)} copre {pts[0][0]:%H:%M:%S}–{pts[-1][0]:%H:%M:%S} UTC, il video "
                         f"{start:%H:%M:%S}–{start + dt.timedelta(seconds=dur):%H:%M:%S} UTC: non corrisponde "
                         "(probabilmente è di un altro capitolo), ignorato")
            continue
        sources.append(("gpx:" + os.path.basename(g), pts))
    if vgps:
        sources.append(("GPS del video", [(p[0], p[1], p[2]) for p in vgps]))
    elif not sources:
        notes.append("nessuna fonte GPS: né GPX corrispondente né GPS registrato nel video")
    cache = load_cache()
    out = []
    for t in times:
        pos, src = None, None
        for name, pts in sources:
            key = start + dt.timedelta(seconds=t) if name.startswith("gpx:") else t
            if name.startswith("gpx:") and not start:
                continue
            pos = interp(pts, key)
            if pos:
                src = name
                break
        row = {"t": t, "fonte": src}
        if pos:
            lat, lon = pos
            row.update({"lat": round(lat, 6), "lon": round(lon, 6),
                        "maps": f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=19/{lat:.6f}/{lon:.6f}"})
            row.update(reverse(lat, lon, cache))
        out.append(row)
    return out, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--times", type=float, nargs="*")
    ap.add_argument("--episodes", help="JSON con una lista di episodi (o {'episodes': [...]}) da arricchire")
    ap.add_argument("--gpx")
    ap.add_argument("--no-gpx", action="store_true")
    ap.add_argument("--tz", default="Europe/Rome")
    ap.add_argument("--json", help="scrive qui i risultati")
    a = ap.parse_args()
    eps, wrapper = None, None
    times = list(a.times or [])
    if a.episodes:
        doc = json.load(open(a.episodes))
        wrapper = doc if isinstance(doc, dict) else None
        eps = doc["episodes"] if isinstance(doc, dict) else doc
        mine = [e for e in eps if not e.get("file") or os.path.basename(e["file"]) == os.path.basename(a.video)]
        times += [e["t"] if "t" in e else (e["start"] + e["end"]) / 2 for e in mine]
    res, notes = locate(a.video, times, a.gpx, not a.no_gpx, a.tz)
    for n in notes:
        print("·", n, file=sys.stderr)
    for r in res:
        print(f"{r['t']:8.1f} s  {r.get('indirizzo') or r.get('error') or 'posizione sconosciuta'}"
              f"  [{r.get('fonte') or '-'}{', %.6f,%.6f' % (r['lat'], r['lon']) if 'lat' in r else ''}]")
    if eps is not None:
        it = iter(res[len(a.times or []):])
        for e in eps:
            if not e.get("file") or os.path.basename(e["file"]) == os.path.basename(a.video):
                r = next(it)
                e.update({k: r[k] for k in ("lat", "lon", "indirizzo", "via", "civico", "citta", "maps", "fonte") if k in r})
        json.dump(wrapper if wrapper is not None else eps, open(a.episodes, "w"), ensure_ascii=False, indent=1)
        print(f"episodi aggiornati: {a.episodes}", file=sys.stderr)
    if a.json:
        json.dump({"notes": notes, "results": res}, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
