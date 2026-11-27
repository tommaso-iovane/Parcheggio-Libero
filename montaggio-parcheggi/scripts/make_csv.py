"""CSV degli episodi del reel (dove e quando è successo ognuno), da episodi.json già arricchito da geolocate.py.

    make_csv.py episodi.json --out movies/parcheggi/output/parcheggi_AAAAMMGG_indirizzi.csv

Usa solo gli episodi con il campo "ordine" (1, 2, …: posizione nel reel) e "inizio_reel" (secondi
dall'inizio del reel). Colonne: n; inizio_reel (mm:ss); tipo; descrizione; video; t_sorgente;
indirizzo; lat; lon; maps; fonte; data_ora (UTC: inizio registrazione del video + t).
Separatore ";" e codifica UTF-8 con BOM, così Excel lo apre bene.

Scrive anche un .txt con le coordinate, una coppia "lat,lon" per riga nell'ordine del reel (gli
episodi senza coordinate vengono saltati e segnalati). Di default sta accanto al CSV:
parcheggi_AAAAMMGG_indirizzi.csv -> parcheggi_AAAAMMGG_coordinate.txt (cambialo con --coords).
"""
import argparse
import csv
import datetime as dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--coords", help="file .txt delle coordinate (default: accanto al CSV)")
    ap.add_argument("--tz", default="Europe/Rome")
    a = ap.parse_args()
    doc = json.load(open(a.episodes))
    eps = doc["episodes"] if isinstance(doc, dict) else doc
    eps = sorted((e for e in eps if e.get("ordine") is not None), key=lambda e: e["ordine"])
    if not eps:
        sys.exit("nessun episodio con il campo 'ordine'")
    sys.path.insert(0, HERE)
    import geolocate
    starts = {}
    for e in eps:
        f = e["file"]
        if f not in starts:
            info = geolocate.probe(f)
            starts[f] = geolocate.video_start_utc(info, geolocate.video_gps(f, info), a.tz)[0]
    with open(a.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["n", "inizio_reel", "tipo", "descrizione", "video", "t_sorgente", "indirizzo", "lat", "lon", "maps",
                    "fonte", "data_ora"])
        for e in eps:
            t = e.get("t", (e["start"] + e["end"]) / 2)
            s = int(round(e["inizio_reel"]))
            start = starts[e["file"]]
            when = (start + dt.timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S UTC") if start else ""
            w.writerow([e["ordine"], f"{s // 60:02d}:{s % 60:02d}", e.get("tipo", ""), e.get("descrizione", ""),
                        os.path.basename(e["file"]), t, e.get("indirizzo", ""), e.get("lat", ""), e.get("lon", ""),
                        e.get("maps", ""), e.get("fonte", ""), when])
    print(f"{len(eps)} righe -> {a.out}")
    coords = a.coords or coords_path(a.out)
    pairs, missing = [], []
    for e in eps:
        lat, lon = e.get("lat"), e.get("lon")
        if lat in (None, "") or lon in (None, ""):
            missing.append(e["ordine"])
        else:
            pairs.append(f"{lat},{lon}")
    with open(coords, "w", encoding="utf-8") as fh:
        fh.write("".join(p + "\n" for p in pairs))
    print(f"{len(pairs)} coordinate -> {coords}")
    if missing:
        print(f"senza coordinate (saltati): episodi {', '.join(map(str, missing))}", file=sys.stderr)


def coords_path(csv_path):
    base, _ = os.path.splitext(csv_path)
    if base.endswith("_indirizzi"):
        base = base[: -len("_indirizzi")]
    return base + "_coordinate.txt"


if __name__ == "__main__":
    main()
