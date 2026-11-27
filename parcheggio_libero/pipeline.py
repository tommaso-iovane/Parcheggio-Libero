"""Il job completo: candidati -> validazione LLM -> indirizzi -> censura targhe -> montaggio -> export."""
import csv
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from . import llm
from .settings import LLM_CLAUDE_CODE, SKILL_SCRIPTS, Settings, videos_dir

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "parcheggio-libero")

OUT_W, OUT_H = 1080, 1350          # 4:5 per Instagram
VIDEO_Y, VIDEO_H = 60, 1080        # banda nera 0-60, video 60-1140, sottotitolo 1140-1350
FPS = 30
CLIP_LEAD, CLIP_TAIL = 2.5, 0.5    # una clip va da t-2,5 s a t+0,5 s
MAX_PER_STREET = 2
LLM_WORKERS = 4
CENSOR_JOBS = 3

STEPS = ["Preparazione ambiente", "Rilevamento veicoli e targhe", "Analisi candidati",
         "Validazione con LLM", "Indirizzi (OpenStreetMap)", "Censura targhe", "Montaggio",
         "Musica ed export", "Verifica censura"]


class Cancelled(Exception):
    pass


class JobError(Exception):
    pass


class Job:
    def __init__(self, video, settings: Settings, log=print, progress=lambda i, n, text: None):
        self.video = os.path.abspath(video)
        self.settings = settings
        self.log = log
        self._progress = progress
        self.cancel_event = threading.Event()
        self._procs = set()
        self._lock = threading.Lock()
        stem = os.path.splitext(os.path.basename(self.video))[0]
        st = os.stat(self.video)
        key = hashlib.sha1(f"{self.video}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:10]
        self.work = os.path.join(CACHE_DIR, "jobs", f"{stem}_{key}")
        self.stem = stem
        self.py = None

    # ------------------------------------------------------------ utilità

    def cancel(self):
        self.cancel_event.set()
        with self._lock:
            for p in list(self._procs):
                try:
                    p.kill()
                except OSError:
                    pass

    def _check(self):
        if self.cancel_event.is_set():
            raise Cancelled()

    def step(self, i, extra=""):
        self._check()
        text = STEPS[i] + (f" – {extra}" if extra else "")
        self.log(f"\n== {i + 1}/{len(STEPS)} {text}")
        self._progress(i, len(STEPS), text)

    def run_cmd(self, cmd, quiet=False, capture=False, ok_codes=(0,)):
        """Esegue un comando; mostra l'output nel log (se non quiet) e lo restituisce."""
        self._check()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             stdin=subprocess.DEVNULL, errors="replace")
        with self._lock:
            self._procs.add(p)
        lines = []
        try:
            for line in p.stdout:
                line = line.rstrip()
                lines.append(line)
                if not quiet and line:
                    self.log(line)
            code = p.wait()
        finally:
            with self._lock:
                self._procs.discard(p)
        self._check()
        if code not in ok_codes:
            tail = "\n".join(lines[-15:])
            raise JobError(f"comando fallito ({code}): {os.path.basename(cmd[0])} {cmd[1] if len(cmd) > 1 else ''}\n{tail}")
        return (code, "\n".join(lines)) if capture else code

    # ------------------------------------------------------------ job

    def run(self):
        os.makedirs(self.work, exist_ok=True)
        music = self.settings.music_path()
        for tool in ("ffmpeg", "ffprobe", "uv"):
            if not shutil.which(tool):
                raise JobError(f"manca `{tool}` nel PATH")
        if not music:
            raise JobError("nessuna musica: mettine una in assets/music o sceglila nelle impostazioni")
        if self.settings.llm_mode == LLM_CLAUDE_CODE:
            llm.check_claude_code()
        self.log(f"Video: {self.video}\nCartella di lavoro: {self.work}\nMusica: {music}")

        # 1. ambiente Python della skill (modelli ONNX)
        self.step(0)
        self.py = self._setup_venv()

        # 2-3. candidati
        det_dir = os.path.join(self.work, "parcheggi")
        det_json = os.path.join(det_dir, self.stem + ".det.json")
        self.step(1, "può richiedere vari minuti" if not os.path.exists(det_json) else "già fatto")
        if not os.path.exists(det_json):
            self.run_cmd([self.py, os.path.join(SKILL_SCRIPTS, "find_parking.py"), "detect", self.video,
                          "--work", det_dir])
        self.step(2)
        self.run_cmd([self.py, os.path.join(SKILL_SCRIPTS, "find_parking.py"), "analyze", self.video,
                      "--work", det_dir, "--no-sheets"])
        with open(os.path.join(det_dir, self.stem + ".parking.json")) as f:
            parking = json.load(f)
        candidates = parking["episodes"]
        if not candidates:
            raise JobError("nessun candidato trovato nel video")

        # 4. validazione LLM
        self.step(3, f"{len(candidates)} candidati")
        kept = self._validate(candidates)
        if not kept:
            raise JobError("l'LLM non ha confermato nessun parcheggio irregolare")

        # 5. indirizzi
        self.step(4)
        self._geolocate(kept)
        selected = self._select(kept)
        self.log(f"Clip nel montaggio: {len(selected)}")

        # 6. censura targhe
        self.step(5, f"{len(selected)} clip")
        w, h, fps = probe_video(self.video)
        clips_dir = os.path.join(self.work, "clips")
        shutil.rmtree(clips_dir, ignore_errors=True)
        os.makedirs(clips_dir)
        plates = self._censor(selected, fps, clips_dir)

        # 7. montaggio
        self.step(6)
        font = find_font()
        parts = []
        t_reel = 0.0
        for i, ep in enumerate(selected):
            self._check()
            out = os.path.join(clips_dir, f"comp_{i:02d}.mp4")
            self._compose(ep, w, h, font, out, last=(i == len(selected) - 1))
            parts.append(out)
            ep["ordine"], ep["inizio_reel"] = i + 1, round(t_reel, 2)
            t_reel += ep["durata"]
            self.log(f"  {i + 1}. {fmt_t(ep['t'])}  {ep.get('indirizzo') or '(senza indirizzo)'}  – {ep['descrizione']}")

        # 8. musica ed export
        self.step(7)
        out_path = unique_path(os.path.join(videos_dir(), f"parcheggi_{dt.datetime.now():%Y%m%d_%H%M}.mp4"))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        self._export(parts, music, t_reel, out_path)
        csv_path = os.path.splitext(out_path)[0] + "_indirizzi.csv"
        write_csv(selected, self.video, csv_path)
        with open(os.path.join(self.work, "episodi.json"), "w") as f:
            json.dump(selected, f, ensure_ascii=False, indent=1)

        # 9. controllo: targhe ancora leggibili nel video finale
        self.step(8, "circa 5 s di calcolo per secondo di video")
        residual = self._verify(out_path)

        return {"output": out_path, "csv": csv_path, "clips": len(selected), "duration": t_reel,
                "candidates": len(candidates), "validated": len(kept), "plates": plates,
                "residual": residual, "music": os.path.basename(music)}

    # ------------------------------------------------------------ passi

    def _setup_venv(self):
        script = os.path.join(SKILL_SCRIPTS, "setup_venv.sh")
        p = subprocess.run(["bash", script], capture_output=True, text=True)
        if p.stderr.strip():
            self.log(p.stderr.strip())
        if p.returncode != 0:
            raise JobError(f"creazione dell'ambiente fallita:\n{p.stderr[-800:]}")
        py = p.stdout.strip().splitlines()[-1]
        self.log(f"Python della skill: {py}")
        return py

    def _validate(self, candidates):
        img_dir = os.path.join(self.work, "llm")
        os.makedirs(img_dir, exist_ok=True)
        cache_path = os.path.join(img_dir, "risposte.json")
        s = self.settings
        backend = f"claude_code:{s.claude_model}" if s.llm_mode == LLM_CLAUDE_CODE else f"{s.api_format}:{s.api_model}"
        try:
            cache = json.load(open(cache_path))
        except (OSError, ValueError):
            cache = {}
        w, h, _ = probe_video(self.video)
        done = [0]

        def one(ep):
            self._check()
            key = f"{backend}|{ep['t']:.2f}"
            if key in cache:
                res = cache[key]
            else:
                img = os.path.join(img_dir, f"cand_{ep['id']:03d}.jpg")
                if not os.path.exists(img):
                    self._candidate_image(ep, w, h, img)
                res = llm.validate(self.settings, img, candidate_hint(ep))
                with self._lock:
                    cache[key] = res
                    json.dump(cache, open(cache_path, "w"), ensure_ascii=False, indent=1)
            with self._lock:
                done[0] += 1
                mark = "✔" if res["valido"] else "✘"
                self.log(f"  [{done[0]}/{len(candidates)}] #{ep['id']} {fmt_t(ep['t'])} {mark} "
                         f"voto {res['voto']} – {res['descrizione']}: {res['motivo']}")
                self._progress(3, len(STEPS), f"{STEPS[3]} – {done[0]}/{len(candidates)}")
            return res

        errors = []
        kept = []
        with ThreadPoolExecutor(LLM_WORKERS) as pool:
            futures = [(ep, pool.submit(one, ep)) for ep in candidates]
            for ep, fut in futures:
                try:
                    res = fut.result()
                except Cancelled:
                    raise
                except llm.LLMError as e:
                    errors.append(str(e))
                    self.log(f"  #{ep['id']}: errore LLM – {e}")
                    continue
                if res["valido"]:
                    kept.append(dict(ep, voto=res["voto"], descrizione=res["descrizione"], motivo=res["motivo"]))
        self._check()
        if errors and len(errors) == len(candidates):
            raise JobError(f"l'LLM non ha risposto a nessun candidato: {errors[0]}")
        self.log(f"Confermati {len(kept)} su {len(candidates)}" + (f" ({len(errors)} errori)" if errors else ""))
        return kept

    def _candidate_image(self, ep, w, h, out):
        """Griglia 2x2: t-2,4 / t-1,2 / t-0,4 / t, con il veicolo riquadrato in giallo nell'ultimo."""
        t = ep["t"]
        times = [max(0.0, t - d) for d in (2.4, 1.2, 0.4, 0.0)]
        cmd = ["ffmpeg", "-y", "-loglevel", "error"]
        for x in times:
            cmd += ["-ss", f"{x:.3f}", "-i", self.video]
        boxes = [v["box_near"] for v in ep.get("vehicles", []) if v.get("box_near") and abs(v["t_near"] - t) < 0.3]
        thick = max(4, w // 240)
        last = ",".join(f"drawbox=x={int(b[0])}:y={int(b[1])}:w={int(b[2] - b[0])}:h={int(b[3] - b[1])}:"
                        f"color=yellow:t={thick}" for b in boxes)
        chains = []
        for i in range(4):
            pre = (last + ",") if (i == 3 and last) else ""
            chains.append(f"[{i}:v]{pre}scale=800:-2,setsar=1[v{i}]")
        chains.append("[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[out]")
        cmd += ["-filter_complex", ";".join(chains), "-map", "[out]", "-frames:v", "1", "-q:v", "3", out]
        self.run_cmd(cmd, quiet=True)

    def _geolocate(self, kept):
        sys.path.insert(0, SKILL_SCRIPTS)
        import geolocate
        results, notes = geolocate.locate(self.video, [ep["t"] for ep in kept])
        for n in notes:
            self.log("· " + n)
        for ep, r in zip(kept, results):
            ep.update({k: r[k] for k in ("lat", "lon", "indirizzo", "via", "civico", "citta", "maps", "fonte") if k in r})
            if r.get("error"):
                ep["errore_indirizzo"] = r["error"]
            self.log(f"  {fmt_t(ep['t'])}  {ep.get('indirizzo') or r.get('error') or 'posizione sconosciuta'}")

    def _select(self, kept):
        """Al massimo 2 clip per via, poi le migliori per voto; apre la più forte, poi ordine cronologico."""
        ranked = sorted(kept, key=lambda e: (-e["voto"], -e.get("score", 0)))
        per_street, chosen = {}, []
        for ep in ranked:
            street = (ep.get("via") or "").lower()
            if street and per_street.get(street, 0) >= MAX_PER_STREET:
                continue
            per_street[street] = per_street.get(street, 0) + 1
            chosen.append(ep)
            if len(chosen) >= max(1, self.settings.max_clips):
                break
        first, rest = chosen[0], sorted(chosen[1:], key=lambda e: e["t"])
        return [first] + rest

    def _censor(self, selected, fps, clips_dir):
        sys.path.insert(0, SKILL_SCRIPTS)
        threads = max(1, min(4, (os.cpu_count() or 4) // CENSOR_JOBS))
        done = [0]

        def one(i_ep):
            i, ep = i_ep
            start = max(0.0, ep["t"] - CLIP_LEAD)
            frames = max(1, round((ep["t"] + CLIP_TAIL - start) * fps))
            ep["raw"] = os.path.join(clips_dir, f"raw_{i:02d}.mp4")
            ep["sorgente_inizio"] = round(start, 3)
            ep["durata"] = frames / fps
            _, out = self.run_cmd([self.py, os.path.join(HERE, "censor_clip.py"), self.video, "--start", f"{start:.3f}",
                                   "--frames", str(frames), "--out", ep["raw"], "--scripts", SKILL_SCRIPTS,
                                   "--threads", str(threads)], quiet=True, capture=True)
            info = json.loads(out.strip().splitlines()[-1])
            ep["targhe"] = info["tracks"]
            ep["durata"] = info["frames"] / fps
            with self._lock:
                done[0] += 1
                self.log(f"  clip {i + 1}: {info['tracks']} targhe censurate")
                self._progress(5, len(STEPS), f"{STEPS[5]} – {done[0]}/{len(selected)}")
            return info["tracks"]

        with ThreadPoolExecutor(CENSOR_JOBS) as pool:
            return sum(pool.map(one, enumerate(selected)))

    def _compose(self, ep, w, h, font, out, last=False):
        # scala: la sorgente riempie 1080 px in altezza (in larghezza se è verticale)
        s = max(VIDEO_H / h, OUT_W / w)
        sw, sh = even(w * s), even(h * s)
        cx = ep.get("cx") or w / 2
        x = int(min(max(cx * s - OUT_W / 2, 0), sw - OUT_W))
        y = (sh - VIDEO_H) // 2
        vf = [f"scale={sw}:{sh}", f"crop={OUT_W}:{VIDEO_H}:{x}:{y}",
              f"pad={OUT_W}:{OUT_H}:0:{VIDEO_Y}:black", "setsar=1", f"fps={FPS}"]
        lines = caption_lines(ep.get("indirizzo") or address_fallback(ep))
        if lines:
            size = 46 if all(len(l) <= 30 for l in lines) else 40
            lh = int(size * 1.3)
            band_top = VIDEO_Y + VIDEO_H
            y0 = band_top + (OUT_H - band_top - lh * len(lines)) // 2
            for i, line in enumerate(lines):
                tf = f"{out}.line{i}.txt"
                with open(tf, "w") as f:
                    f.write(line)
                vf.append(f"drawtext=fontfile={fesc(font)}:textfile={fesc(tf)}:fontsize={size}:fontcolor=white:"
                          f"borderw=3:bordercolor=black:x=(w-text_w)/2:y={y0 + i * lh}")
        if last:  # chiusura in dissolvenza al nero
            vf.append(f"fade=t=out:st={max(0.0, ep['durata'] - 0.5):.3f}:d=0.5")
        vf.append("format=yuv420p")
        self.run_cmd(["ffmpeg", "-y", "-loglevel", "error", "-i", ep["raw"], "-an", "-vf", ",".join(vf),
                      "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high",
                      "-g", str(FPS), "-r", str(FPS), out], quiet=True)

    def _export(self, parts, music, duration, out_path):
        lst = os.path.join(self.work, "clips", "concat.txt")
        with open(lst, "w") as f:
            for p in parts:
                f.write("file '" + p.replace("'", "'\\''") + "'\n")
        video = os.path.join(self.work, "clips", "video.mp4")
        self.run_cmd(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                      "-c", "copy", video], quiet=True)
        fade = min(1.5, duration / 3)
        af = (f"atrim=0:{duration:.3f},afade=t=in:d=0.2,afade=t=out:st={duration - fade:.3f}:d={fade:.3f},"
              "loudnorm=I=-14:TP=-1:LRA=11,aresample=48000")
        self.run_cmd(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-stream_loop", "-1", "-i", music,
                      "-filter_complex", f"[1:a]{af}[a]", "-map", "0:v", "-map", "[a]", "-c:v", "copy",
                      "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-t", f"{duration:.3f}",
                      "-movflags", "+faststart", out_path], quiet=True)
        self.log(f"Esportato: {out_path} ({duration:.1f} s)")

    def _verify(self, out_path):
        vdir = os.path.join(self.work, "verifica")
        code, _ = self.run_cmd([self.py, os.path.join(SKILL_SCRIPTS, "verify_censor.py"), out_path, "--out", vdir],
                               capture=True, ok_codes=(0, 1))
        if code == 0:
            self.log("Nessuna targa leggibile trovata nel video finale.")
            return 0
        try:
            n = len(json.load(open(os.path.join(vdir, "residui.json"))))
        except (OSError, ValueError, TypeError):
            n = -1
        self.log(f"ATTENZIONE: possibili targhe ancora leggibili ({n} eventi). Controlla le immagini in {vdir}")
        return n


# ---------------------------------------------------------------- funzioni di servizio

def probe_video(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den or 1)


def candidate_hint(ep):
    side = {1: "a destra", -1: "a sinistra", 0: "davanti"}
    parts = []
    for v in ep.get("vehicles", []):
        parts.append(f"{v.get('label', 'veicolo')} {side.get(v.get('side'), '')} della bici, "
                     f"a {v.get('gap', 0):.1f} m dalla traiettoria")
    return "; ".join(parts) or "nessun dettaglio"


def caption_lines(text):
    """Una riga, o due (via / città) se supera 30 caratteri."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= 30 or ", " not in text:
        return [text]
    street, city = text.rsplit(", ", 1)
    return [street, city]


def address_fallback(ep):
    return ", ".join(x for x in (ep.get("via"), ep.get("citta")) if x)


def find_font():
    for pattern in ("DejaVu Sans:bold", "sans-serif:semibold", "sans-serif:bold"):
        try:
            p = subprocess.run(["fc-match", "-f", "%{file}", pattern], capture_output=True, text=True).stdout.strip()
        except OSError:
            break
        if p and os.path.exists(p):
            return p
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
              "C:/Windows/Fonts/arialbd.ttf"):
        if os.path.exists(p):
            return p
    raise JobError("nessun font trovato per i sottotitoli")


def fesc(path):
    """Escape di un percorso dentro un'opzione di filtro ffmpeg."""
    return path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'").replace(",", "\\,")


def even(x):
    return int(round(x / 2)) * 2


def fmt_t(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def unique_path(path):
    base, ext = os.path.splitext(path)
    n = 2
    while os.path.exists(path):
        path = f"{base}_{n}{ext}"
        n += 1
    return path


def write_csv(selected, video, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["n", "inizio_reel", "descrizione", "voto", "video", "t_sorgente", "indirizzo", "lat", "lon", "maps"])
        for ep in selected:
            wr.writerow([ep["ordine"], fmt_t(ep["inizio_reel"]), ep["descrizione"], ep["voto"],
                         os.path.basename(video), f"{ep['t']:.1f}", ep.get("indirizzo", ""), ep.get("lat", ""),
                         ep.get("lon", ""), ep.get("maps", "")])
