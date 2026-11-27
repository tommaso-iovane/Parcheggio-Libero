"""Rilevamento automatico dei veicoli parcheggiati sulla ciclabile / sul marciapiede.

    find_parking.py detect VIDEO --work DIR [--fps 4] [--jobs 3] [--min-speed 1.5]
        Un solo passaggio sul video: veicoli (RF-DETR COCO: auto, furgoni, camion, moto, autobus)
        e targhe (YOLOv9) su --fps fotogrammi al secondo, saltando i tratti in cui la bici è ferma
        (velocità dal GPS della GoPro). Lavora in --jobs processi paralleli su tratti diversi del
        video; riprende da dove si era fermato. Scrive DIR/<nome>.det.json.
        Tempo indicativo (Core Ultra 7 165U): ~0,8 s per secondo di video in movimento con i veicoli sulla GPU,
        ~1 s tutto su OpenVINO CPU, ~1,7 s col runtime standard (vedi ort_runtime.py).

    find_parking.py analyze VIDEO --work DIR [opzioni]
        Traccia i veicoli e, per ciascuno, stima distanza e posizione laterale rispetto alla bici:
          - distanza dalla targa (larga 52 cm) quando è visibile, altrimenti dal punto in cui le
            ruote toccano terra (piano stradale tarato automaticamente sulle targhe del video);
          - focale della camera tarata automaticamente: per i veicoli fermi la velocità di
            avvicinamento è uguale alla velocità GPS della bici.
        Un veicolo è "parcheggiato sulla traiettoria" se la bici gli si avvicina alla propria
        velocità (è fermo), passa a meno di --max-gap metri dal suo fianco e non è un autobus.
        Scrive DIR/<nome>.parking.json (episodi con inizio/fine in secondi sorgente, punteggio,
        tipo di veicolo, lato, distanza laterale) e DIR/<nome>_parking_NN.jpg (provini: per ogni
        episodio tre fotogrammi in avvicinamento, i veicoli riquadrati; 6 episodi per immagine).
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections import namedtuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PLATE_WIDTH_M = 0.52  # larghezza di una targa europea, in metri
VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "train"}  # classi COCO che ci interessano
PUBLIC_TRANSPORT_LABELS = {"bus", "train"}  # autobus e tram (COCO "train"): esclusi

# Formato di una rilevazione di veicolo nel .det.json (lista, per compattezza del file):
#   [x1, y1, x2, y2, confidenza, etichetta]  (+ larghezza della targa, aggiunta in fase di analisi)
BOX_X1, BOX_Y1, BOX_X2, BOX_Y2, BOX_CONF, BOX_LABEL, BOX_PLATE_W = range(7)
# Una targa rilevata ha lo stesso formato senza etichetta: [x1, y1, x2, y2, confidenza]

MIN_PLATE_PX_CALIBRATION = 14  # targhe più strette (px) sono troppo imprecise per tarare
MIN_PLATE_PX_DISTANCE = 12  # targhe più strette (px) non si usano per stimare la distanza


def probe_video(path):
    """Larghezza, altezza e durata (s) del video, lette con ffprobe."""
    output = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                            capture_output=True, text=True, check=True).stdout
    info = json.loads(output)
    video_stream = next(s for s in info["streams"] if s.get("codec_type") == "video")
    return int(video_stream["width"]), int(video_stream["height"]), float(info["format"]["duration"])


def file_stem(path):
    """Nome del file senza cartella né estensione (es. GH010131)."""
    return os.path.splitext(os.path.basename(path))[0]


def load_bike_speed(video):
    """Velocità della bici [(secondo, m/s), ...] dal GPS della GoPro; lista vuota se non c'è."""
    sys.path.insert(0, SCRIPT_DIR)
    import geolocate
    try:
        return geolocate.speed_profile(video)
    except Exception as e:  # video senza GPS o non GoPro
        print(f"velocità GPS non disponibile: {e}", file=sys.stderr)
        return []


# ---------------------------------------------------------------- detect

def moving_spans(duration, bike_speed, min_speed, padding=3.0):
    """Tratti [inizio, fine) in cui la bici si muove (tutto il video se manca il GPS).

    Ogni campione GPS sopra min_speed apre una finestra di ±padding secondi; le finestre che si
    sovrappongono vengono fuse in un unico tratto."""
    if not bike_speed:
        return [(0.0, duration)]
    spans, current = [], None
    for t, speed in bike_speed:
        if speed >= min_speed:
            start, end = max(0.0, t - padding), min(duration, t + padding)
            if current and start <= current[1]:
                current[1] = max(current[1], end)  # si sovrappone: allunga il tratto corrente
            else:
                if current:
                    spans.append(tuple(current))
                current = [start, end]
    if current:
        spans.append(tuple(current))
    return spans


def split_into_chunks(spans, max_chunk_len=120.0):
    """Divide i tratti in pezzi di al massimo max_chunk_len secondi, uno per ogni lavoro parallelo."""
    chunks = []
    for start, end in spans:
        n_chunks = max(1, math.ceil((end - start) / max_chunk_len))
        chunk_len = (end - start) / n_chunks
        chunks += [(round(start + i * chunk_len, 3), round(start + (i + 1) * chunk_len, 3)) for i in range(n_chunks)]
    return chunks


def chunk_path(parts_dir, start, end, fps):
    """File in cui un pezzo salva le sue rilevazioni (serve anche per riprendere un lavoro interrotto)."""
    return os.path.join(parts_dir, f"{start:09.3f}-{end:09.3f}_{fps:g}.json")


def detect_chunk(job):
    """Processo parallelo: decodifica un pezzo di video con ffmpeg e su ogni fotogramma rileva
    veicoli e targhe. Salva le rilevazioni in out_path e restituisce (out_path, n. fotogrammi)."""
    video, width, height, fps, start, end, threads, out_path = job
    # import qui: ogni processo "spawn" carica da sé i modelli, e il processo principale non ne ha bisogno
    import warnings
    warnings.filterwarnings("ignore")
    import logging
    logging.disable(logging.INFO)
    import numpy as np
    sys.path.insert(0, SCRIPT_DIR)
    import ort_runtime

    # veicoli sulla GPU Intel se c'è, targhe sempre su CPU (vedi ort_runtime)
    vehicle_detector = ort_runtime.create("rf-detr-nano-384-coco", 0.35, threads, gpu=True)
    plate_detector = ort_runtime.create("yolo-v9-s-608-license-plate-end2end", 0.3, threads)

    # ffmpeg scrive su stdout i fotogrammi grezzi (BGR, 3 byte per pixel) già campionati a `fps`
    ffmpeg = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-skip_loop_filter", "all",
                               "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
                               "-i", video, "-an", "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                              stdout=subprocess.PIPE)
    frame_bytes = width * height * 3
    frames, frame_index = [], 0
    while True:
        buffer = ffmpeg.stdout.read(frame_bytes)
        if len(buffer) < frame_bytes:
            break  # fine del pezzo
        image = np.frombuffer(buffer, np.uint8).reshape(height, width, 3)
        vehicles = [[d.bounding_box.x1, d.bounding_box.y1, d.bounding_box.x2, d.bounding_box.y2,
                     round(float(d.confidence), 3), d.label]
                    for d in vehicle_detector.predict(image) if d.label in VEHICLE_LABELS]
        plates = [[d.bounding_box.x1, d.bounding_box.y1, d.bounding_box.x2, d.bounding_box.y2,
                   round(float(d.confidence), 3)]
                  for d in plate_detector.predict(image)]
        # chiavi brevi ("t", "v", "p") per tenere piccolo il file: istante, veicoli, targhe
        frames.append({"t": round(start + frame_index / fps, 3), "v": vehicles, "p": plates})
        frame_index += 1
    ffmpeg.wait()
    with open(out_path, "w") as f:
        json.dump(frames, f)
    return out_path, len(frames)


def cmd_detect(args):
    """Sottocomando `detect`: rilevazioni su tutto il video in movimento -> <nome>.det.json."""
    width, height, duration = probe_video(args.video)
    os.makedirs(args.work, exist_ok=True)
    parts_dir = os.path.join(args.work, file_stem(args.video) + ".det.parts")
    os.makedirs(parts_dir, exist_ok=True)

    # 1. Solo i tratti in cui la bici si muove, divisi in pezzi da elaborare in parallelo
    bike_speed = load_bike_speed(args.video)
    spans = moving_spans(duration, bike_speed, args.min_speed)
    moving_seconds = sum(end - start for start, end in spans)
    chunks = split_into_chunks(spans)
    sys.path.insert(0, SCRIPT_DIR)
    import ort_runtime
    threads_per_job = ort_runtime.threads_per_job(args.jobs)

    # 2. Salta i pezzi già fatti in un'esecuzione precedente
    pending_jobs = []
    for start, end in chunks:
        out_path = chunk_path(parts_dir, start, end, args.fps)
        if not os.path.exists(out_path):
            pending_jobs.append((args.video, width, height, args.fps, start, end, threads_per_job, out_path))
    gps_note = "GPS" if bike_speed else "niente GPS: tutto il video"
    print(f"{file_stem(args.video)}: {duration:.0f} s, in movimento {moving_seconds:.0f} s ({gps_note}); "
          f"{len(chunks)} tratti, da fare {len(pending_jobs)}, {args.jobs} processi x {threads_per_job} thread "
          f"({ort_runtime.describe(gpu=True)})",
          flush=True)

    # 3. Elabora i pezzi mancanti in parallelo, mostrando l'avanzamento
    started_at = time.time()
    video_seconds_done = 0.0
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for out_path, n_frames in pool.imap_unordered(detect_chunk, pending_jobs):
            video_seconds_done += n_frames / args.fps
            elapsed = time.time() - started_at
            print(f"  {os.path.basename(out_path)}: {n_frames} fotogrammi; {video_seconds_done:.0f} s di video "
                  f"in {elapsed:.0f} s ({video_seconds_done / max(elapsed, 1e-6):.2f}x tempo reale)", flush=True)

    # 4. Unisce i pezzi in un unico file, in ordine di tempo
    frames = []
    for start, end in chunks:
        with open(chunk_path(parts_dir, start, end, args.fps)) as f:
            frames += json.load(f)
    frames.sort(key=lambda frame: frame["t"])
    detections = {"video": os.path.abspath(args.video), "w": width, "h": height, "fps": args.fps,
                  "duration": duration, "spans": spans, "speed": bike_speed, "frames": frames}
    out_path = os.path.join(args.work, file_stem(args.video) + ".det.json")
    with open(out_path, "w") as f:
        json.dump(detections, f)
    print(f"fatto: {len(frames)} fotogrammi -> {out_path} ({time.time() - started_at:.0f} s)")


# ---------------------------------------------------------------- analyze: utilità

def box_iou(box_a, box_b):
    """Intersezione / unione di due riquadri [x1, y1, x2, y2]: 1 = coincidono, 0 = disgiunti."""
    overlap_w = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    overlap_h = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    intersection = overlap_w * overlap_h
    union = ((box_a[2] - box_a[0]) * (box_a[3] - box_a[1]) + (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
             - intersection)
    return intersection / union if union > 0 else 0


def fit_line(xs, ys):
    """Retta ai minimi quadrati y = slope * x + intercept; restituisce (slope, intercept)."""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    if var_x == 0:
        return 0.0, mean_y
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / var_x
    return slope, mean_y - slope * mean_x


def robust_fit_line(xs, ys, iterations=3, keep_fraction=0.8):
    """Come fit_line, ma a ogni giro scarta i punti più lontani dalla retta (resistente agli errori)."""
    kept = list(range(len(xs)))
    slope, intercept = fit_line(xs, ys)
    for _ in range(iterations):
        by_residual = sorted(kept, key=lambda i: abs(ys[i] - (slope * xs[i] + intercept)))
        kept = by_residual[:max(3, int(len(by_residual) * keep_fraction))]
        slope, intercept = fit_line([xs[i] for i in kept], [ys[i] for i in kept])
    return slope, intercept


def median(values):
    """Mediana; None se la lista è vuota."""
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return None
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2


def mean_bike_speed(bike_speed, t_start, t_end):
    """Velocità media della bici (m/s) tra t_start e t_end (±0,25 s); None se non ci sono campioni."""
    samples = [speed for t, speed in bike_speed if t_start - 0.25 <= t <= t_end + 0.25]
    return sum(samples) / len(samples) if samples else None


def lateral_gap(left_x, right_x):
    """Distanza laterale (m) tra la traiettoria della bici (x = 0) e il fianco più vicino del veicolo,
    e lato: 1 = veicolo tutto a destra, -1 = tutto a sinistra, 0 = davanti (la traiettoria lo attraversa)."""
    if left_x > 0:
        return left_x, 1
    if right_x < 0:
        return -right_x, -1
    return 0.0, 0


# ---------------------------------------------------------------- analyze: tracce

def attach_plates(frames):
    """Associa a ogni veicolo la larghezza (px) della targa più grande nella metà bassa del suo riquadro.

    La aggiunge in coda alla rilevazione (indice BOX_PLATE_W), None se non ce n'è una affidabile."""
    for frame in frames:
        for vehicle in frame["v"]:
            vehicle.append(None)
            widest = None
            vehicle_height = vehicle[BOX_Y2] - vehicle[BOX_Y1]
            for plate in frame["p"]:
                center_x, center_y = (plate[0] + plate[2]) / 2, (plate[1] + plate[3]) / 2
                inside_lower_part = (vehicle[BOX_X1] <= center_x <= vehicle[BOX_X2]
                                     and vehicle[BOX_Y1] + 0.3 * vehicle_height <= center_y <= vehicle[BOX_Y2])
                if inside_lower_part and plate[4] >= 0.4:
                    plate_width = plate[2] - plate[0]
                    # una "targa" larga quasi quanto il veicolo è un falso positivo
                    if plate_width < 0.9 * (vehicle[BOX_X2] - vehicle[BOX_X1]) and (widest is None or plate_width > widest):
                        widest = plate_width
            vehicle[BOX_PLATE_W] = widest


def track_vehicles(frames):
    """Collega le rilevazioni dei fotogrammi successivi in tracce, una per veicolo.

    Una traccia è {"obs": [(t, rilevazione), ...]}. Per ogni traccia attiva si prevede dove sarà il
    riquadro (proseguendo il moto degli ultimi due fotogrammi) e lo si abbina alla rilevazione più
    sovrapposta o più vicina; le rilevazioni non abbinate aprono nuove tracce. Una traccia che non
    viene vista per più di max_missing_s secondi è chiusa."""
    max_missing_s = 1.2
    active_tracks, closed_tracks = [], []
    for frame in frames:
        t = frame["t"]

        # chiude le tracce non più viste da troppo tempo
        for track in list(active_tracks):
            if t - track["obs"][-1][0] > max_missing_s:
                active_tracks.remove(track)
                closed_tracks.append(track)

        # coppie candidate (traccia, rilevazione), ordinate per sovrapposizione decrescente
        candidate_pairs = []
        for track_index, track in enumerate(active_tracks):
            last_t, predicted_box = track["obs"][-1][0], track["obs"][-1][1]
            if len(track["obs"]) > 1:
                # previsione lineare del riquadro a partire dagli ultimi due fotogrammi (al massimo 3 passi)
                prev_t, prev_box = track["obs"][-2][0], track["obs"][-2][1]
                steps_ahead = min((t - last_t) / max(1e-6, last_t - prev_t), 3)
                predicted_box = [predicted_box[i] + (predicted_box[i] - prev_box[i]) * steps_ahead for i in range(4)]
            predicted_width = max(1, predicted_box[2] - predicted_box[0])
            for detection_index, detection in enumerate(frame["v"]):
                overlap = box_iou(predicted_box, detection)
                center_distance = math.hypot((predicted_box[0] + predicted_box[2] - detection[0] - detection[2]) / 2,
                                             (predicted_box[1] + predicted_box[3] - detection[1] - detection[3]) / 2)
                if overlap > 0.15 or center_distance < 0.5 * predicted_width:
                    candidate_pairs.append((-overlap, center_distance / predicted_width, track_index, detection_index))
        candidate_pairs.sort()

        # abbinamento greedy: ogni traccia e ogni rilevazione al massimo una volta
        used_tracks, used_detections = set(), set()
        for _, _, track_index, detection_index in candidate_pairs:
            if track_index in used_tracks or detection_index in used_detections:
                continue
            used_tracks.add(track_index)
            used_detections.add(detection_index)
            active_tracks[track_index]["obs"].append((t, frame["v"][detection_index]))

        # le rilevazioni rimaste libere sono veicoli nuovi
        for detection_index, detection in enumerate(frame["v"]):
            if detection_index not in used_detections:
                active_tracks.append({"obs": [(t, detection)]})
    return closed_tracks + active_tracks


def calibrate(tracks, bike_speed, width, height, hfov_deg):
    """Taratura della camera sul video stesso.

    Focale (px): per un veicolo fermo con targa, distanza = focale * 0,52 m / larghezza targa e la
    distanza cala alla velocità della bici; quindi focale = velocità GPS / pendenza di (0,52 / larghezza
    targa) nel tempo. Si prende il valore più frequente tra i veicoli (quelli fermi sono la maggioranza).

    Piano stradale: il bordo basso del riquadro (ruote a terra) segue y = horizon_y + ground_scale / distanza.

    Restituisce (focale, come è stata ottenuta, (ground_scale, horizon_y) o None, n. stime di focale)."""
    default_focal_px = (width / 2) / math.tan(math.radians(hfov_deg / 2))

    # una stima di focale per ogni veicolo con targa visibile abbastanza a lungo
    focal_estimates = []
    for track in tracks:
        # (tempo, distanza divisa per la focale) da ogni targa abbastanza larga
        inverse_plate = [(t, PLATE_WIDTH_M / vehicle[BOX_PLATE_W]) for t, vehicle in track["obs"]
                         if vehicle[BOX_PLATE_W] and vehicle[BOX_PLATE_W] >= MIN_PLATE_PX_CALIBRATION]
        if len(inverse_plate) < 4 or inverse_plate[-1][0] - inverse_plate[0][0] < 0.7:
            continue
        slope, _ = robust_fit_line([p[0] for p in inverse_plate], [p[1] for p in inverse_plate])
        speed = mean_bike_speed(bike_speed, inverse_plate[0][0], inverse_plate[-1][0]) if bike_speed else None
        if slope < 0 and speed and speed > 2:
            focal_estimates.append(speed / -slope)

    focal_px = default_focal_px
    focal_source = f"predefinita da campo visivo {hfov_deg}°"
    plausible = [e for e in focal_estimates if 0.3 * default_focal_px < e < 3 * default_focal_px]
    if len(plausible) >= 5:
        # i veicoli fermi sono la moda: si cerca la finestra (in scala logaritmica) con più stime
        log_estimates = sorted(math.log(e) for e in plausible)
        best_window, half_width = None, 0.12  # best_window = (n. stime, centro)
        for center in log_estimates:
            count = sum(1 for x in log_estimates if abs(x - center) <= half_width)
            if best_window is None or count > best_window[0]:
                best_window = (count, center)
        in_window = [x for x in log_estimates if abs(x - best_window[1]) <= half_width]
        focal_px = math.exp(sum(in_window) / len(in_window))
        focal_source = f"tarata su {len(in_window)}/{len(plausible)} veicoli con targa"

    # piano stradale: retta tra 1/distanza (dalla targa) e y del bordo basso del riquadro
    inverse_distances, bottom_ys = [], []
    for track in tracks:
        for t, vehicle in track["obs"]:
            plate_width = vehicle[BOX_PLATE_W]
            # escluse le ruote tagliate dal bordo inferiore dell'immagine
            if plate_width and plate_width >= MIN_PLATE_PX_CALIBRATION and vehicle[BOX_Y2] < 0.97 * height:
                distance = focal_px * PLATE_WIDTH_M / plate_width
                if 2 < distance < 30:
                    inverse_distances.append(1 / distance)
                    bottom_ys.append(vehicle[BOX_Y2])
    ground = None
    if len(inverse_distances) >= 20:
        ground_scale, horizon_y = robust_fit_line(inverse_distances, bottom_ys)
        if ground_scale > 0:
            ground = (ground_scale, horizon_y)
    return focal_px, focal_source, ground, len(focal_estimates)


# Un'osservazione di un veicolo in un fotogramma, con la posizione stimata rispetto alla bici:
#   distance = distanza in avanti (m); left_x / right_x = fianchi sinistro e destro del veicolo
#   rispetto alla traiettoria della bici (m, positivo = a destra). None se la distanza non è stimabile.
Observation = namedtuple("Observation", "t box distance left_x right_x")


def track_features(track, focal_px, ground, width, height, bike_speed):
    """Misure di una traccia che servono a decidere se è un veicolo fermo sulla traiettoria.

    Le chiavi del dizionario restituito finiscono nel .parking.json:
      t0, t1       primo e ultimo istante in cui il veicolo è visto
      n            numero di rilevazioni;  label: classe più probabile;  conf: confidenza massima
      plates       rilevazioni con targa
      closing      velocità di avvicinamento (m/s);  bike_speed: velocità GPS della bici
      ratio        closing / bike_speed (≈ 1 per un veicolo fermo)
      zmin         distanza minima raggiunta (m)
      gap, side    distanza laterale mediana (m) tra traiettoria e fianco, e lato (1 dx, -1 sx, 0 davanti)
      gap_far/near distanza laterale vista da lontano (5–15 m) e da vicino (1–5 m)
      t_near, box_near  istante e riquadro del punto di massimo avvicinamento
      box_t        riquadro a ogni istante;  exit: da dove esce dall'inquadratura;  grow: crescita dell'area"""
    image_center_x = width / 2

    # 1. distanza e posizione laterale a ogni osservazione
    observations = []
    for t, box in track["obs"]:
        distance = None
        plate_width = box[BOX_PLATE_W]
        if plate_width and plate_width >= MIN_PLATE_PX_DISTANCE:
            distance = focal_px * PLATE_WIDTH_M / plate_width  # dalla targa
        elif ground and box[BOX_Y2] < 0.97 * height and box[BOX_Y2] - ground[1] > 8:
            distance = ground[0] / (box[BOX_Y2] - ground[1])  # dalle ruote sul piano stradale
        if distance is not None and not (0.8 < distance < 40):
            distance = None  # fuori dall'intervallo credibile
        left_x = (box[BOX_X1] - image_center_x) * distance / focal_px if distance else None
        right_x = (box[BOX_X2] - image_center_x) * distance / focal_px if distance else None
        observations.append(Observation(t, box, distance, left_x, right_x))

    # 2. tipo di veicolo: l'etichetta con la confidenza totale più alta
    confidence_by_label = {}
    for obs in observations:
        confidence_by_label[obs.box[BOX_LABEL]] = confidence_by_label.get(obs.box[BOX_LABEL], 0) + obs.box[BOX_CONF]
    label = max(confidence_by_label, key=confidence_by_label.get)

    features = {"t0": track["obs"][0][0], "t1": track["obs"][-1][0], "n": len(observations), "label": label,
                "conf": max(obs.box[BOX_CONF] for obs in observations),
                "plates": sum(1 for obs in observations if obs.box[BOX_PLATE_W])}

    # 3. velocità di avvicinamento: pendenza della distanza nel tempo (solo entro 25 m, più precise)
    distances = [(obs.t, obs.distance) for obs in observations if obs.distance and obs.distance < 25]
    if len(distances) >= 3 and distances[-1][0] - distances[0][0] >= 0.5:
        slope, _ = robust_fit_line([t for t, _ in distances], [d for _, d in distances])
        features["closing"] = -slope
        features["zmin"] = min(d for _, d in distances)
    else:
        features["closing"] = None
        features["zmin"] = min((d for _, d in distances), default=None)
    speed = mean_bike_speed(bike_speed, features["t0"], features["t1"]) if bike_speed else None
    features["bike_speed"] = speed
    features["ratio"] = features["closing"] / speed if features["closing"] is not None and speed and speed > 0.5 else None

    # 4. distanza laterale tra la traiettoria della bici e il fianco del veicolo, misurata a 2,5–14 m
    gaps, sides = [], []
    for obs in observations:
        if obs.distance is None or not (2.5 <= obs.distance <= 14):
            continue
        gap, side = lateral_gap(obs.left_x, obs.right_x)
        gaps.append(gap)
        sides.append(side)
    features["gap"] = median(gaps)

    # distanza laterale "da lontano" (5–15 m) e "da vicino" (< 5 m): chi ostruisce la ciclabile è sulla
    # linea di marcia quando è ancora lontano e viene scartato all'ultimo
    def median_gap_between(min_distance, max_distance):
        in_range = [lateral_gap(obs.left_x, obs.right_x)[0] for obs in observations
                    if obs.distance is not None and min_distance <= obs.distance <= max_distance]
        return median(in_range), len(in_range)

    features["gap_far"], features["n_far"] = median_gap_between(5, 15)
    features["gap_near"], features["n_near"] = median_gap_between(1, 5)
    side_sum = sum(sides)
    features["side"] = (1 if side_sum > 0 else -1 if side_sum < 0 else 0) if sides else None
    features["n_gap"] = len(gaps)

    # 5. momento di massimo avvicinamento (o l'ultima osservazione, se nessuna distanza è nota)
    nearest = min(observations, key=lambda obs: obs.distance or 1e9)
    last = observations[-1]
    features["t_near"] = nearest.t if nearest.distance else last.t
    features["box_near"] = [round(x) for x in (nearest.box if nearest.distance else last.box)[:4]]
    features["box_t"] = [(round(obs.t, 2), [round(x) for x in obs.box[:4]]) for obs in observations]

    # 6. come esce dall'inquadratura: i veicoli che la bici supera escono di lato o dal basso
    last_box = last.box
    if last_box[BOX_X2] > 0.97 * width:
        features["exit"] = "destra"
    elif last_box[BOX_X1] < 0.03 * width:
        features["exit"] = "sinistra"
    elif last_box[BOX_Y2] > 0.97 * height:
        features["exit"] = "basso"
    else:
        features["exit"] = "dentro"
    first_box = track["obs"][0][1]
    last_area = (last_box[BOX_X2] - last_box[BOX_X1]) * (last_box[BOX_Y2] - last_box[BOX_Y1])
    first_area = (first_box[BOX_X2] - first_box[BOX_X1]) * (first_box[BOX_Y2] - first_box[BOX_Y1])
    features["grow"] = last_area / max(1, first_area)
    return features


def score_track(features, args, has_gps_speed):
    """Punteggio 0..1 'veicolo fermo sulla traiettoria della bici' (0 = scartato, con il motivo)."""
    # filtri: ogni condizione non soddisfatta scarta il veicolo
    if features["label"] in PUBLIC_TRANSPORT_LABELS:
        return 0.0, "mezzo pubblico"
    if features["label"] == "motorcycle" and not args.motorcycles:
        return 0.0, "moto/scooter (escluse: --motorcycles per includerle)"
    if features["n"] < args.min_hits:
        return 0.0, "poche rilevazioni"
    if args.side == "right" and features["side"] == -1:
        return 0.0, "a sinistra"
    if features["gap"] is None or features["n_gap"] < 2:
        return 0.0, "posizione non stimabile"
    if features["gap"] > args.max_gap:
        return 0.0, f"lontano dalla traiettoria ({features['gap']:.1f} m)"
    if features["zmin"] is None or features["zmin"] > args.max_zmin:
        return 0.0, "la bici non gli passa vicino"
    if features["closing"] is None or features["closing"] <= 0.5:
        return 0.0, "non si avvicina: si muove con la bici o si allontana"
    if has_gps_speed and features["bike_speed"] is not None and features["bike_speed"] < 1.5:
        return 0.0, "bici ferma"
    # rapporto avvicinamento / velocità GPS: rumoroso da vicino, usato solo per scartare i casi netti
    if (features["ratio"] is not None and features["plates"] >= 3
            and not (args.ratio_min <= features["ratio"] <= args.ratio_max)):
        return 0.0, f"in movimento (avvicinamento {features['ratio']:.2f} x velocità bici)"

    # punteggio: base 0,4 + bonus per vicinanza alla traiettoria, avvicinamento, velocità coerente, ecc.
    score = 0.4
    score += 0.25 * (1 - min(1, features["gap"] / args.max_gap))  # più è vicino alla traiettoria, meglio è
    score += 0.15 * (1 - min(1, features["zmin"] / args.max_zmin))  # più la bici gli passa vicino, meglio è
    if features["ratio"] is not None:
        score += 0.1 * (1 - min(1, abs(features["ratio"] - 1)))  # si avvicina proprio alla velocità della bici
    score += 0.05 * min(1, features["n"] / 12)  # visto in molti fotogrammi
    score += 0.05 * (features["exit"] in ("destra", "basso", "sinistra"))  # la bici lo ha superato
    return round(min(1.0, score), 3), "ok"


def cmd_analyze(args):
    """Sottocomando `analyze`: dalle rilevazioni agli episodi di parcheggio -> <nome>.parking.json."""
    with open(os.path.join(args.work, file_stem(args.video) + ".det.json")) as fh:
        detections = json.load(fh)
    width, height = detections["w"], detections["h"]
    bike_speed = detections.get("speed") or []
    frames = detections["frames"]

    # 1. tracce dei veicoli e taratura della camera
    attach_plates(frames)
    tracks = [track for track in track_vehicles(frames) if len(track["obs"]) >= 2]
    focal_px, focal_source, ground, _ = calibrate(tracks, bike_speed, width, height, args.hfov)
    print(f"focale {focal_px:.0f} px ({focal_source}); "
          f"piano stradale: {'tarato' if ground else 'non tarato (solo targhe)'}")

    # 2. misure e punteggio di ogni traccia
    all_features = []
    for track in tracks:
        features = track_features(track, focal_px, ground, width, height, bike_speed)
        features["score"], features["why"] = score_track(features, args, bool(bike_speed))
        all_features.append(features)
    candidates = sorted([f for f in all_features if f["score"] > 0], key=lambda f: f["t_near"])

    # 3. un episodio = i veicoli superati entro args.group secondi dal primo (mai catene lunghe)
    episodes = []
    for vehicle in candidates:
        if episodes and vehicle["t_near"] - episodes[-1]["vehicles"][0]["t_near"] <= args.group:
            episodes[-1]["vehicles"].append(vehicle)
        else:
            episodes.append({"vehicles": [vehicle]})
    for episode in episodes:
        vehicles = episode["vehicles"]
        episode["score"] = max(v["score"] for v in vehicles)
        # inizio: args.lead secondi prima del passaggio (ma non prima che il veicolo compaia - 0,5 s)
        episode["start"] = max(0.0, min(max(v["t0"] - 0.5, v["t_near"] - args.lead) for v in vehicles))
        # fine: args.tail secondi dopo l'ultimo passaggio
        episode["end"] = min(detections["duration"], max(v["t_near"] for v in vehicles) + args.tail)
        # istante di riferimento = primo passaggio dell'episodio (quello mostrato nei provini) e
        # inquadratura verticale: centro orizzontale (px sorgente) di quel veicolo ~1 s prima del passaggio
        first = min(vehicles, key=lambda v: v["t_near"])
        episode["t"] = first["t_near"]
        box_before = min(first["box_t"], key=lambda tb: abs(tb[0] - (first["t_near"] - 1.0)))[1]
        episode["cx"] = round((box_before[0] + box_before[2]) / 2)

    # 4. scrive il .parking.json (solo le misure utili per scegliere e montare gli episodi)
    vehicle_keys = ("t0", "t1", "n", "label", "plates", "closing", "bike_speed", "ratio", "gap", "side", "zmin",
                    "t_near", "box_near", "exit", "score")
    result = {"video": detections["video"], "focal_px": round(focal_px, 1), "focal_how": focal_source,
              "ground": ground, "episodes": []}
    for episode_id, episode in enumerate(episodes):
        result["episodes"].append({
            "id": episode_id, "start": round(episode["start"], 2), "end": round(episode["end"], 2),
            "t": round(episode["t"], 2), "score": episode["score"], "tipo": "parcheggio", "cx": episode["cx"],
            "vehicles": [{k: (round(v[k], 2) if isinstance(v[k], float) else v[k]) for k in vehicle_keys}
                         for v in episode["vehicles"]],
        })
    out_path = os.path.join(args.work, file_stem(args.video) + ".parking.json")
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=1)
    if args.debug:
        # tutte le tracce, anche quelle scartate, con il motivo ("why")
        with open(os.path.join(args.work, file_stem(args.video) + ".tracks_debug.json"), "w") as fh:
            json.dump([{k: v for k, v in f.items() if k != "box_t"} for f in all_features], fh)

    # 5. riepilogo a terminale e provini
    print(f"{len(tracks)} veicoli tracciati, {len(candidates)} parcheggiati sulla traiettoria, "
          f"{len(episodes)} episodi -> {out_path}")
    for episode in result["episodes"]:
        best = max(episode["vehicles"], key=lambda v: v["score"])
        side = {1: "destra", -1: "sinistra", 0: "davanti"}.get(best["side"], "?")
        ratio = best["ratio"] if best["ratio"] is not None else "?"
        print(f"  #{episode['id']:2d} {episode['start']:7.1f}-{episode['end']:7.1f} s  score {episode['score']:.2f}  "
              f"{best['label']:10s} {side:8s} a {best['gap']:.1f} m dalla traiettoria, avvicinamento {ratio} x bici")
    if not args.no_sheets:
        write_contact_sheets(result, detections, all_features, width, height, args.work)


def grab_frame(video, t, width, height):
    """Un fotogramma (array BGR) all'istante t, oppure None se ffmpeg non lo restituisce."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    if len(raw) < width * height * 3:
        return None
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3).copy()


def write_contact_sheets(result, detections, all_features, width, height, work_dir):
    """Provini per il controllo visivo: per ogni episodio 3 fotogrammi (≈2,4 s, 1,2 s e 0,4 s prima del
    passaggio) con i veicoli candidati riquadrati in giallo; 6 episodi per immagine. Il primo
    fotogramma, con il veicolo ancora lontano, mostra le strisce: serve a capire se è in ciclabile."""
    import cv2
    import numpy as np
    yellow = (0, 255, 255)  # BGR
    # le misure complete (con box_t) dei candidati, ritrovate a partire dai veicoli dell'episodio
    candidates_by_key = {(round(f["t0"], 2), round(f["t_near"], 2)): f for f in all_features if f["score"] > 0}
    tile_width, tile_height = 400, int(400 * height / width)
    rows = []
    for episode in result["episodes"]:
        vehicles = [candidates_by_key.get((round(v["t0"], 2), round(v["t_near"], 2))) for v in episode["vehicles"]]
        tiles = []
        for seconds_before in (2.4, 1.2, 0.4):
            t = max(0.0, episode["t"] - seconds_before)
            image = grab_frame(detections["video"], t, width, height)
            if image is None:
                image = np.zeros((height, width, 3), np.uint8)
            # riquadra ogni veicolo dell'episodio, se è stato visto vicino a questo istante
            for vehicle in vehicles:
                if not vehicle:
                    continue
                box_t, box = min(vehicle["box_t"], key=lambda tb: abs(tb[0] - t))
                if abs(box_t - t) < 0.4:
                    x1, y1, x2, y2 = box
                    cv2.rectangle(image, (x1, y1), (x2, y2), yellow, 8)
            tile = cv2.resize(image, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
            caption = f"#{episode['id']}  {t:.1f}s"
            cv2.putText(tile, caption, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)  # contorno nero
            cv2.putText(tile, caption, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, yellow, 2)
            tiles.append(tile)
        row = np.hstack(tiles)
        cv2.rectangle(row, (0, 0), (row.shape[1] - 1, row.shape[0] - 1), (60, 60, 60), 3)  # cornice grigia
        rows.append(row)

    # 6 righe (episodi) per immagine; l'ultima immagine è completata con righe nere
    episodes_per_sheet = 6
    for first_row in range(0, len(rows), episodes_per_sheet):
        sheet_rows = rows[first_row:first_row + episodes_per_sheet]
        sheet_rows += [np.zeros_like(rows[0])] * (episodes_per_sheet - len(sheet_rows))
        sheet_path = os.path.join(work_dir, f"{file_stem(detections['video'])}_parking_"
                                            f"{first_row // episodes_per_sheet:02d}.jpg")
        cv2.imwrite(sheet_path, np.vstack(sheet_rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subcommands = parser.add_subparsers(dest="cmd", required=True)

    detect = subcommands.add_parser("detect")
    detect.add_argument("video")
    detect.add_argument("--work", required=True)
    detect.add_argument("--fps", type=float, default=4.0)
    detect.add_argument("--jobs", type=int, default=3)
    detect.add_argument("--min-speed", type=float, default=1.5, help="m/s: sotto questa velocità GPS i tratti si saltano")

    analyze = subcommands.add_parser("analyze")
    analyze.add_argument("video")
    analyze.add_argument("--work", required=True)
    analyze.add_argument("--hfov", type=float, default=118.0, help="campo visivo orizzontale se manca il GPS per tarare")
    analyze.add_argument("--side", choices=["right", "both"], default="both",
                         help="lati da controllare (both: la bici può superare il veicolo da entrambi i lati)")
    analyze.add_argument("--max-gap", type=float, default=1.8,
                         help="m massimi tra traiettoria della bici e fianco del veicolo")
    analyze.add_argument("--max-zmin", type=float, default=7.5, help="la bici deve arrivare almeno a questa distanza (m)")
    analyze.add_argument("--ratio-min", type=float, default=0.3,
                         help="avvicinamento/velocità bici minimo (solo con >=3 targhe)")
    analyze.add_argument("--ratio-max", type=float, default=6.0)
    analyze.add_argument("--min-hits", type=int, default=4)
    analyze.add_argument("--motorcycles", action="store_true", help="considera anche moto e scooter parcheggiati")
    analyze.add_argument("--group", type=float, default=4.0, help="s: veicoli superati entro questo intervallo = un episodio")
    analyze.add_argument("--lead", type=float, default=2.5, help="secondi prima del passaggio")
    analyze.add_argument("--tail", type=float, default=0.8, help="secondi dopo il passaggio")
    analyze.add_argument("--no-sheets", action="store_true")
    analyze.add_argument("--debug", action="store_true")

    args = parser.parse_args()
    {"detect": cmd_detect, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
