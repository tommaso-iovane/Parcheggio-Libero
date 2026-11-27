# Script della skill `montaggio-parcheggi`: come funzionano

Questo file è per chi deve **usare a fondo o modificare** gli script in `scripts/`. Il flusso di
lavoro (cosa fare, in che ordine, cosa controllare a vista) sta in [`SKILL.md`](SKILL.md).

Gli script trovano gli episodi, ricavano gli indirizzi e censurano le targhe. Il montaggio vero
e proprio si fa in FilmCraft con i suoi comandi, non qui.

## Mappa

| Script | Passo di SKILL.md | Cosa fa | Dipendenze |
|---|---|---|---|
| `setup_venv.sh` | 0 | crea o aggiorna il venv con i modelli ONNX, stampa il percorso di python | `uv`, Python 3.12 |
| `ort_runtime.py` | — | sceglie il runtime ONNX (GPU, OpenVINO CPU, CPU standard) per gli altri script | onnxruntime |
| `find_parking.py` | 1a | `detect`: veicoli e targhe sul video; `analyze`: episodi di parcheggio e provini | venv |
| `scan_video.py` | 1b, 1c | fogli provini a intervalli fissi e picchi audio (clacson, frenate) | venv (cv2, numpy) |
| `geolocate.py` | 1d | posizione GPS e indirizzo (Nominatim) di istanti o episodi | solo libreria standard |
| `censor_plates.py` | 3 | `detect`: targhe nelle clip della sequenza; `apply`: maschere mosaico nel `.fcproj` | venv |
| `verify_censor.py` | 5 | cerca targhe ancora nitide nel video esportato | venv |
| `make_csv.py` | 5 | CSV degli indirizzi e TXT delle coordinate, dall'`episodi.json` | solo libreria standard |

Tutti gli script decodificano il video con **ffmpeg/ffprobe esterni**: fotogrammi `bgr24` grezzi
letti da una pipe. Non linkano librerie di FFmpeg.

## Ambiente e runtime

### `setup_venv.sh`

- Il venv sta in `${MONTAGGIO_VENV:-~/.cache/montaggio-parcheggi/venv}` e lo script stampa su
  stdout il percorso di python (`PY=$(…/setup_venv.sh)`).
- Su Linux e Windows x86_64 installa `open-image-models[onnx-openvino]`, altrove
  `open-image-models[onnx]`. `onnxruntime` e `onnxruntime-openvino` forniscono lo stesso modulo,
  quindi non possono stare insieme: lo script disinstalla quello standard prima di installare
  OpenVINO.
- Se OpenVINO non si installa, ripiega su `onnxruntime` standard e crea `venv/.no-openvino`, così
  alle esecuzioni successive non riprova.
- È idempotente: se import e provider sono già a posto, stampa il percorso ed esce (meno di 1 s).
- I modelli (`rf-detr-nano-384-coco`, `yolo-v9-s-608-license-plate-end2end`, circa 140 MB) li
  scarica `open_image_models` al primo uso.

### `ort_runtime.py`

Tutti gli script creano i rilevatori con `ort_runtime.create(model, conf, threads, gpu=False)`.
La scelta dipende da `MONTAGGIO_ORT_DEVICE`:

| Valore | Modello veicoli | Modello targhe |
|---|---|---|
| `auto` (predefinito) | OpenVINO **GPU** se `get_available_openvino_device_ids()` contiene `GPU`, altrimenti OpenVINO CPU | OpenVINO CPU |
| `CPU` | OpenVINO CPU | OpenVINO CPU |
| `off` | provider CPU standard | provider CPU standard |

Senza `onnxruntime-openvino` (per esempio su macOS) si usa sempre il provider CPU standard.

- **`gpu=True` va passato solo per il modello dei veicoli.** Il modello delle targhe non compila
  sul plugin GPU di OpenVINO: l'errore di shape inference è su `/end2end/Unsqueeze`, anche con
  `precision: FP32`. Se la creazione su GPU fallisce, `create()` ripiega da solo sulla CPU e
  scrive "GPU non utilizzabile".
- **GPU in f16.** Con la precisione predefinita i riquadri si spostano di qualche pixel rispetto
  alla CPU: su 40 fotogrammi, 333 veicoli invece di 328 e scarti fino a 7 px. In FP32 i risultati
  sono identici alla CPU ma il modello va più lento che sulla CPU, quindi non si usa.
- **Thread.** Su CPU ibride (il Core Ultra 7 165U ha 2 core P e 10 E) più di circa 4 thread per
  modello rallentano: con 14 thread 214 ms per fotogramma, con 4 thread 160 ms.
  `threads_per_job(jobs)` restituisce al massimo 4 thread; il parallelismo si ottiene con più
  processi. Con `threads=None` (processo unico, come in `verify_censor.py`) OpenVINO CPU sceglie
  da sé i thread.
- `describe(gpu=…)` restituisce la stringa che gli script stampano, per esempio
  `veicoli: OpenVINO GPU, targhe: OpenVINO CPU`.
- Per i driver della GPU Intel serve `intel-opencl-icd`. L'NPU non è supportata finché il sistema
  non ha i driver; in quel caso OpenVINO non la elenca.

## `find_parking.py`

### `detect VIDEO --work DIR [--fps 4] [--jobs 3] [--min-speed 1.5]`

1. `probe_video` legge larghezza, altezza e durata con ffprobe.
2. `load_bike_speed` legge la velocità GPS della bici con `geolocate.speed_profile` (campioni ogni
   0,5 s, dal GPMF della GoPro). Senza GPS si analizza tutto il video.
3. `moving_spans` individua i tratti in cui la bici si muove: ogni campione sopra `--min-speed` m/s
   apre una finestra di ±3 s, e le finestre sovrapposte vengono fuse. `split_into_chunks` divide
   i tratti in pezzi da 120 s al massimo.
4. Un `Pool` di `--jobs` processi `spawn` esegue `detect_chunk` su ogni pezzo. Ogni processo
   carica i modelli, decodifica il pezzo con
   `ffmpeg -skip_loop_filter all -ss … -t … -vf fps=4` e su ogni fotogramma esegue i due modelli:
   - veicoli, con soglia 0,35, tenendo solo le classi COCO `car`, `truck`, `bus`, `motorcycle`,
     `train`;
   - targhe, con soglia 0,3, sul fotogramma intero.
5. Ogni pezzo scrive `DIR/<nome>.det.parts/<inizio>-<fine>_<fps>.json`. **Ripresa**: un pezzo con
   il file già presente non si rifà. Se cambi `--fps`, o se cambiano i confini dei pezzi, i nomi
   cambiano e il lavoro si rifà.
6. Alla fine i pezzi vengono uniti in `DIR/<nome>.det.json`:

```json
{"video": "...", "w": 1920, "h": 1440, "fps": 4, "duration": 1061.0,
 "spans": [[s, e], ...], "speed": [[t, m_s], ...],
 "frames": [{"t": 562.25, "v": [[x1, y1, x2, y2, conf, "car"], ...], "p": [[x1, y1, x2, y2, conf], ...]}]}
```

### `analyze VIDEO --work DIR [opzioni]`

Legge il `.det.json` e impiega pochi secondi (circa 30 s su 17 minuti di girato).

1. **`attach_plates`** assegna a ogni veicolo la larghezza della targa più larga che cade nella
   parte bassa del suo riquadro (dal 30 % dell'altezza in giù), con confidenza almeno 0,4 e
   larghezza sotto il 90 % di quella del veicolo.
2. **`track_vehicles`** collega le rilevazioni in tracce. La posizione del riquadro si prevede
   in modo lineare dagli ultimi due fotogrammi (al massimo 3 passi avanti), l'abbinamento è greedy
   su IoU > 0,15 o centro entro mezzo riquadro, e una traccia si chiude dopo 1,2 s in cui non
   viene vista.
3. **`calibrate`** tara la camera su ogni video:
   - *focale*: per un veicolo fermo con targa vale `0,52 m / larghezza_targa = distanza / focale`,
     e la distanza cala alla velocità GPS della bici. Quindi `focale = velocità / −pendenza`.
     Tra le stime plausibili si prende la moda, in una finestra logaritmica di ±0,12. Servono
     almeno 5 stime, altrimenti si usa la focale calcolata da `--hfov` (118°);
   - *piano stradale*: retta robusta tra `1/distanza` (dalla targa) e il bordo basso del riquadro.
     Servono almeno 20 punti.
4. **`track_features`** calcola per ogni traccia:
   - la distanza: dalla targa se è larga almeno 12 px, altrimenti dalle ruote sul piano stradale;
     solo valori tra 0,8 e 40 m;
   - la posizione laterale dei fianchi, proiettati con la focale;
   - `closing`, la velocità di avvicinamento (pendenza robusta entro 25 m), e `ratio` =
     `closing / velocità bici`, circa 1 se il veicolo è fermo;
   - `gap`, la distanza laterale mediana tra la traiettoria e il fianco, misurata tra 2,5 e 14 m;
   - `zmin`, la distanza minima; `exit`, da dove il veicolo esce dall'inquadratura.
5. **`score_track`** scarta autobus e tram (`bus`/`train`) e le moto (salvo `--motorcycles`).
   Scarta anche i veicoli che non arrivano entro `--max-zmin` 7,5 m, quelli con `gap` sopra
   `--max-gap` 1,8 m e quelli con `ratio` fuori da [0,3, 6], cioè che si allontanano o viaggiano
   con la bici. Con `--debug`, il motivo dello scarto finisce in `why`, in `<nome>.tracks_debug.json`.
6. **Episodi**: i veicoli superati entro `--group` 4 s dal primo formano un episodio. `start`
   cade `--lead` 2,5 s prima del passaggio (ma non prima che il veicolo compaia, meno 0,5 s);
   `end` cade `--tail` 0,8 s dopo l'ultimo passaggio. `t` è il primo passaggio, `cx` il centro
   orizzontale del veicolo circa 1 s prima.
7. Scrive `DIR/<nome>.parking.json` (`episodes[]` con `id`, `start`, `end`, `t`, `score`, `tipo`,
   `cx`, `vehicles[]`) e i provini `DIR/<nome>_parking_NN.jpg`, che si saltano con `--no-sheets`.
   Ogni foglio contiene 6 episodi, con 3 fotogrammi ciascuno (circa 2,4, 1,2 e 0,4 s prima del
   passaggio) e i candidati riquadrati in giallo. I fotogrammi li estrae `grab_frame`, una
   chiamata ffmpeg per fotogramma.

### Tempi e qualità misurati

Su GH010131 (1061 s, di cui 698 in movimento), con un Core Ultra 7 165U, 3 processi da 4 thread:

| Runtime | `detect` | Candidati | Recall sulle 11 clip del reel di riferimento |
|---|---|---|---|
| veicoli GPU f16, targhe OpenVINO CPU | 548 s | 56 | 11/11 |
| OpenVINO CPU | 692 s | 53 | 11/11 |
| onnxruntime CPU | 1164 s | 53 | 11/11 |

- OpenVINO CPU e runtime standard danno gli **stessi 53 episodi agli stessi istanti**. Su 240
  fotogrammi, 232 sono identici bit per bit; negli altri la confidenza cambia di 0,001 al massimo.
- La GPU aggiunge 3 candidati (a 524, 815 e 896 s) e non ne perde nessuno.
- Il limite pratico è il **calore**: il package arriva a 96 °C. Un test breve, a CPU fredda,
  sovrastima il guadagno: misura sempre su un video intero.
- Pezzi più corti (60 s) con i più lunghi in coda per primi non hanno cambiato il tempo (689 s
  contro 692) e spostano gli istanti campionati: sono stati provati e scartati.
- Analizzare le targhe solo su un fotogramma su due è risultato più lento con OpenVINO, ed è stato
  scartato.
- La decodifica costa poco: 1,8 s per 30 s di video a 4 fps.

## `scan_video.py VIDEO --out DIR [--every 2] [--start S] [--end S] [--cols 4] [--rows 4] [--thumb 480] [--no-audio]`

- **Fogli provini**: ffmpeg estrae un fotogramma ogni `--every` s tra `--start` e `--end`, e
  lo script compone griglie `cols×rows` di miniature larghe `--thumb` px, con il tempo sorgente
  `t=…`. Scrive `DIR/<nome>_sheet_NNN.jpg`.
- **Picchi audio** (`audio_peaks`): audio mono a 8 kHz, RMS in dB su finestre da 100 ms,
  confrontato con la mediana di ±5 s attorno. Un evento parte dove la finestra supera la mediana
  di oltre 8 dB e continua finché la supera di oltre 6 dB. Lo script tiene i 40 eventi più forti e
  scrive `DIR/<nome>_audio_peaks.txt` (`t`, `+dB`, `durata`), in ordine di tempo.
- Per rifinire un episodio: `--start t-4 --end t+1 --every 0.5` (o `0.75`) e `--no-audio`.

## `geolocate.py VIDEO (--times T … | --episodes episodi.json) [--gpx F] [--no-gpx] [--tz Europe/Rome] [--json OUT]`

- **GPS del video**: `gpmf_stream` trova la traccia dati "GoPro MET" e `_walk` ne decodifica i
  blocchi KLV GPMF: `GPS5` per le posizioni, `GPSU` per l'ora UTC, `SCAL` per la scala.
  `speed_profile` (usata da `find_parking.py`) restituisce `[(t, m/s)]` ogni 0,5 s.
- **Ora d'inizio**: dal `GPSU` del video; se manca, da `creation_time`, che le GoPro scrivono in
  ora locale marcata come UTC (si corregge con `--tz`).
- **GPX**: `similar_gpx` cerca nella cartella del video un `.gpx` con lo stesso nome o con un solo
  carattere diverso. Lo usa solo se i suoi orari coprono l'istante richiesto, altrimenti lo scarta
  e scrive il motivo in una riga che inizia con `·`. Le posizioni si interpolano con `interp`.
- **Indirizzo**: `reverse` chiama Nominatim (OpenStreetMap) con le sole coordinate, al massimo una
  richiesta al secondo, con User-Agent generico. La cache sta in
  `~/.cache/montaggio-parcheggi/geocode.json`. Senza rete il campo `error` resta valorizzato:
  l'indirizzo non va inventato.
- Con `--episodes`, aggiunge a ogni episodio del video indicato `indirizzo`, `via`, `civico`,
  `citta`, `lat`, `lon`, `maps`, `fonte` (e `error` se serve). Usa `t`, oppure il centro tra
  `start` ed `end`, e riscrive il file.

## `censor_plates.py`

Lavora sul `.fcproj` **salvato**. Le maschere sono in pixel della sorgente e i keyframe in tempo
sorgente, quindi restano giuste con qualunque scala o posizione della clip.

### `detect --project P --sequence ID|NOME --work DIR [--conf 0.2] [--stride 2] [--tiles lower|all|none] [--jobs 3] [--only C,C] [--sheet-step 10]`

1. `clips_of` legge dal progetto le clip video della sequenza: percorso, `source_in`, tick per
   fotogramma sorgente e numero di fotogrammi usati, tenendo conto di velocità e interpretazione
   del frame rate. Le clip al contrario vengono saltate, con un avviso.
2. **Cache** `DIR/detections.json`: la chiave è `percorso|source_in|fotogrammi|conf`. `--stride` e
   `--tiles` non invalidano la cache: per rifare una clip in modo accurato si usa `--only`.
3. `detect_clip`, un processo per clip, con `--jobs` processi in parallelo, decodifica i
   fotogrammi della clip. Su un fotogramma ogni `--stride`, e sempre sull'ultimo, esegue il
   modello delle targhe sul fotogramma intero e sui riquadri di `tile_boxes`: `lower`, due
   riquadri al 60 % nella fascia bassa; `all`, i 4 angoli più il centro. Poi unisce i risultati
   con `nms`.
4. `link` collega le rilevazioni in tracce: previsione lineare, abbinamento su IoU > 0,05 o
   centro vicino, chiusura dopo `MAX_GAP` 8 fotogrammi. `build_tracks` tiene le tracce con
   confidenza almeno 0,5, oppure con almeno 3 rilevazioni e confidenza almeno 0,3. `densify`
   interpola i fotogrammi saltati, leviga con una media mobile a 3, estende di `EXTEND` 3
   fotogrammi prima e dopo e allarga il riquadro con un margine generoso.
5. Scrive `DIR/tracks.json` (`{clip: [{start, boxes, conf, hits}]}`) e i fogli
   `DIR/sheets/clip<C>_<n>.jpg`: un fotogramma ogni `--sheet-step`, 9 per foglio, con le zone già
   pixelate e numerate `#n`.

### `apply --project P --sequence ID|NOME --work DIR [--drop CLIP:N …]`

- Prima di tutto copia il progetto in `DIR/<progetto>.bak-AAAAMMGG-HHMMSS`.
- Toglie gli effetti `mosaic` creati da un `apply` precedente, riconosciuti dalle maschere che si
  chiamano `Targa …`.
- Per ogni clip con tracce, escluse quelle indicate con `--drop`, aggiunge un effetto `mosaic`
  (blocchi da circa 30 px sorgente) con una maschera per targa: un tracciato rettangolare con un
  keyframe per fotogramma e l'opacità a 0 o 100, in hold, fuori o dentro l'intervallo.
- Riscrive il `.fcproj`. Poi in FilmCraft serve `file.open`.

Tempi misurati su un reel da 24 s con 8 clip: 224 s col runtime standard, 228 s con OpenVINO CPU,
29 tracce identiche. Qui OpenVINO non accelera, perché il modello delle targhe guadagna poco.

## `verify_censor.py VIDEO.mp4 --out DIR [--stride 2] [--min-width 45] [--conf 0.45] [--sharp 5]`

- Decodifica tutto il video esportato. Su un fotogramma ogni `--stride` esegue il modello delle
  targhe sul fotogramma intero e su due quadrati, in alto e in basso (in orizzontale, a sinistra
  e a destra).
- Scarta le rilevazioni più strette di `--min-width` px e quelle sovrapposte a una già trovata.
- `detail` misura il dettaglio fine: la mediana della differenza tra righe o colonne adiacenti.
  Un mosaico vale circa 0–2, una targa leggibile più di 5. Sopra `--sharp` la targa conta come
  scoperta.
- Raggruppa le rilevazioni in eventi (entro 0,5 s, nella stessa zona) e scrive
  `DIR/residui.json` e `DIR/residui_NN.jpg`, 8 eventi per immagine cerchiati in rosso.
- **Esce con 1 se trova qualcosa**, con 0 se il video è pulito.
- Gira in un processo solo. Tempi misurati: 140 s col runtime standard, 125 s con OpenVINO CPU,
  per 24 s di video.

## `make_csv.py episodi.json --out …_indirizzi.csv [--coords …_coordinate.txt] [--tz Europe/Rome]`

- Usa solo gli episodi con `ordine` e `inizio_reel`, in ordine di `ordine`.
- Colonne del CSV: `n`, `inizio_reel` (mm:ss), `tipo`, `descrizione`, `video`, `t_sorgente`,
  `indirizzo`, `lat`, `lon`, `maps`, `fonte`, `data_ora`. `data_ora` è in UTC: inizio della
  registrazione (da `geolocate`) più `t`.
- Il CSV usa `;` come separatore ed è in UTF-8 con BOM, così Excel lo apre bene.
- Il TXT delle coordinate ha una riga `lat,lon` per episodio. Gli episodi senza coordinate vengono
  saltati e lo script li elenca.

## File di lavoro

Tutti stanno nella cartella di lavoro scelta con `--work` / `--out` (lo scratchpad, `lavoro/`).

| File | Scritto da | Contenuto |
|---|---|---|
| `parcheggi/<nome>.det.parts/*.json` | `find_parking detect` | rilevazioni per pezzo (servono a riprendere) |
| `parcheggi/<nome>.det.json` | `find_parking detect` | tutte le rilevazioni a 4 fps, velocità GPS |
| `parcheggi/<nome>.parking.json`, `_parking_NN.jpg` | `find_parking analyze` | episodi candidati e provini |
| `scan/<nome>_sheet_NNN.jpg`, `_audio_peaks.txt` | `scan_video` | provini e picchi audio |
| `episodi.json` | l'agente, poi `geolocate` | episodi tenuti, con indirizzo, `ordine` e `inizio_reel` |
| `censura/detections.json`, `tracks.json`, `sheets/` | `censor_plates detect` | cache, tracce, fogli di controllo |
| `censura/<progetto>.bak-*` | `censor_plates apply` | copia del progetto prima di scrivere |
| `verifica/residui.json`, `residui_NN.jpg` | `verify_censor` | targhe nitide rimaste |

Cache globali: `~/.cache/montaggio-parcheggi/venv` (ambiente) e
`~/.cache/montaggio-parcheggi/geocode.json` (indirizzi).

## Se modifichi gli script

- **Prova di regressione del rilevamento**: GH010131 (`movies/parcheggi/GH010131.MP4`) con il reel
  di riferimento `movies/parcheggi/montaggio_parcheggi.filmcraft`. Le 11 clip della sequenza
  "Parcheggi su ciclabile e marciapiede" (`source_in` e `duration` in tick) devono cadere ciascuna
  dentro un episodio del `.parking.json`. Il recall deve restare **11/11** e i candidati devono
  restare intorno ai 50 (oggi 53 su CPU, 56 con GPU).
- **Confronto tra runtime**: chiama `find_parking.detect_chunk` sullo stesso tratto (per esempio
  560–620 s) con `MONTAGGIO_ORT_DEVICE=off` e poi con il valore predefinito, e confronta le
  rilevazioni fotogramma per fotogramma.
- **Misura i tempi su un video intero**, non su pochi fotogrammi, per via del calore.
- Censura e verifica: rilancia `censor_plates detect` su una **copia** di un `.fcproj` recente
  (`detect` legge soltanto, `apply` scrive) e `verify_censor` sul suo `.mp4`. Confronta
  `tracks.json` e `residui.json`.
- Non inviare a Nominatim altro che coordinate, e non cambiare l'User-Agent generico.
- Dopo una modifica: `python -m py_compile scripts/*.py` e `bash -n scripts/setup_venv.sh`.
  Se cambi il comportamento, aggiorna sia `SKILL.md` sia questo file.
