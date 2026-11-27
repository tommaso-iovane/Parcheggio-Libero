---
name: montaggio-parcheggi
description: Crea un reel verticale per Instagram dai video GoPro in movies/parcheggi/input. Trova in automatico i parcheggi abusivi sulla ciclabile o sul marciapiede (esclusi i mezzi pubblici) e i "close call" degli automobilisti (tagli di strada, passaggi col rosso, altre infrazioni al codice della strada). Ricava l'indirizzo di ogni episodio dal GPX o dal GPS della GoPro. Monta un breve video 4:5 (1080×1350, inquadratura dezoomata) in FilmCraft con l'indirizzo di ogni episodio come sottotitolo, censura le targhe, aggiunge una musica presa da movies/parcheggi, esporta in movies/parcheggi/output, salva accanto all'export un CSV con gli indirizzi e un TXT con le coordinate, e sposta i video usati in movies/parcheggi/old-input. Usare quando l'utente chiede di fare/rifare "un video come quello dei parcheggi", un reel sulla ciclabile, o di montare i nuovi video in input.
---

# Reel "parcheggi e close call" per Instagram

Tutto il montaggio si fa in FilmCraft tramite i suoi comandi (server MCP `filmcraft-headless`, oppure
`filmcraft` se l'app desktop è aperta con `--control`). Gli script Python di questa skill servono
a trovare gli episodi, a ricavare gli indirizzi e a censurare le targhe. La skill non pubblica
nulla: il caricamento su Instagram lo fa l'utente a mano.

Procedi senza fare domande, tranne dove la skill lo dice esplicitamente: musica mancante, nomi in
conflitto in `old-input/`.

Percorsi (relativi alla radice del repo FilmCraft):

| Cosa | Dove |
|---|---|
| Video da montare | `movies/parcheggi/input/` |
| Musiche disponibili | file audio (`.wav .mp3 .flac .m4a .aac .ogg .aiff`) direttamente in `movies/parcheggi/` |
| Export e progetto | `movies/parcheggi/output/` |
| Video già usati | `movies/parcheggi/old-input/` |
| Script | `.claude/skills/montaggio-parcheggi/scripts/` |
| File di lavoro (fogli provini, cache) | lo scratchpad della sessione, in una cartella `lavoro/` |

Il tempo in FilmCraft è in tick: **254 016 000 000 tick = 1 s**. I comandi accettano anche
`{"seconds": …}`.

## 0. Preparazione

1. Ambiente Python per gli script, da creare una volta sola (servono `uv` e Python 3.12; il primo
   uso scarica i modelli ONNX, circa 140 MB in tutto):
   ```bash
   PY=$(.claude/skills/montaggio-parcheggi/scripts/setup_venv.sh)
   ```
   Lo script stampa il percorso dell'interprete da usare per gli altri script. Su Linux e Windows
   x86_64 installa `onnxruntime-openvino`. Il runtime lo sceglie `scripts/ort_runtime.py`, e ogni
   script lo scrive a terminale:
   - **Usa la GPU Intel quando possibile.** Di default (`MONTAGGIO_ORT_DEVICE=auto`) il modello
     dei veicoli va sulla GPU integrata, se OpenVINO la vede: servono i driver OpenCL (pacchetto
     `intel-opencl-icd`, già installato su questo portatile). Il messaggio di `detect` deve dire
     `veicoli: OpenVINO GPU`. Se dice `OpenVINO CPU` la GPU non è disponibile: avvisa l'utente
     che con i driver il rilevamento è più veloce, poi prosegui.
   - Il modello delle targhe resta sempre su OpenVINO CPU: il plugin GPU di OpenVINO non riesce
     a compilarlo. Anche censura e verifica quindi girano su CPU.
   - Se la GPU fallisce all'avvio, gli script ripiegano da soli sulla CPU (messaggio "GPU non
     utilizzabile").
   - `MONTAGGIO_ORT_DEVICE=CPU` tiene tutto su OpenVINO CPU (risultati identici al runtime
     standard), `off` usa il runtime standard. Serve solo per confronti o se la GPU dà problemi.

   Il funzionamento degli script è descritto in `AGENTS.md`, accanto a questo file.
2. Elenca gli input: `ls movies/parcheggi/input`, poi `ffprobe` su ciascuno (durata, risoluzione,
   fps). **Se la cartella è vuota, fermati e dillo all'utente.** I video GoPro lunghi sono
   spezzati in capitoli (`GH01xxxx`, `GH02xxxx`, …): trattali come un unico giro, in ordine.
3. Elenca le musiche in `movies/parcheggi/`. **Non generarne di nuove.** Se non ce n'è nessuna,
   chiedi all'utente quale usare.
4. Elenca i file `.gpx` in `input/`. Un GPX va con il video che ha nome uguale o diverso di un solo
   carattere (`GH010028.gpx` ↔ `GH020028.mp4`). Attenzione: GoPro numera i capitoli
   `GH01…`, `GH02…`, quindi un GPX può appartenere al capitolo *precedente*. `geolocate.py`
   (passo 1d) controlla gli orari e scarta i GPX che non coprono il video.

## 1. Parcheggi abusivi: rilevamento automatico + controllo visivo

### 1a. Rilevamento (automatico)

Per ogni video di input, **in background** (`run_in_background`), uno dopo l'altro:

```bash
$PY .claude/skills/montaggio-parcheggi/scripts/find_parking.py detect movies/parcheggi/input/GH0xxxxx.MP4 \
    --work <scratchpad>/lavoro/parcheggi
```

Lo script fa un solo passaggio sul video, a 4 fotogrammi al secondo, con due rilevatori: veicoli
(RF-DETR COCO, che distingue auto, furgoni, camion, moto e autobus) e targhe. Salta i tratti in
cui la bici è ferma, usando la velocità GPS registrata nel video, e lavora su 3 processi paralleli
da 4 thread. Più thread per processo non servono: sulle CPU ibride (pochi core P) i modelli
rallentano. Tempi misurati su GH010131 (17 minuti di girato, di cui 11,6 in movimento) con il
portatile Core Ultra 7 165U:

| Runtime | Tempo di `detect` | Candidati | Recall |
|---|---|---|---|
| veicoli su GPU, targhe su OpenVINO CPU (predefinito) | **9 min** | 56 | 11/11 |
| tutto su OpenVINO CPU | 11,5 min | 53 | 11/11 |
| onnxruntime standard | 19,4 min | 53 | 11/11 |

Sulla GPU i calcoli sono in f16, quindi i riquadri si spostano di pochi pixel: i 56 candidati
sono gli stessi 53 della CPU più 3. Il limite resta il calore, perché la CPU arriva a 96 °C. Se
`detect` si interrompe, riparte dai tratti mancanti. Al primo uso scarica i modelli (~140 MB).

Per non restare fermi: mentre `detect` gira sul video successivo, fai `analyze`, il controllo dei
provini (1b) e i picchi audio (1c, pochi secondi) del video già pronto.

Poi, in pochi secondi:

```bash
$PY .claude/skills/montaggio-parcheggi/scripts/find_parking.py analyze movies/parcheggi/input/GH0xxxxx.MP4 \
    --work <scratchpad>/lavoro/parcheggi
```

L'analisi traccia ogni veicolo e ne stima distanza e posizione laterale rispetto alla bici. La
distanza viene dalle targhe (52 cm) o dal punto di contatto delle ruote con l'asfalto; focale e
piano stradale vengono tarati in automatico su ogni video, usando le targhe e la velocità GPS.
Restano candidati i veicoli che:
- non sono autobus o tram, e non sono moto o scooter (per includerli: `--motorcycles`);
- la bici avvicina fino a meno di 7,5 m;
- passano a meno di 1,8 m dalla traiettoria della bici, su qualunque lato;
- non si allontanano né viaggiano insieme alla bici.

Il risultato è `GH0xxxxx.parking.json`. Ogni episodio ha `start`/`end` (secondi sorgente), `t`
(istante del passaggio), `score`, `cx` (centro orizzontale del veicolo in pixel sorgente, per
l'inquadratura del passo 2) e i veicoli coinvolti con tipo, lato e distanza laterale. Ci sono anche i
provini `GH0xxxxx_parking_NN.jpg`: 6 episodi per immagine, ognuno con 3 fotogrammi (circa 2,4 s,
1,2 s e 0,4 s prima del passaggio) e i veicoli candidati riquadrati in giallo.

**Taratura e risultati misurati.**
- Sulle 11 clip scelte a mano del reel di riferimento (GH010131) l'analisi le trova tutte (recall
  11/11), su circa 50 candidati per 17 minuti di girato.
- Nella prova su GH020028 i candidati erano 59, di cui circa 10 veri parcheggi abusivi.
- La geometria da sola non distingue un'auto ferma *sulla* ciclabile da una parcheggiata
  regolarmente *accanto*, o in coda nella corsia delle auto. Lo distingue il contesto visivo
  (strisce, cordolo, marciapiede). Per questo il passo 1b è obbligatorio.

### 1b. Controllo visivo dei candidati (obbligatorio)

Guarda **tutti** i provini `*_parking_NN.jpg`. Per ogni episodio decidi se tenerlo: **tienilo**
se il veicolo è fermo e senza conducente alla guida, e occupa:
- la corsia ciclabile (strisce gialle/bianche, simbolo della bici, asfalto rosso, cordolo);
- oppure il marciapiede, un attraversamento pedonale o ciclabile, uno scivolo, le strisce gialle
  di una fermata;
- oppure costringe la bici a scartarlo.

Contano anche i furgoni e i camion che scaricano in ciclabile, e le auto ferme in ciclabile con
le quattro frecce o con il conducente accanto.

**Scarta**:
- le auto parcheggiate regolarmente negli stalli o lungo il marciapiede, fuori dalla ciclabile;
- i veicoli in coda al semaforo o nel traffico;
- i veicoli in movimento: che attraversano, che arrivano in senso opposto, che svoltano;
- i mezzi pubblici sfuggiti al filtro (autobus, tram, mezzi ATM) e i mezzi delle forze dell'ordine;
- i veicoli lontani o coperti.

**La regola che evita quasi tutti gli errori: da che parte della striscia sta il veicolo?** Usa il
primo dei tre fotogrammi, quello con il veicolo ancora lontano: si vede la striscia (gialla o
bianca) che separa la ciclabile dalla corsia delle auto. Se il veicolo è dal lato delle auto,
**non è un parcheggio in ciclabile**, anche se la bici gli passa vicino.

Nella prova, valutando solo da 2 fotogrammi ravvicinati, 3 candidati su 11 sembravano in
ciclabile ma erano veicoli in coda nella corsia accanto. Quindi, prima di tenerlo, guarda **sempre
da vicino**:
- ogni candidato con il veicolo a sinistra o davanti alla bici;
- ogni candidato in cui la striscia non si vede bene.

```bash
$PY …/scan_video.py VIDEO --out <scratchpad>/lavoro/zoom --start <t-4> --end <t+1> --every 0.75 --no-audio --cols 4 --rows 2
```

Nella stessa via ci sono spesso più candidati di seguito. Tieni il più eclatante, al massimo due
per via, a meno che non siano tutti violazioni evidenti.

### 1c. Close call e altre infrazioni

Questa parte è meno automatica. Parti dai picchi audio (clacson, frenate, urla):

```bash
$PY .claude/skills/montaggio-parcheggi/scripts/scan_video.py movies/parcheggi/input/GH0xxxxx.MP4 \
    --out <scratchpad>/lavoro/scan --every 2
```

Guarda `*_audio_peaks.txt` e, per ogni picco, il tratto da vicino (`--start/--end --every 0.5`).
I picchi trovano anche parcheggi sfuggiti al passo 1. Nella prova, un clacson a 386 s ha portato a
un camion che scaricava in ciclabile, con la bici costretta a passare nel traffico.
Se c'è tempo, scorri anche i fogli provini a 2 s: per 17 minuti sono circa 33 immagini. Cerca:
- auto che tagliano la strada alla bici (svolta a destra davanti, uscita da un passo carrabile,
  immissione senza precedenza);
- sorpassi troppo stretti e passaggi col rosso;
- invasioni della ciclabile in marcia, contromano, portiere aperte senza guardare;
- mancata precedenza agli attraversamenti.

### Elenco episodi

Scrivi gli episodi tenuti in `<scratchpad>/lavoro/episodi.json`, una lista. Per ciascuno metti:
`file`, `start` ed `end` in secondi sorgente, `t` (l'istante clou), `tipo` (`parcheggio` |
`close_call`), `descrizione` breve, `cx` (dal parking.json, oppure stimato dai provini) e un
`voto` da 1 a 5 su quanto è chiaro ed eclatante. Tieni solo gli episodi in cui l'infrazione si
capisce in un attimo, anche senza audio. Per un parcheggio una buona clip va da `t − 2,5 s` a
`t + 0,5 s`. Dopo il montaggio aggiungi a ogni episodio usato `ordine` (1, 2, …: posizione nel
reel) e `inizio_reel` (secondi dall'inizio del reel): servono per il CSV e il TXT del passo 5.

## 1d. Indirizzo di ogni episodio

Per ogni video con episodi selezionati:

```bash
python3 .claude/skills/montaggio-parcheggi/scripts/geolocate.py movies/parcheggi/input/GH0xxxxx.MP4 \
    --episodes <scratchpad>/lavoro/episodi.json
```

Lo script usa solo la libreria standard di Python, quindi basta `python3` (oppure `$PY`). Aggiunge
a ogni episodio di quel video `indirizzo` (es. "Corso Buenos Aires 16, Milano"), `via`,
`civico`, `citta`, `lat`, `lon`, `maps` (link OpenStreetMap) e `fonte`. Prende l'istante `t` se
c'è, altrimenti il centro dell'episodio. Per un parcheggio conviene impostare `t` all'istante in
cui si passa accanto al veicolo.

- **Fonte della posizione.** Usa il GPX corrispondente solo se i suoi orari coprono il video;
  altrimenti usa il GPS registrato dentro l'MP4 GoPro (traccia "GoPro MET"), già allineato ai
  fotogrammi. Le righe che iniziano con `·` spiegano la scelta (ad esempio "GH010028.gpx copre
  07:35–07:47, il video 07:47–08:05: … ignorato"): riportale all'utente.
- **Geocoding.** Usa Nominatim (OpenStreetMap), gratuito, limitato a 1 richiesta al secondo e con
  cache in `~/.cache/montaggio-parcheggi/`. Invia **solo le coordinate**, mai nomi o altri dati
  dell'utente. Senza rete gli indirizzi restano vuoti, con il campo `error`: segnalalo, non
  inventare indirizzi.
- **Precisione.** Il GPS sbaglia di qualche metro: il civico è indicativo, la via è affidabile.
  Se via o civico non ti tornano con quello che si vede nel fotogramma, segnalalo.
- Per istanti singoli: `geolocate.py VIDEO --times 123.4 456.7`.

## 2. Montaggio verticale 4:5 con indirizzi

Obiettivo: **20–45 s** (massimo 60), con clip da 1,5 a 4 s, una per episodio. Il ritmo deve
essere veloce.

Ordine consigliato:
1. Apri con l'episodio più forte (di solito un close call, oppure il parcheggio più assurdo).
   È l'aggancio dei primi 2 secondi.
2. Alterna parcheggi e close call; evita due clip quasi uguali di fila.
3. Chiudi con un episodio forte o con un parcheggio "da antologia".

Se ci sono troppi episodi buoni, scegli quelli con il voto più alto. Se sono pochi, va bene un
reel più corto: non allungare con clip deboli.

**Formato: 4:5, 1080×1350, dezoomato.** Il 9:16 tagliava troppo (restavano 810 px dei 1920 della
GoPro). Il 4:5 è il formato verticale più largo che Instagram mostra intero nel feed; in più la
sorgente non riempie il fotogramma ma è rimpicciolita al **75 %**: si vedono 1440 px su 1920
(tre quarti dell'inquadratura), con una banda nera sottile in alto e una più alta in basso, dove
va il sottotitolo con l'indirizzo.

```text
 1080×1350
┌──────────────┐  y 0–60     banda nera
│              │
│   video 75 % │  y 60–1140  sorgente 1920×1440 → 1440×1080, ritagliata a 1080 di larghezza
│              │
├──────────────┤
│  Via X 12    │  y 1140–1350 sottotitolo (indirizzo)
│   Milano     │
└──────────────┘
```

Comandi FilmCraft (verificati):

```text
file.newProject   {"name": "parcheggi_AAAAMMGG"}
file.saveAs       {"path": "<repo>/movies/parcheggi/output/parcheggi_AAAAMMGG.fcproj"}   # la cartella deve esistere
media_import      {"paths": ["<repo>/movies/parcheggi/input/…MP4", "<repo>/movies/parcheggi/<musica>"]}
file.newSequence  {"name": "Reel parcheggi", "width": 1080, "height": 1350, "fps": 30, "video": 2, "audio": 2}
timeline.place    {"item": <id video>, "track": "V1", "time": <ticks>, "sourceIn": {"seconds": 738.0},
                   "duration": {"seconds": 3.0}, "audio": false, "insert": false}
clip.fillFrame    {"clips": [<clip>]}            # imposta ancora al centro della sorgente e scala uniforme
effects.setParam  {"clip": <clip>, "effect": "motion", "param": "scale", "value": 75}
effects.setParam  {"clip": <clip>, "effect": "motion", "param": "position", "value": [x, 600]}
```

- Metti le clip una dopo l'altra su V1: il `time` di ognuna è la fine della precedente, **in
  tick** (un `{"seconds": …}` in `time` viene ignorato e la clip finisce a 0, sovrascrivendo la
  prima). `audio: false` serve a non portare in timeline l'audio della GoPro.
- **Inquadratura.** `clip.fillFrame` serve solo a centrare l'ancora (porta la scala a 93,75 %):
  subito dopo imposta `scale` 75 e `position` `[x, 600]` su **ogni** clip. A 75 % la sorgente è
  larga 1440 px sul fotogramma da 1080, quindi si può spostare di ±180 px:
  `x = clamp(540 + (960 − cx) × 0,75, 360, 720)`. Con `x` = 360 si vede la sorgente da 480 a
  1920 px; con 720, da 0 a 1440. Le auto parcheggiate a destra (`cx` ≈ 1300–1450) danno `x` = 360.
  Non uscire da 360–720, altrimenti compare il nero ai lati.
- Se il soggetto si sposta molto durante la clip, anima la posizione con
  `effects.setParam … "keyframe": true, "time": <ticks>` (sempre con y = 600).
- Se un episodio non si capisce a 75 %, puoi stringere quella clip fino a **80 %** con
  `position` `[x, 576]` (sorgente 1536×1152, da y 0 a 1152) e
  `x = clamp(540 + (960 − cx) × 0,8, 312, 768)`. Oltre no: il sottotitolo coprirebbe la scena.
- **Sottotitoli con l'indirizzo** (obbligatori, uno per clip, per tutta la durata della clip):
  ```text
  captions.newTrack {"format": "Subtitle", "name": "Indirizzi", "language": "it"}
  captions.setStyle {"track": "C1", "fontStyle": "SemiBold", "size": 46, "color": "#ffffff",
                     "background": false, "outline": 3, "outlineColor": "#000000",
                     "align": "center", "anchor": "bottom", "margin": 0.035}
  captions.add      {"track": "C1", "text": "Corso Buenos Aires 52, Milano", "seconds": <inizio clip>, "durationSeconds": <durata clip>}
  ```
  - Il testo è il campo `indirizzo` dell'episodio (passo 1d): via, civico e città.
  - Se supera **30 caratteri**, metti la città su una seconda riga al posto della virgola:
    `"Via Uberto Visconti di Modrone 2\nMilano"`. Due righe da 46 px stanno nella banda bassa,
    tre no: se la via da sola supera i 30 caratteri, abbassa la traccia a `size` 40
    (`captions.setStyle` vale per tutti i sottotitoli della traccia).
  - Se un episodio non ha indirizzo (`error` da `geolocate.py`), usa solo `via` e `citta` se ci
    sono; altrimenti niente sottotitolo per quella clip, e dillo all'utente. **Mai inventare
    indirizzi.**
  - Se l'indirizzo non torna con quello che si vede (passo 1d), correggi via `captions.setText`
    `{"caption": <id>, "text": …}` solo se sei sicuro della via, altrimenti segnalalo.
  - I sottotitoli vengono bruciati nel video all'export (`"burnCaptions": true`, passo 5).
- Controlla **ogni** clip con `render_frame` (a metà clip, `max_side` 540 basta; il preview mostra
  anche il sottotitolo): il soggetto dev'essere ben visibile e il testo tutto nella banda nera,
  senza toccare l'immagine. Per spostare il punto d'attacco senza toccare la timeline usa
  `timeline.slip {"clip": C, "deltaFrames": ±N}`; per togliere una clip e chiudere il buco,
  `edit.rippleDelete {"clips": [C]}`. Se togli o sposti clip, **riallinea i sottotitoli**
  (`captions.list`, poi `captions.setTimes` o `captions.delete` + `captions.add`), poi cancella la
  musica (`timeline.delete`) e rimettila con la nuova durata.
- Per sapere id e durate usa `project_inspect` e le risposte dei comandi. `sequence_inspect`
  restituisce tutti i parametri di ogni effetto: dopo la censura sono migliaia di righe.
- Transizioni: stacchi netti. Al massimo usa `sequence.applyVideoTransition`
  `{"clip": <ultima>, "effect": "dip_to_black", "frames": 15, "edge": "out", "align": "end"}`
  per la chiusura.
- Altri titoli o testi oltre agli indirizzi solo se l'utente li chiede: in quel caso
  `graphics.newText` su V2, nella banda in alto o sopra l'immagine, mai sopra il sottotitolo.
- Salva (`file.save`).

## 3. Censura delle targhe

Il progetto deve essere **salvato** (nessuna modifica in sospeso in FilmCraft). Poi:

```bash
$PY .claude/skills/montaggio-parcheggi/scripts/censor_plates.py detect \
    --project movies/parcheggi/output/parcheggi_AAAAMMGG.fcproj --sequence "Reel parcheggi" \
    --work <scratchpad>/lavoro/censura
```

Per un reel da 30 s ci vogliono circa **4 minuti** (misurati su un reel da 24 s con 8 clip: OpenVINO
qui non accelera, perché il modello delle targhe guadagna poco). Le impostazioni predefinite sono quelle
veloci:
- analizza un fotogramma ogni 2 (`--stride 2`) e interpola gli altri;
- cerca le targhe sul fotogramma intero e su due riquadri nella fascia bassa (`--tiles lower`),
  dove stanno le targhe vicine con la camera bassa;
- lavora su 3 clip in parallelo (`--jobs 3`).

Nella prova la versione accurata (`--stride 1 --tiles all`) ha impiegato 12 minuti invece di 2.
Nel video finale ha lasciato scoperte 2 targhe lontane invece di 3, tutte larghe meno di 50 px.

La cache dipende solo dal materiale: una clip si rianalizza se ne cambi file, punto d'attacco o
durata, oppure se la nomini con `--only`. Per rifare solo alcune clip in modo accurato:
`detect … --only 12,17 --stride 1 --tiles all`.

1. Guarda **tutti** i fogli in `<work>/sheets/`. Le zone censurate sono pixelate e numerate `#n`
   (n = indice della traccia nella clip).
   - **Falsi positivi** (cartelli, finestre): annotali come `CLIP:n`. Le scritte sui furgoni
     pixelate per errore non fanno danni: puoi lasciarle.
   - **Targhe leggibili non coperte**: rianalizza quella clip con
     `--only CLIP --stride 1 --tiles all`, eventualmente con `--conf 0.1`.
   - Censura anche altri identificativi ben leggibili, come i numeri delle licenze dei taxi.
2. Scrivi le maschere nel progetto:
   ```bash
   $PY …/censor_plates.py apply --project … --sequence "Reel parcheggi" --work <scratchpad>/lavoro/censura \
       --drop 12:3 --drop 15:0
   ```
   Lo script salva una copia del progetto nella cartella di lavoro (`<work>/…bak-…`) e sostituisce
   gli effetti mosaic creati da un eventuale `apply` precedente.
3. In FilmCraft: `file.open {"path": …}` per ricaricare il progetto (deve risultare
   `missingMedia: 0`). Poi `render_frame` su qualche istante con targhe vicine: devono essere
   illeggibili.

**Se in seguito cambi il montaggio** (tagli, sposti, aggiungi clip), salva e rifai `detect` e
`apply`: le maschere seguono il tempo sorgente, quindi una clip con `sourceIn` diverso va
ricalcolata.

## 4. Musica

- Scegli **una** musica tra quelle in `movies/parcheggi/`. Preferisci una che duri almeno quanto
  il reel e che non sia stata usata nell'ultimo export: puoi controllare con
  `grep -l <nome> movies/parcheggi/output/*.fcproj movies/parcheggi/output/*.filmcraft 2>/dev/null` (i progetti
  vecchi hanno ancora l'estensione `.filmcraft`). Se nessuna è abbastanza lunga, metti due
  brani in fila.
- `timeline.place {"item": <id musica>, "track": "A1", "time": 0, "duration": <durata sequenza in ticks>, "insert": false}`
- Dissolvenza finale: `sequence.applyAudioTransition {"clip": <clip musica>, "effect": "constant_power", "frames": 30, "edge": "out", "align": "end"}`
  (passa la clip esplicitamente, altrimenti il comando cerca un punto di montaggio sotto la
  testina).
- Non serve regolare il volume: la normalizzazione a −14 LUFS avviene nell'export.
- Salva.

## 5. Export per Instagram

```text
export.queue.add {
  "path": "<repo>/movies/parcheggi/output/parcheggi_AAAAMMGG.mp4",
  "sequences": [<id sequenza>], "start": true, "wait": true,
  "format": "h264", "bitrateMode": "vbr2Pass", "bitrateKbps": 16000, "maxBitrateKbps": 24000,
  "keyframeDistance": 30, "audioCodec": "aac", "burnCaptions": true,
  "settings": {"audio": {"bitrate_kbps": 320, "sample_rate": 48000},
               "effects": {"loudness": {"enabled": true, "target_lufs": -14, "true_peak_dbtp": -1}}}
}
```

Puoi provare le impostazioni prima con `export.resolve` (stessi parametri, senza `sequences`):
deve risultare `1080x1350, 30 fps, H.264 High, VBR 2 pass, AAC 320 kbps 48 kHz`. Le impostazioni
annidate vanno **dentro `"settings"`**: fuori da lì vengono ignorate senza errori. Senza
`"burnCaptions": true` i sottotitoli **non** finiscono nel video.

Non sovrascrivere export esistenti: se il nome è già preso, aggiungi `_2`, `_3`, …

Verifica il file:
```bash
ffprobe -v error -show_entries stream=codec_name,profile,width,height,r_frame_rate,pix_fmt,sample_rate:format=duration -of compact OUT.mp4
ffmpeg -hide_banner -i OUT.mp4 -af ebur128 -f null - 2>&1 | grep -A3 Summary   # I: ≈ -14 LUFS
ffmpeg -v error -ss <metà di una clip> -i OUT.mp4 -frames:v 1 <scratchpad>/lavoro/sub.png    # sottotitolo presente?
```
Deve risultare 1080×1350; guarda il fotogramma estratto: l'indirizzo dev'essere impresso nella
banda in basso.
**Verifica della censura sul video finale (obbligatoria):**
```bash
$PY .claude/skills/montaggio-parcheggi/scripts/verify_censor.py OUT.mp4 --out <scratchpad>/lavoro/verifica
```
Lo script cerca targhe ancora **nitide** in ogni fotogramma del video esportato: scarta quelle
pixelate misurando il dettaglio fine (un mosaico ha righe e colonne vicine identiche) e quelle
troppo piccole per essere lette. Ci vogliono circa 2 minuti per 24–30 s. Esce con codice 1 se trova
qualcosa e scrive `residui_NN.jpg`, un fotogramma per evento con la zona cerchiata in rosso.
- Guarda le immagini. Molti eventi sono scritte che il rilevatore scambia per targhe: i
  sottotitoli con l'indirizzo, numeri di telefono sui furgoni, targhette del concessionario, cartelli stradali, numeri dei camion.
  Ignorali.
- Per ogni **targa vera** rimasta scoperta: trova la clip che contiene quell'istante del reel,
  rianalizzala con `censor_plates.py detect --only CLIP --stride 1 --tiles all`, poi rifai
  `apply`, `file.open`, l'export e la verifica.
- Se resta ancora, aggiungi una maschera a mano sull'effetto mosaic della clip:
  `masks.add {"clip": C, "effect": "mosaic", "shape": "rectangle", "center": [x,y], "size": [w,h]}`
  (coordinate in pixel sorgente), poi
  `masks.track {"clip": C, "effect": "mosaic", "mask": N, "wait": true}`.

**CSV degli indirizzi e TXT delle coordinate.** Accanto all'export:
```bash
python3 .claude/skills/montaggio-parcheggi/scripts/make_csv.py <scratchpad>/lavoro/episodi.json \
    --out movies/parcheggi/output/parcheggi_AAAAMMGG_indirizzi.csv
```
Contiene una riga per clip nell'ordine del reel, con le colonne `n`, `inizio_reel`, `tipo`,
`descrizione`, `video`, `t_sorgente`, `indirizzo`, `lat`, `lon`, `maps`, `fonte`, `data_ora`
(UTC). Usa i campi `ordine` e `inizio_reel` di `episodi.json`. Serve per sapere dove e quando è
successo ogni episodio, ad esempio per una segnalazione.

Lo stesso comando scrive anche `movies/parcheggi/output/parcheggi_AAAAMMGG_coordinate.txt`: una
coppia `lat,lon` per riga (es. `45.4781,9.2104`), nell'ordine del reel. Gli episodi senza
coordinate vengono saltati e lo script li elenca: dillo all'utente. Per un altro percorso usa
`--coords`. Se correggi a mano un indirizzo o una posizione, aggiorna `episodi.json` e rigenera
entrambi i file.

## 6. Archiviare gli input

Solo dopo che l'export è verificato:

1. `mkdir -p movies/parcheggi/old-input` e sposta lì **solo i video usati nel reel**, insieme ai
   GPX che `geolocate.py` ha effettivamente usato per quei video. Usa `mv -n`, senza sovrascrivere
   mai. Se un file con lo stesso nome esiste già, fermati e chiedi all'utente. I GPX scartati
   perché di un altro capitolo restano in `input/`: dillo all'utente.
2. Ricollega il progetto ai file spostati:
   `media.autoRelink {"from": "<repo>/movies/parcheggi/input", "to": "<repo>/movies/parcheggi/old-input"}`,
   poi `file.save`, poi `file.open` per controllare che risulti `missingMedia: 0`.
3. I video in input che non hai usato restano in `input/`: dillo all'utente.

## Resoconto finale

Riporta all'utente:
- il percorso del `.mp4` e del `.fcproj`;
- la durata e il numero di clip, con un elenco breve degli episodi (tipo, minuto sorgente,
  indirizzo mostrato nel sottotitolo), il percorso del CSV degli indirizzi e del TXT delle
  coordinate (con gli episodi eventualmente senza coordinate); le clip rimaste senza sottotitolo e
  perché;
- la fonte delle posizioni (quale GPX, oppure il GPS del video) e i GPX scartati, con il motivo;
- la musica usata;
- il numero di targhe censurate, i falsi positivi scartati e l'esito di `verify_censor.py` (quanti
  eventi, quanti erano targhe vere e come le hai sistemate);
- i file spostati in `old-input/` e quelli rimasti in `input/`;
- tutto ciò che non hai potuto verificare, ad esempio clip che hai guardato solo a campione.
