# Parcheggio libero

App desktop (Tkinter) che, da un video GoPro girato in bici, crea in automatico un reel 4:5 con i
parcheggi irregolari (ciclabile, marciapiede, attraversamenti). Usabile anche come skill per LLM, basta copiare ./montaggio-parcheggi dentro la cartella .skills.

Compatibile con claude code o un provider openai compatibile. 

## Requisiti
- [uv](https://docs.astral.sh/uv/)
- [ffmpeg](https://www.ffmpeg.org/)

## Setup
```
uv venv
source .venv/bin/activate
uv sync
```

## Avvio

```bash
uv run parcheggio-libero      # oppure: uv run python main.py
```

Servono `ffmpeg`/`ffprobe` e `uv` nel PATH. Al primo avvio di un job la skill crea il suo ambiente
in `~/.cache/montaggio-parcheggi/venv` e scarica i modelli ONNX (~140 MB).

## Cosa fa il job

1. **Candidati**: `find_parking.py detect` + `analyze` (veicoli e targhe, velocità GPS della GoPro).
2. **Validazione LLM**: per ogni candidato una griglia di 4 fotogrammi (2,4 s, 1,2 s, 0,4 s prima
   del passaggio e il passaggio, col veicolo riquadrato) va all'LLM, con i criteri della skill.
   Le risposte sono in cache: rilanciare lo stesso video non le richiede di nuovo.
3. **Indirizzi**: `geolocate.py` (GPX accanto al video o GPS interno della GoPro → Nominatim /
   OpenStreetMap; si inviano solo le coordinate).
4. **Selezione**: al massimo 2 clip per via e `Clip massime` in totale, prima la più eclatante e poi
   in ordine cronologico. Ogni clip va da 2,5 s prima a 0,5 s dopo il passaggio.
5. **Censura targhe** (sempre attiva): modello targhe della skill su ogni clip, tracce interpolate e
   mosaico.
6. **Montaggio** con ffmpeg: 1080×1350, sorgente al 75 % inquadrata sul veicolo, indirizzo nella
   banda nera in basso, dissolvenza finale, musica in loop normalizzata a −14 LUFS.
7. **Export** nella cartella Video dell'utente (`parcheggi_AAAAMMGG_HHMM.mp4`) con accanto un CSV
   degli indirizzi.
8. **Verifica**: `verify_censor.py` cerca targhe ancora leggibili nel video finale.
9. **Avviso**: finestra di dialogo e notifica di sistema (`notify-send`).

## Impostazioni

Pulsante *Impostazioni* (salvate in `~/.config/parcheggio-libero/settings.json`, permessi 600):

- **Claude Code**: usa il comando `claude` già autenticato (`claude -p`, solo lo strumento Read).
  Modello facoltativo (es. `sonnet`).
- **Provider esterno**: formato *Anthropic* (SDK ufficiale, modello predefinito `claude-opus-5-5`)
  oppure *Compatibile OpenAI* (`/chat/completions`: OpenAI, OpenRouter, Ollama, vLLM…), con
  endpoint, API key e un modello che accetti immagini.
- **Musica**: vuoto = il brano in `assets/music/`.
- **Clip massime** nel reel.

I file di lavoro (rilevamenti, immagini dei candidati, clip intermedie) stanno in
`~/.cache/parcheggio-libero/jobs/`; il rilevamento riprende da dove si era fermato.
