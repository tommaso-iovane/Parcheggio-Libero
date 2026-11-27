"""Validazione dei candidati con un LLM multimodale: Claude Code (CLI `claude`) o un provider esterno."""
import base64
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request

from .settings import API_ANTHROPIC, LLM_CLAUDE_CODE, Settings

PROMPT = """Sei un esperto di codice della strada italiano. L'immagine viene dalla videocamera frontale
di una bicicletta (GoPro) ed è una griglia 2x2 di fotogrammi in ordine di tempo: in alto a sinistra
circa 2,4 s prima che la bici passi accanto al veicolo, in alto a destra 1,2 s prima, in basso a
sinistra 0,4 s prima, in basso a destra l'istante del passaggio, con il veicolo candidato riquadrato
in giallo. Un algoritmo geometrico ha segnalato il veicolo come possibile parcheggio irregolare.
Dati dell'algoritmo: {hint}.

Decidi se è DAVVERO un veicolo fermo in sosta irregolare. È VALIDO se il veicolo è fermo e occupa:
- la corsia/pista ciclabile (strisce gialle o bianche, simbolo della bici, asfalto rosso, cordolo);
- oppure il marciapiede, un attraversamento pedonale o ciclabile, uno scivolo, le strisce gialle di
  una fermata;
- oppure costringe la bici a scartarlo.
Valgono anche furgoni e camion che scaricano in ciclabile e auto ferme in ciclabile con le quattro
frecce o con il conducente accanto.

NON è valido se:
- è parcheggiato regolarmente negli stalli o lungo il marciapiede, fuori dalla ciclabile;
- è in coda al semaforo o nel traffico, oppure è in movimento (attraversa, arriva contromano, svolta);
- è un mezzo pubblico (autobus, tram) o delle forze dell'ordine;
- è lontano, coperto o poco visibile.
Regola chiave: nel primo fotogramma guarda da che parte della striscia che separa la ciclabile dalla
corsia delle auto sta il veicolo. Se sta dal lato delle auto NON è un parcheggio in ciclabile, anche
se la bici gli passa vicino. Nel dubbio, rispondi non valido.

Rispondi SOLO con un oggetto JSON, senza altro testo:
{{"valido": true|false, "voto": 1-5, "descrizione": "max 8 parole, es. Auto in ciclabile", "motivo": "una frase"}}
"voto" indica quanto l'infrazione è chiara ed eclatante a colpo d'occhio (5 = evidentissima)."""


class LLMError(RuntimeError):
    pass


def _parse(text):
    # i modelli "reasoning" (Qwen3, DeepSeek…) possono premettere il ragionamento tra <think> … </think>
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    data = None
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text))):  # l'ultimo oggetto JSON con "valido"
        try:
            cand = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(cand, dict) and "valido" in cand:
            data = cand
            break
    if data is None:
        raise LLMError(f"risposta senza JSON valido: {text.strip()[:200]!r}")
    return {"valido": bool(data.get("valido")),
            "voto": max(1, min(5, int(data.get("voto") or 1))),
            "descrizione": str(data.get("descrizione") or "Parcheggio irregolare").strip(),
            "motivo": str(data.get("motivo") or "").strip()}


def validate(settings: Settings, image_path, hint):
    prompt = PROMPT.format(hint=hint)
    if settings.llm_mode == LLM_CLAUDE_CODE:
        return _claude_code(settings, image_path, prompt)
    if settings.api_format == API_ANTHROPIC:
        return _anthropic(settings, image_path, prompt)
    return _openai(settings, image_path, prompt)


# ---------------------------------------------------------------- Claude Code

def check_claude_code():
    if not shutil.which("claude"):
        raise LLMError("comando `claude` non trovato: installa Claude Code o scegli un provider esterno")


def _claude_code(settings, image_path, prompt):
    check_claude_code()
    folder = os.path.dirname(os.path.abspath(image_path))
    full = (f"{prompt}\n\nL'immagine da valutare è il file {os.path.abspath(image_path)}: "
            "aprila con lo strumento Read, poi rispondi solo con il JSON.")
    cmd = ["claude", "-p", full, "--output-format", "json", "--allowedTools", "Read", "--add-dir", folder]
    if settings.claude_model.strip():
        cmd += ["--model", settings.claude_model.strip()]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=folder,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise LLMError("Claude Code non ha risposto entro 10 minuti")
    if r.returncode != 0 and not r.stdout.strip():
        raise LLMError(f"Claude Code è uscito con {r.returncode}: {r.stderr.strip()[-300:]}")
    try:
        out = json.loads(r.stdout)
    except ValueError:
        return _parse(r.stdout)
    if out.get("is_error"):
        raise LLMError(f"Claude Code: {str(out.get('result'))[:300]}")
    return _parse(out.get("result", ""))


# ---------------------------------------------------------------- provider esterni

def _image_b64(path):
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("ascii")


def _anthropic(settings, image_path, prompt):
    try:
        import anthropic
    except ImportError:
        raise LLMError("manca il pacchetto `anthropic` (uv sync)")
    if not settings.api_key:
        raise LLMError("API key mancante nelle impostazioni")
    endpoint = settings.api_endpoint.strip().rstrip("/") or None
    client = anthropic.Anthropic(api_key=settings.api_key, base_url=endpoint, max_retries=3)
    extra = {}
    official = endpoint is None or "api.anthropic.com" in endpoint
    if official and settings.api_model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"):
        # se il modello rifiuta per i classificatori di sicurezza, l'API riprova da sola su un altro modello
        extra = {"extra_headers": {"anthropic-beta": "server-side-fallback-2026-07-01"},
                 "extra_body": {"fallbacks": "default"}}
    try:
        msg = client.messages.create(
            model=settings.api_model or "claude-opus-5-5",
            max_tokens=4000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": _image_b64(image_path)}},
                {"type": "text", "text": prompt},
            ]}],
            **extra,
        )
    except anthropic.AuthenticationError:
        raise LLMError("API key non valida")
    except anthropic.NotFoundError:
        raise LLMError(f"modello o endpoint non trovato ({settings.api_model}, {endpoint})")
    except anthropic.RateLimitError:
        raise LLMError("limite di richieste superato, riprova più tardi")
    except anthropic.APIStatusError as e:
        raise LLMError(f"errore API {e.status_code}: {e.message}")
    except anthropic.APIConnectionError as e:
        raise LLMError(f"connessione fallita: {e}")
    if msg.stop_reason == "refusal":
        raise LLMError("il modello ha rifiutato la richiesta")
    return _parse("".join(b.text for b in msg.content if b.type == "text"))


def _openai(settings, image_path, prompt):
    """Endpoint compatibile con le Chat Completions di OpenAI (OpenAI, OpenRouter, Ollama, vLLM, …)."""
    url = settings.api_endpoint.strip().rstrip("/")
    if not url:
        raise LLMError("endpoint mancante nelle impostazioni")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    body = {"model": settings.api_model, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _image_b64(image_path)}},
    ]}]}
    headers = {"Content-Type": "application/json"}
    if settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        raise LLMError(f"errore API {e.code}: {e.read().decode(errors='replace')[:300]}")
    except (urllib.error.URLError, OSError) as e:
        raise LLMError(f"connessione fallita: {e}")
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LLMError(f"risposta inattesa: {str(data)[:300]}")
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return _parse(content)
