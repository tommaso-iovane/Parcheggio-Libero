"""Impostazioni dell'app, salvate in ~/.config/parcheggio-libero/settings.json."""
import json
import os
from dataclasses import asdict, dataclass, fields

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILL_SCRIPTS = os.path.join(PROJECT_DIR, "montaggio-parcheggi", "scripts")
MUSIC_DIR = os.path.join(PROJECT_DIR, "assets", "music")
CONFIG_PATH = os.path.join(os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config")),
                           "parcheggio-libero", "settings.json")

AUDIO_EXT = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".aiff")

LLM_CLAUDE_CODE = "claude_code"
LLM_API = "api"
API_ANTHROPIC = "anthropic"
API_OPENAI = "openai"

DEFAULT_ENDPOINTS = {API_ANTHROPIC: "https://api.anthropic.com", API_OPENAI: "https://api.openai.com/v1"}
DEFAULT_MODELS = {API_ANTHROPIC: "claude-opus-5-5", API_OPENAI: ""}


@dataclass
class Settings:
    llm_mode: str = LLM_CLAUDE_CODE      # "claude_code" | "api"
    claude_model: str = ""               # modello per Claude Code (vuoto = predefinito di Claude Code)
    api_format: str = API_ANTHROPIC      # "anthropic" | "openai" (endpoint compatibile OpenAI)
    api_endpoint: str = DEFAULT_ENDPOINTS[API_ANTHROPIC]
    api_key: str = ""
    api_model: str = DEFAULT_MODELS[API_ANTHROPIC]
    music: str = ""                      # vuoto = primo brano in assets/music
    max_clips: int = 12

    @classmethod
    def load(cls):
        try:
            with open(CONFIG_PATH) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return cls()
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def save(self):
        os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
        # il file contiene la API key: leggibile solo dall'utente
        fd = os.open(CONFIG_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(asdict(self), f, indent=1)

    def music_path(self):
        if self.music and os.path.isfile(self.music):
            return self.music
        try:
            tracks = sorted(f for f in os.listdir(MUSIC_DIR) if f.lower().endswith(AUDIO_EXT))
        except OSError:
            tracks = []
        return os.path.join(MUSIC_DIR, tracks[0]) if tracks else None


def videos_dir():
    """Cartella Video dell'utente (XDG su Linux, ~/Videos o ~/Movies altrove)."""
    import shutil
    import subprocess
    if shutil.which("xdg-user-dir"):
        try:
            out = subprocess.run(["xdg-user-dir", "VIDEOS"], capture_output=True, text=True, timeout=5).stdout.strip()
            if out and out != os.path.expanduser("~"):
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    for name in ("Videos", "Movies", "Video"):
        p = os.path.expanduser(f"~/{name}")
        if os.path.isdir(p):
            return p
    return os.path.expanduser("~/Videos")
