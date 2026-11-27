"""Interfaccia Tkinter: scegli un video, avvia il job, ricevi l'avviso a fine lavoro."""
import os
import queue
import shutil
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .pipeline import STEPS, Cancelled, Job, JobError
from .settings import (API_ANTHROPIC, API_OPENAI, AUDIO_EXT, DEFAULT_ENDPOINTS, DEFAULT_MODELS, LLM_API,
                       LLM_CLAUDE_CODE, MUSIC_DIR, Settings, videos_dir)

VIDEO_TYPES = [("Video", "*.mp4 *.MP4 *.mov *.MOV *.mkv *.avi"), ("Tutti i file", "*")]


class SettingsDialog(tk.Toplevel):
    def __init__(self, master, settings: Settings):
        super().__init__(master)
        self.title("Impostazioni")
        self.transient(master)
        self.resizable(False, False)
        self.settings = settings
        pad = {"padx": 8, "pady": 4}

        self.mode = tk.StringVar(value=settings.llm_mode)
        self.claude_model = tk.StringVar(value=settings.claude_model)
        self.api_format = tk.StringVar(value=settings.api_format)
        self.endpoint = tk.StringVar(value=settings.api_endpoint)
        self.api_key = tk.StringVar(value=settings.api_key)
        self.api_model = tk.StringVar(value=settings.api_model)
        self.music = tk.StringVar(value=settings.music)
        self.max_clips = tk.IntVar(value=settings.max_clips)

        llm_box = ttk.LabelFrame(self, text="LLM per validare i parcheggi")
        llm_box.grid(row=0, column=0, sticky="ew", **pad)
        ttk.Radiobutton(llm_box, text="Claude Code (comando `claude` già configurato)", value=LLM_CLAUDE_CODE,
                        variable=self.mode, command=self._sync).grid(row=0, column=0, columnspan=2, sticky="w", **pad)
        ttk.Label(llm_box, text="Modello (facoltativo):").grid(row=1, column=0, sticky="e", **pad)
        self.e_claude_model = ttk.Entry(llm_box, textvariable=self.claude_model, width=40)
        self.e_claude_model.grid(row=1, column=1, sticky="w", **pad)

        ttk.Radiobutton(llm_box, text="Provider esterno", value=LLM_API, variable=self.mode,
                        command=self._sync).grid(row=2, column=0, columnspan=2, sticky="w", **pad)
        ttk.Label(llm_box, text="Formato API:").grid(row=3, column=0, sticky="e", **pad)
        fmt = ttk.Frame(llm_box)
        fmt.grid(row=3, column=1, sticky="w", **pad)
        self.r_anth = ttk.Radiobutton(fmt, text="Anthropic", value=API_ANTHROPIC, variable=self.api_format,
                                      command=self._format_changed)
        self.r_oai = ttk.Radiobutton(fmt, text="Compatibile OpenAI", value=API_OPENAI, variable=self.api_format,
                                     command=self._format_changed)
        self.r_anth.pack(side="left")
        self.r_oai.pack(side="left", padx=8)
        ttk.Label(llm_box, text="Endpoint:").grid(row=4, column=0, sticky="e", **pad)
        self.e_endpoint = ttk.Entry(llm_box, textvariable=self.endpoint, width=40)
        self.e_endpoint.grid(row=4, column=1, sticky="w", **pad)
        ttk.Label(llm_box, text="API key:").grid(row=5, column=0, sticky="e", **pad)
        self.e_key = ttk.Entry(llm_box, textvariable=self.api_key, width=40, show="•")
        self.e_key.grid(row=5, column=1, sticky="w", **pad)
        ttk.Label(llm_box, text="Modello (con visione):").grid(row=6, column=0, sticky="e", **pad)
        self.e_model = ttk.Entry(llm_box, textvariable=self.api_model, width=40)
        self.e_model.grid(row=6, column=1, sticky="w", **pad)

        mont = ttk.LabelFrame(self, text="Montaggio")
        mont.grid(row=1, column=0, sticky="ew", **pad)
        ttk.Label(mont, text="Musica:").grid(row=0, column=0, sticky="e", **pad)
        ttk.Entry(mont, textvariable=self.music, width=32).grid(row=0, column=1, sticky="w", **pad)
        ttk.Button(mont, text="Sfoglia…", command=self._pick_music).grid(row=0, column=2, **pad)
        ttk.Label(mont, text="(vuoto = brano in assets/music)", foreground="gray").grid(row=1, column=1, sticky="w", padx=8)
        ttk.Label(mont, text="Clip massime:").grid(row=2, column=0, sticky="e", **pad)
        ttk.Spinbox(mont, from_=1, to=30, textvariable=self.max_clips, width=5).grid(row=2, column=1, sticky="w", **pad)

        btns = ttk.Frame(self)
        btns.grid(row=2, column=0, sticky="e", **pad)
        ttk.Button(btns, text="Annulla", command=self.destroy).pack(side="right", padx=4)
        ttk.Button(btns, text="Salva", command=self._save).pack(side="right", padx=4)
        self._sync()
        self.grab_set()

    def _sync(self):
        api = self.mode.get() == LLM_API
        for w in (self.r_anth, self.r_oai, self.e_endpoint, self.e_key, self.e_model):
            w.configure(state="normal" if api else "disabled")
        self.e_claude_model.configure(state="disabled" if api else "normal")

    def _format_changed(self):
        fmt = self.api_format.get()
        if self.endpoint.get().strip() in DEFAULT_ENDPOINTS.values() or not self.endpoint.get().strip():
            self.endpoint.set(DEFAULT_ENDPOINTS[fmt])
        if self.api_model.get().strip() in DEFAULT_MODELS.values():
            self.api_model.set(DEFAULT_MODELS[fmt])

    def _pick_music(self):
        p = filedialog.askopenfilename(parent=self, title="Scegli la musica", initialdir=MUSIC_DIR,
                                       filetypes=[("Audio", " ".join("*" + e for e in AUDIO_EXT)), ("Tutti", "*")])
        if p:
            self.music.set(p)

    def _save(self):
        s = self.settings
        if self.mode.get() == LLM_API:
            if not self.endpoint.get().strip() or not self.api_model.get().strip():
                messagebox.showerror("Impostazioni", "Per un provider esterno servono endpoint e modello.", parent=self)
                return
            if self.api_format.get() == API_ANTHROPIC and not self.api_key.get().strip():
                messagebox.showerror("Impostazioni", "Serve la API key.", parent=self)
                return
        s.llm_mode, s.claude_model = self.mode.get(), self.claude_model.get().strip()
        s.api_format, s.api_endpoint = self.api_format.get(), self.endpoint.get().strip()
        s.api_key, s.api_model = self.api_key.get().strip(), self.api_model.get().strip()
        s.music = self.music.get().strip()
        try:
            s.max_clips = max(1, int(self.max_clips.get()))
        except (tk.TclError, ValueError):
            s.max_clips = 12
        s.save()
        self.destroy()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Parcheggio libero – montaggio parcheggi irregolari")
        self.geometry("820x560")
        self.minsize(640, 420)
        self.settings = Settings.load()
        self.video = tk.StringVar()
        self.status = tk.StringVar(value="Scegli un video per iniziare.")
        self.events = queue.Queue()
        self.job = None
        self.result = None

        top = ttk.Frame(self, padding=10)
        top.pack(fill="x")
        ttk.Button(top, text="Scegli video…", command=self.pick_video).pack(side="left")
        ttk.Label(top, textvariable=self.video, width=60).pack(side="left", padx=8, fill="x", expand=True)
        ttk.Button(top, text="Impostazioni", command=lambda: SettingsDialog(self, self.settings)).pack(side="right")

        act = ttk.Frame(self, padding=(10, 0))
        act.pack(fill="x")
        self.btn_start = ttk.Button(act, text="▶ Avvia", command=self.start, state="disabled")
        self.btn_start.pack(side="left")
        self.btn_cancel = ttk.Button(act, text="Annulla", command=self.cancel, state="disabled")
        self.btn_cancel.pack(side="left", padx=6)
        self.btn_open = ttk.Button(act, text="Apri cartella Video", command=self.open_output)
        self.btn_open.pack(side="right")

        prog = ttk.Frame(self, padding=10)
        prog.pack(fill="x")
        self.bar = ttk.Progressbar(prog, maximum=len(STEPS), mode="determinate")
        self.bar.pack(fill="x")
        ttk.Label(prog, textvariable=self.status).pack(anchor="w", pady=(4, 0))

        logf = ttk.Frame(self, padding=(10, 0, 10, 10))
        logf.pack(fill="both", expand=True)
        self.text = tk.Text(logf, height=16, wrap="word", state="disabled", font=("monospace", 9))
        sb = ttk.Scrollbar(logf, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(fill="both", expand=True)

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.poll)

    # ------------------------------------------------------------ azioni

    def pick_video(self):
        p = filedialog.askopenfilename(title="Scegli il video", initialdir=videos_dir(), filetypes=VIDEO_TYPES)
        if p:
            self.video.set(p)
            self.btn_start.configure(state="normal")
            self.status.set("Pronto: premi Avvia.")

    def start(self):
        if not self.video.get() or self.job:
            return
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")
        self.bar.configure(value=0)
        self.btn_start.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.job = Job(self.video.get(), Settings.load(),
                       log=lambda m: self.events.put(("log", m)),
                       progress=lambda i, n, t: self.events.put(("progress", (i, t))))
        threading.Thread(target=self._worker, args=(self.job,), daemon=True).start()

    def _worker(self, job):
        try:
            self.events.put(("done", job.run()))
        except Cancelled:
            self.events.put(("cancelled", None))
        except JobError as e:
            self.events.put(("error", str(e)))
        except Exception as e:  # errori imprevisti: mostrali invece di bloccare l'interfaccia
            import traceback
            self.events.put(("log", traceback.format_exc()))
            self.events.put(("error", f"{type(e).__name__}: {e}"))

    def cancel(self):
        if self.job:
            self.status.set("Annullamento in corso…")
            self.job.cancel()

    def open_output(self):
        target = os.path.dirname(self.result["output"]) if self.result else videos_dir()
        opener = shutil.which("xdg-open") or shutil.which("open")
        if opener:
            subprocess.Popen([opener, target])
        elif hasattr(os, "startfile"):
            os.startfile(target)

    def on_close(self):
        if self.job and not messagebox.askyesno("Esci", "C'è un lavoro in corso. Interromperlo e uscire?"):
            return
        if self.job:
            self.job.cancel()
        self.destroy()

    # ------------------------------------------------------------ eventi dal thread

    def poll(self):
        try:
            while True:
                kind, data = self.events.get_nowait()
                getattr(self, "on_" + kind)(data)
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def on_log(self, msg):
        self.text.configure(state="normal")
        self.text.insert("end", msg + "\n")
        self.text.see("end")
        self.text.configure(state="disabled")

    def on_progress(self, data):
        i, text = data
        self.bar.configure(value=i)
        self.status.set(f"{i + 1}/{len(STEPS)} · {text}")

    def _finish(self):
        self.job = None
        self.btn_start.configure(state="normal")
        self.btn_cancel.configure(state="disabled")

    def on_done(self, r):
        self._finish()
        self.result = r
        self.bar.configure(value=len(STEPS))
        self.status.set("Fatto!")
        msg = (f"Montaggio pronto: {r['clips']} clip, {r['duration']:.0f} s\n"
               f"(candidati {r['candidates']}, confermati dall'LLM {r['validated']}).\n\n"
               f"Video: {r['output']}\nIndirizzi: {r['csv']}\n\n"
               f"Targhe censurate: {r['plates']}.")
        if r["residual"]:
            msg += "\nATTENZIONE: la verifica ha trovato possibili targhe ancora leggibili, controlla il video."
        self.on_log("\n" + msg)
        notify("Montaggio parcheggi pronto", os.path.basename(r["output"]))
        self.bell()
        messagebox.showinfo("Lavoro finito", msg)

    def on_error(self, msg):
        self._finish()
        self.status.set("Errore.")
        self.on_log("\nERRORE: " + msg)
        notify("Montaggio parcheggi: errore", msg[:200])
        messagebox.showerror("Errore", msg)

    def on_cancelled(self, _):
        self._finish()
        self.status.set("Annullato.")
        self.on_log("\nLavoro annullato.")


def notify(title, body):
    """Notifica di sistema, se disponibile (in più alla finestra di dialogo)."""
    if shutil.which("notify-send"):
        subprocess.Popen(["notify-send", "-a", "Parcheggio libero", title, body])


def main():
    App().mainloop()
