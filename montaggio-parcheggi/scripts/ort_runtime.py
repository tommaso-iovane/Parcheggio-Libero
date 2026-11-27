"""Opzioni di onnxruntime comuni a tutti gli script: GPU Intel quando possibile, poi OpenVINO CPU,
poi il provider CPU standard.

- Modello dei veicoli (RF-DETR): sulla GPU integrata Intel, se OpenVINO la vede (servono i driver
  OpenCL, pacchetto intel-opencl-icd). In f16 è più veloce e lascia la CPU al modello delle targhe;
  i riquadri si spostano di pochi pixel rispetto alla CPU (su GH010131: stessi episodi, recall 11/11).
- Modello delle targhe (YOLOv9 end2end): sempre su CPU. Il plugin GPU di OpenVINO non riesce a
  compilarlo (errore di shape inference sul nodo /end2end/Unsqueeze, anche in FP32).
- Su CPU Intel l'execution provider OpenVINO (onnxruntime-openvino, installato da setup_venv.sh su
  Linux e Windows x86_64) è più veloce del provider CPU standard, a parità di rilevamenti. Su macOS
  quel pacchetto non esiste e si usa onnxruntime normale.

MONTAGGIO_ORT_DEVICE: "auto" (predefinito, come sopra), "CPU" (OpenVINO solo su CPU, risultati
identici al runtime standard), "off" (provider CPU standard).

Pochi thread per processo: su CPU ibride (pochi core P, molti core E) più di ~4 thread per
modello rallentano invece di accelerare; il parallelismo si ottiene con più processi.
"""
import os
import sys

DEFAULT_THREADS = 4


def _mode():
    return os.environ.get("MONTAGGIO_ORT_DEVICE", "auto").strip().lower()


def _openvino_devices():
    """Dispositivi OpenVINO disponibili (es. ['CPU', 'GPU']); lista vuota senza onnxruntime-openvino."""
    import onnxruntime as ort
    if "OpenVINOExecutionProvider" not in ort.get_available_providers():
        return []
    try:
        from onnxruntime.capi import _pybind_state
        return list(_pybind_state.get_available_openvino_device_ids())
    except Exception:
        return ["CPU"]


def threads_per_job(jobs):
    """Thread per processo quando si lavora con `jobs` processi paralleli (al massimo DEFAULT_THREADS)."""
    return max(1, min(DEFAULT_THREADS, (os.cpu_count() or 4) // max(1, jobs)))


def gpu_available():
    """True se il modello dei veicoli andrà sulla GPU."""
    return _mode() == "auto" and "GPU" in _openvino_devices()


def session(threads=DEFAULT_THREADS, gpu=False):
    """(sess_options, providers) da passare a open_image_models.create_detector.

    gpu=True solo per il modello dei veicoli: lo mette sulla GPU se gpu_available().
    threads=None, per un processo unico: OpenVINO CPU usa tutti i core da sé (gestisce bene le CPU
    ibride), il provider CPU standard resta a DEFAULT_THREADS."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads or DEFAULT_THREADS
    options.inter_op_num_threads = 1
    if _mode() == "off" or not _openvino_devices():
        return options, ["CPUExecutionProvider"]
    if gpu and gpu_available():
        return options, [("OpenVINOExecutionProvider", {"device_type": "GPU"}), "CPUExecutionProvider"]
    ov_options = {"device_type": "CPU"}
    if threads:
        ov_options["num_of_threads"] = str(threads)
    return options, [("OpenVINOExecutionProvider", ov_options), "CPUExecutionProvider"]


def create(model, conf_thresh, threads=DEFAULT_THREADS, gpu=False):
    """create_detector con le opzioni di session(); se la GPU fallisce, riprova su CPU."""
    from open_image_models import create_detector
    options, providers = session(threads, gpu)
    try:
        return create_detector(model, conf_thresh=conf_thresh, sess_options=options, providers=providers)
    except Exception as e:
        if not (gpu and gpu_available()):
            raise
        print(f"{model}: GPU non utilizzabile ({str(e)[-120:]}), uso la CPU", file=sys.stderr, flush=True)
        options, providers = session(threads, False)
        return create_detector(model, conf_thresh=conf_thresh, sess_options=options, providers=providers)


def describe(gpu=False):
    """Runtime in uso, per i messaggi a terminale."""
    _, providers = session(1, gpu)
    first = providers[0]
    name = f"OpenVINO {first[1]['device_type']}" if isinstance(first, tuple) else "onnxruntime CPU"
    if gpu:
        return f"veicoli: {name}, targhe: {describe(False)}"
    return name
