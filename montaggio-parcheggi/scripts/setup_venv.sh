#!/usr/bin/env bash
# Crea (una volta sola) l'ambiente Python con i rilevatori ONNX e stampa il percorso dell'interprete.
# Python 3.12 perché onnxruntime non pubblica ancora pacchetti per le versioni più nuove.
# Su Linux e Windows x86_64 installa onnxruntime-openvino (circa 2,4 volte più veloce su CPU Intel,
# stessi rilevamenti); altrove, e se quel pacchetto non si installa, onnxruntime standard.
# Un ambiente creato prima con onnxruntime standard viene convertito a OpenVINO.
set -euo pipefail
VENV="${MONTAGGIO_VENV:-${XDG_CACHE_HOME:-$HOME/.cache}/montaggio-parcheggi/venv}"
# Linux/macOS: venv/bin/python; Windows (Git Bash): venv/Scripts/python.exe
py() { if [ -x "$VENV/Scripts/python.exe" ]; then echo "$VENV/Scripts/python.exe"; else echo "$VENV/bin/python"; fi; }

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64|MINGW*-x86_64|MSYS*-x86_64|CYGWIN*-x86_64) WANT_OPENVINO=1 ;;
  *) WANT_OPENVINO=0 ;;
esac
IMPORTS="import cv2, numpy, onnxruntime, open_image_models"
OPENVINO_CHECK="import onnxruntime as o; assert 'OpenVINOExecutionProvider' in o.get_available_providers()"

ready() {
  [ -x "$(py)" ] && "$(py)" -c "$IMPORTS" 2>/dev/null || return 1
  [ "$WANT_OPENVINO" = 0 ] || [ -e "$VENV/.no-openvino" ] || "$(py)" -c "$OPENVINO_CHECK" 2>/dev/null
}
if ready; then
  py
  exit 0
fi

command -v uv >/dev/null || { echo "serve uv (https://docs.astral.sh/uv/)" >&2; exit 1; }
mkdir -p "$(dirname "$VENV")"
[ -x "$(py)" ] || uv venv -q -p 3.12 "$VENV"   # un venv esistente viene solo completato
export VIRTUAL_ENV="$VENV"
if [ "$WANT_OPENVINO" = 1 ]; then
  # onnxruntime e onnxruntime-openvino forniscono lo stesso modulo: mai tutti e due insieme
  uv pip uninstall -q onnxruntime 2>/dev/null || true
  if ! uv pip install -q "open-image-models[onnx-openvino]"; then
    echo "onnxruntime-openvino non installabile: uso onnxruntime standard (più lento)" >&2
    uv pip install -q "open-image-models[onnx]"
    touch "$VENV/.no-openvino"
  fi
else
  uv pip install -q "open-image-models[onnx]"
fi
"$(py)" -c "$IMPORTS; import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())" >&2
py
