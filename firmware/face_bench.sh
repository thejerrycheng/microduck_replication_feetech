#!/bin/bash
# How fast can the duck recognise faces by itself? Run on the computer that holds the pictures (firmware/faces/, from
# the studio's Faces window) and the two OpenCV models beside them:
#
#     firmware/face_bench.sh [ssh host]        # default: daisy
#
# It copies face_bench.py, the models (once, 39 MB) and the pictures to ~/microduck/facebench on the duck, gives the
# duck an OpenCV if it has none (a private copy in that folder, with pip: no root, nothing system-wide), runs the
# benchmark there and brings the numbers back to docs/face_bench_results.json. The pictures are deleted from the
# duck afterwards; the models and the OpenCV copy stay for the next run.
# Undo:  ssh daisy 'rm -rf ~/microduck/facebench'
# Leave the duck sitting or on its stand: the benchmark loads every processor core for about a minute.
set -euo pipefail
host=${1:-daisy}; cd "$(dirname "$0")/.."
F=firmware/faces
ls $F/face_detection_yunet*.onnx $F/face_recognition_sface*.onnx > /dev/null 2>&1 || { echo "the two model files are not in $F (see firmware/README.md)"; exit 1; }
ls $F/*/*.png > /dev/null 2>&1 || { echo "no pictures in $F/<name>/: collect some in the studio's Faces window first"; exit 1; }
S="ssh -o BatchMode=yes -o ConnectTimeout=8 $host"

have=$($S 'cd ~/microduck/facebench/faces 2>/dev/null && cat *.onnx 2>/dev/null | wc -c' || true)
skip=(); [ "${have:-0}" = "$(cat $F/*.onnx | wc -c | tr -d ' ')" ] && skip=(--exclude='*.onnx') || echo "sending the models (39 MB)…"
COPYFILE_DISABLE=1 tar czf - "${skip[@]}" -C firmware face_bench.py faces | $S 'mkdir -p ~/microduck/facebench && tar xzf - -C ~/microduck/facebench'

$S 'bash -s' <<'E'
set -e; cd ~/microduck/facebench
trap 'find faces -mindepth 1 -maxdepth 1 -type d -exec rm -rf {} +' EXIT          # the pictures do not stay on the duck
ok() { PYTHONPATH=lib python3 -c "import cv2; v = cv2.__version__.split('.'); assert (int(v[0]), int(v[1])) >= (4, 8), cv2.__version__; cv2.FaceDetectorYN; cv2.FaceRecognizerSF" 2>/dev/null; }
if ! ok; then
  echo "no usable OpenCV on the duck (4.8 or newer): installing a private copy in ~/microduck/facebench/lib …"
  python3 -m pip --version > /dev/null 2>&1 || { echo "the duck has no pip. On the duck:  sudo apt install python3-opencv   (or python3-pip), then run this again"; exit 1; }
  python3 -m pip install -q --no-deps --target lib opencv-python-headless 2>&1 | tail -3
  ok || { echo "OpenCV still cannot be loaded: $(PYTHONPATH=lib python3 -c 'import cv2' 2>&1 | tail -1)"; echo "On the duck:  sudo apt install python3-opencv   then run this again"; exit 1; }
fi
rm -f result.json
python3 -u face_bench.py --json result.json 2> err.log || { echo "the benchmark stopped:"; grep -v "WARN" err.log | tail -8; exit 1; }
E
$S 'cat ~/microduck/facebench/result.json' > docs/face_bench_results.json
echo; echo "numbers saved in docs/face_bench_results.json"
