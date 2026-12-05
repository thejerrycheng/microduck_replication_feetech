#!/bin/bash
# Give the duck its wake word. Run on the computer, once per duck:
#
#     firmware/voice_setup.sh [ssh host]        # default: daisy
#
# It downloads the keyword-spotting model (k2-fsa's sherpa-onnx English zipformer, 3.3 M parameters, Apache-2.0;
# 17 MB, kept in firmware/voice/, not in git), sends the duck the four files it uses (5 MB) and installs the engine
# there with pip in a folder of its own, ~/microduck/voice/lib (about 50 MB; no root, nothing system-wide). Then it
# checks on the duck that the engine starts and how much of a processor core listening takes.
# Afterwards: the studio's Mic window, "Wake word". The phrase is "Hey Daisy"; another one goes, in the model's word
# pieces, in ~/microduck/voice/keywords.txt on the duck (see duck_ears.py).
# Undo:  ssh daisy 'rm -rf ~/microduck/voice'
set -euo pipefail
host=${1:-daisy}; cd "$(dirname "$0")"
M=sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01
mkdir -p voice
if [ ! -f voice/$M/tokens.txt ]; then
  echo "downloading the wake word model (17 MB)…"
  curl -fL --progress-bar -o voice/kws.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/$M.tar.bz2
  tar xjf voice/kws.tar.bz2 -C voice && rm voice/kws.tar.bz2
fi
S="ssh -o BatchMode=yes -o ConnectTimeout=8 $host"
COPYFILE_DISABLE=1 tar czf - -C voice/$M tokens.txt $(cd voice/$M && ls *.int8.onnx) -C "$PWD" duck_ears.py | $S 'mkdir -p ~/microduck/voice && tar xzf - -C ~/microduck/voice'

$S 'bash -s' <<'E'
set -e; cd ~/microduck/voice
ok() { PYTHONPATH=lib python3 -c "import sherpa_onnx" 2>/dev/null; }
if ! ok; then
  echo "installing the wake word engine in ~/microduck/voice/lib …"
  python3 -m pip --version > /dev/null 2>&1 || { echo "the duck has no pip. On the duck:  sudo apt install python3-pip   then run this again"; exit 1; }
  python3 -m pip install -q --target lib sherpa-onnx 2>&1 | grep -v "numpy" | tail -3
  rm -rf lib/numpy lib/numpy-* lib/numpy.libs          # the duck's own numpy is the one in use
  ok || { echo "the engine cannot be loaded: $(PYTHONPATH=lib python3 -c 'import sherpa_onnx' 2>&1 | tail -1)"; exit 1; }
fi
# ten seconds of quiet through the ears, as fast as they go: that time over ten seconds is the share of one core
python3 - <<'P'
import json, subprocess, sys, time
raw = bytes(48000 * 8 * 10)
t0 = time.perf_counter()
out = subprocess.run([sys.executable, "-u", "duck_ears.py", "--stdin"], input=raw, capture_output=True, timeout=120, env=dict(__import__("os").environ, DUCK_EARS_ON="1"))
dt = time.perf_counter() - t0
lines = out.stdout.splitlines()
hear = json.loads(lines[-1])["hear"] if lines else dict(ok=False, note=out.stderr.decode()[-300:])
print(f'wake word: {"ready, listening for \"" + hear["phrase"] + "\"" if hear["ok"] else "NOT ready: " + hear["note"]}')
if hear["ok"]:
    print(f"listening takes about {10 * dt:.0f} % of one processor core ({dt:.1f} s for 10 s of sound, start-up included)")
P
rm -f duck_ears.py
E
echo "next: start the studio, open the Mic window, press \"Wake word\", and say \"Hey Daisy\" to the duck"
