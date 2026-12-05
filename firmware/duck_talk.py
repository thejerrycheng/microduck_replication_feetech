"""The duck's speaking voice: text to speech, shaped. Runs on the computer, not on the duck.

    python firmware/duck_talk.py "Hello, I am Daisy." out.wav [--voice amy --pitch 1.45 --rasp 0.5 --nasal 0.3 --quack 0.35]
    python firmware/duck_talk.py "Good evening. All systems are ready." out.wav --voice alan --pitch 1 --rasp 0 --nasal 0 --sheen 0.4

An ordinary synthetic voice (Piper, a neural text-to-speech that runs on the processor; `voice`: alan, a British
man, or amy, an American woman) is shaped by:

  sheen   the polish of a calm machine assistant: the voice faintly doubled a few milliseconds later, a small bright
          room around it, a little more presence. Off in the default voice; the assistant voice uses 0.4

  pitch   the recording is played `pitch` times faster, which raises the voice and shrinks the mouth it seems to
          come from (the speech is first made that much slower, so the words keep their pace)
  rasp    the loudness is chopped about 70 times a second, unevenly: the buzz of a quack under every word
  nasal   the band a quack is loudest in (around 1.7 kHz) is raised and the low end removed: a voice through a beak
  quack   how often a real quack, the duck's own (duck_voice.py), is put before or after a sentence: 0 never, 1 always

It is an invented voice built from these steps on a stock synthetic voice. It is not made from, and does not imitate,
any recording of a film or cartoon character or of an actor: "a calm British assistant" is a manner, the voice is Piper's.

`render` gives the parts in order: speech as 48 kHz samples, and where the quacks go. The studio (`Studio.talk`)
sends them to the duck, which plays its own quacks in between (`POST /speak`), or plays them on this computer.

Needs numpy, scipy and `piper-tts` (pip; GPL-3.0, used as it is) in the Python that runs the studio, and a Piper
voice in firmware/voice/ (fetched on first use, 64 MB each, from the sherpa-onnx model releases).
"""
import argparse, glob, json, os, random, re, sys, tarfile, urllib.request, wave
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VOICE_DIR = HERE / "voice"
VOICES = dict(alan="vits-piper-en_GB-alan-medium", amy="vits-piper-en_US-amy-medium")       # a British man, an American woman
URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{}.tar.bz2"
SR = 48000
# The default is Daisy, the duck voice: amy played higher, with the buzz of a quack and a little beak. The calm
# assistant tried in between is voice alan, pitch 1.0, rasp 0, nasal 0, sheen 0.4, quack 0.15, speed 0.95.
DEFAULT = dict(voice="amy", pitch=1.45, rasp=0.5, nasal=0.3, sheen=0.0, quack=0.35, speed=1.0)
LIMITS = dict(pitch=(0.8, 2.0), rasp=(0.0, 1.0), nasal=(0.0, 1.0), sheen=(0.0, 1.0), quack=(0.0, 1.0), speed=(0.6, 1.6))
RASP_HZ, NASAL_HZ, LOW_CUT = 70.0, 1700.0, 350.0
_voice = {}


def settings(given=None):
    """The voice and the six numbers, each inside its limits; what is not given comes from voice/talk.json (the last
    ones used in the studio) or DEFAULT."""
    try:
        saved = json.loads((VOICE_DIR / "talk.json").read_text())
    except (OSError, ValueError):
        saved = {}
    out = {}
    for k, (lo, hi) in LIMITS.items():
        v = (given or {}).get(k, saved.get(k, DEFAULT[k]))
        out[k] = round(min(hi, max(lo, float(v))), 3)
    name = (given or {}).get("voice", saved.get("voice", DEFAULT["voice"]))
    out["voice"] = name if name in VOICES else DEFAULT["voice"]
    return out


def voice(name):
    """A Piper voice, loaded once; downloaded the first time (64 MB)."""
    if name not in _voice:
        try:
            from piper_tts import PiperVoice
        except ImportError:
            try:
                from piper import PiperVoice
            except ImportError:
                raise ValueError(f"the duck's voice needs piper-tts: {sys.executable} -m pip install piper-tts") from None
        model = sorted(glob.glob(str(VOICE_DIR / VOICES[name] / "*.onnx")))
        if not model:
            VOICE_DIR.mkdir(exist_ok=True)
            print(f"voice: downloading {VOICES[name]} (64 MB) …", flush=True)
            part = VOICE_DIR / "voice.tar.bz2"
            urllib.request.urlretrieve(URL.format(VOICES[name]), part)
            with tarfile.open(part) as t:
                t.extractall(VOICE_DIR, filter="data") if sys.version_info >= (3, 12) else t.extractall(VOICE_DIR)
            part.unlink()
            model = sorted(glob.glob(str(VOICE_DIR / VOICES[name] / "*.onnx")))
        _voice[name] = PiperVoice.load(model[0])
    return _voice[name]


def plain(text, slow=1.0, name="alan"):
    """(samples -1..1, their rate): the sentence in the ordinary voice, `slow` times slower than it speaks."""
    try:
        from piper_tts import SynthesisConfig
    except ImportError:
        from piper import SynthesisConfig
    chunks = list(voice(name).synthesize(text, SynthesisConfig(length_scale=slow)))
    if not chunks:
        return np.zeros(0, "float32"), 22050
    return np.concatenate([c.audio_float_array for c in chunks]).astype("float32"), chunks[0].sample_rate


def shape(x, rate, pitch=1.0, rasp=0.0, nasal=0.0, sheen=0.0, rng=None):
    """An ordinary voice (samples at `rate`) as the duck's, at 48 kHz."""
    from scipy import signal
    if not len(x):
        return np.zeros(0, "float32")
    f = Fraction(SR / (rate * pitch)).limit_denominator(400)        # played `pitch` times faster: higher, and a smaller mouth
    y = signal.resample_poly(x, f.numerator, f.denominator).astype("float64")
    t = np.arange(len(y)) / SR
    if rasp > 0:                                                    # the buzz: loudness chopped ~70 times a second, never quite evenly
        rng = rng or np.random.default_rng()
        knots = np.arange(0, t[-1] + 0.2, 0.05)
        drift = np.interp(t, knots, 1 + 0.18 * rng.standard_normal(len(knots)))
        phase = 2 * np.pi * np.cumsum(RASP_HZ * drift) / SR
        y *= (1 - rasp) + rasp * 1.7 * np.maximum(0.0, np.sin(phase)) ** 0.6
    if nasal > 0:                                                   # through a beak: the quack's band up, the low end gone
        y = signal.lfilter(*peak(NASAL_HZ, 1.1, 14 * nasal), y)
        y = signal.sosfilt(signal.butter(2, LOW_CUT * (0.4 + 0.6 * nasal), "highpass", fs=SR, output="sos"), y)
    if sheen > 0:
        # the polish of a machine that speaks well: the voice doubled a few milliseconds later (a faint metallic
        # ring), a small bright room around it, more presence, and the rumble under it taken away
        y = signal.sosfilt(signal.butter(2, 90, "highpass", fs=SR, output="sos"), y)
        wet = np.zeros(len(y) + SR // 4)
        for ms, gain in ((9, 0.30), (17, -0.20), (29, 0.16), (43, 0.11), (71, 0.08), (113, 0.05)):
            n = int(ms * SR / 1000)
            wet[n:n + len(y)] += gain * y
        y = np.concatenate([y, np.zeros(SR // 4)]) + sheen * signal.sosfilt(signal.butter(2, [300, 6000], "bandpass", fs=SR, output="sos"), wet)
        y = signal.lfilter(*peak(4500, 0.8, 5 * sheen), y)
    drive = 1.6 if rasp > 0 else 1.05                               # a little grit for the duck; the assistant stays clean
    y = np.tanh(drive * y / max(1e-6, np.abs(y).max()))             # never clipped
    return (0.7 * y / max(1e-6, np.abs(y).max())).astype("float32")


def peak(hz, q, db):
    """(b, a) of a filter that raises a band around `hz` by `db`."""
    w0, a = 2 * np.pi * hz / SR, 10 ** (db / 40)
    al = np.sin(w0) / (2 * q)
    return [1 + al * a, -2 * np.cos(w0), 1 - al * a], [1 + al / a, -2 * np.cos(w0), 1 - al / a]


def sentences(text):
    return [s.strip() for s in re.findall(r"[^.!?…]+[.!?…]*", " ".join(str(text).split())) if re.search(r"\w", s)]


def render(text, given=None, rng=None):
    """[("pcm", samples at 48 kHz) | ("quack",)]: what the duck says, in order. `rng`: a random.Random, for a
    result that can be repeated."""
    s, rng = settings(given), rng or random.Random()
    noise = np.random.default_rng(rng.getrandbits(32))
    out = []
    for i, part in enumerate(sentences(text)):
        if i == 0 and rng.random() < s["quack"] / 2:                # sometimes it starts with one
            out.append(("quack",))
        x, rate = plain(part, s["pitch"] / s["speed"], s["voice"])
        out.append(("pcm", shape(x, rate, s["pitch"], s["rasp"], s["nasal"], s["sheen"], noise)))
        if rng.random() < s["quack"]:
            out.append(("quack",))
    return out


def together(parts, quack=None):
    """The parts as one run of samples, with `quack` (samples) wherever one goes: for hearing it on this computer."""
    if quack is None:
        import duck_voice
        quack = np.array(duck_voice.TAGS["chirp"](duck_voice.Personality(1), 0), "float32") * 0.7
    gap = np.zeros(int(0.12 * SR), "float32")
    out = []
    for p in parts:
        out += [quack if p[0] == "quack" else p[1], gap]
    return np.concatenate(out) if out else np.zeros(0, "float32")


def wav(samples):
    """48 kHz mono 16-bit WAV file, as bytes."""
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("text")
    ap.add_argument("out")
    ap.add_argument("--voice", choices=list(VOICES), default=None)
    for k in LIMITS:
        ap.add_argument("--" + k, type=float, default=None, help=f"{LIMITS[k][0]} to {LIMITS[k][1]} (default {DEFAULT[k]})")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    Path(a.out).write_bytes(wav(together(render(a.text, {k: getattr(a, k) for k in DEFAULT if getattr(a, k) is not None}))))
    print("wrote", a.out)
