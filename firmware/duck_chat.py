"""Talking with the duck: what it recorded -> words -> an answer. Runs on the computer; the studio does the rest.

The duck hears its wake word and records the request (duck_ears.py). The studio's conversation loop
(`Studio.chat`) fetches that recording and uses this file for the two steps in the middle:

  listen   speech to text: Whisper (base.en by default) run by sherpa-onnx on this computer's processor
  think    the answer: a language model served by Ollama on this computer (http://127.0.0.1:11434)

and then says the answer in the duck's voice (duck_talk.py) on the duck. Nothing leaves this computer.

    python firmware/duck_chat.py "What can you do?"          # the answer, as text: is Ollama there, which model
    python firmware/duck_chat.py --wav heard.wav             # what Whisper makes of a recording

Settings, all optional, in firmware/voice/chat.json: {"model": an Ollama model (default: the first one it has),
"ollama": its address, "stt": "tiny.en" | "base.en" | "small.en", "system": who the duck is, "owner": the name of
the person it usually talks to, "people": {name: what it should know about them, such as how to address them}}.
The names are those of the Faces window, with spaces for underscores. The model is told about the people the
duck sees when Greet is on, and about the owner otherwise.
Needs `sherpa-onnx` and numpy in the studio's Python; the Whisper model is fetched into firmware/voice/ on first use
(base.en: 200 MB), and Ollama must be installed with a model pulled (`ollama pull llama3.2`).
"""
import datetime, io, json, re, sys, tarfile, urllib.error, urllib.request, wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOICE_DIR = HERE / "voice"
STT_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-{}.tar.bz2"
SYSTEM = ("You are Daisy, a small walking duck robot who lives with your owner. Your words are spoken aloud, so answer "
          "in one or two short, plain sentences: no lists, no markdown, no emojis, no stage directions. You are polite, "
          "calm and quietly witty, like a well-mannered butler who happens to be a duck. You can walk, run, sit, jump "
          "and do a front flip, but only your owner's controls move you, so never claim to have done or to be doing "
          "something. If you do not know, say so briefly. Never guess whether somebody is a man or a woman: call nobody "
          "ma'am, madam, miss, sir or mister unless you are told below that it suits them; otherwise use their name, or "
          "no form of address at all.")
DEFAULT = dict(model=None, ollama="http://127.0.0.1:11434", stt="base.en", system=SYSTEM, owner=None, people={})
TURNS = 6                           # earlier exchanges the model is shown
# The recording starts with the wake phrase, and Whisper spells the name as it likes ("Hey Desi,", "Hey days he,"):
# a greeting and the one or two words up to the first comma or stop go, and so does the name on its own.
WAKE = re.compile(r"^\W*(?:(?:hey|hi|hay|eh|okay|ok)\W+(?:\w+\W*){1,2}?[,.!?]+|(?:(?:hey|hi|hay|eh|okay|ok)\W+)?(?:daisy|daisey|daisie|desi|dazy|daizy)\b)\W*", re.I)
NOISE = {"thank you", "thanks for watching", "thank you for watching", "thank you very much", "bye bye", "see you", "see you next time", "you you", "oh oh", "uh huh"}
_stt = {}


def config():
    try:
        saved = json.loads((VOICE_DIR / "chat.json").read_text())
    except (OSError, ValueError):
        saved = {}
    return {k: saved.get(k) or v for k, v in DEFAULT.items()}


def recogniser(size):
    """Whisper, loaded once; downloaded the first time."""
    if size not in _stt:
        try:
            import sherpa_onnx
        except ImportError:
            raise ValueError(f"understanding speech needs sherpa-onnx: {sys.executable} -m pip install sherpa-onnx") from None
        d = VOICE_DIR / f"sherpa-onnx-whisper-{size}"
        if not (d / f"{size}-tokens.txt").exists():
            VOICE_DIR.mkdir(exist_ok=True)
            print(f"speech to text: downloading Whisper {size} …", flush=True)
            part = VOICE_DIR / "stt.tar.bz2"
            urllib.request.urlretrieve(STT_URL.format(size), part)
            with tarfile.open(part) as t:
                t.extractall(VOICE_DIR, filter="data") if sys.version_info >= (3, 12) else t.extractall(VOICE_DIR)
            part.unlink()
        _stt[size] = sherpa_onnx.OfflineRecognizer.from_whisper(encoder=str(d / f"{size}-encoder.int8.onnx"), decoder=str(d / f"{size}-decoder.int8.onnx"),
                                                               tokens=str(d / f"{size}-tokens.txt"), num_threads=4)
    return _stt[size]


def listen(wav_bytes, size=None):
    """The words in a recording (a WAV file's bytes, mono 16-bit)."""
    import numpy as np
    rec = recogniser(size or config()["stt"])
    with wave.open(io.BytesIO(wav_bytes)) as f:
        rate, x = f.getframerate(), np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("float32") / 32768
    s = rec.create_stream()
    try:
        s.set_option("max_tokens_per_second", "20")      # the default cuts a fast sentence short
    except Exception:
        pass
    s.accept_waveform(rate, x)
    rec.decode_stream(s)
    return " ".join(s.result.text.split())


def request(heard, unasked=False):
    """What was asked: the words without the wake phrase in front, and without what Whisper writes for noises.
    `unasked`: the recording was not started by the wake word (the duck was listening on after its answer), so it
    may be a noise or somebody else's talk: then only two words or more count, and not what Whisper invents for
    noise ("Thank you.", "Bye.")."""
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*", " ", heard)          # [BLANK_AUDIO], (quacking), *music*
    text = " ".join(text.split())
    text = WAKE.sub("", text, count=1).strip()        # also when unasked: the phrase may be said again out of habit
    if not re.search(r"[A-Za-z0-9]{2}", text):
        return ""
    if unasked and (len(text.split()) < 2 or re.sub(r"[^a-z ]", "", text.lower()).strip() in NOISE):
        return ""
    return text


def ask(path, body=None, timeout=90):
    cfg = config()
    try:
        r = urllib.request.urlopen(urllib.request.Request(cfg["ollama"] + path, data=None if body is None else json.dumps(body).encode(),
                                                          headers={"Content-Type": "application/json"}), timeout=timeout)
        return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ValueError(f"Ollama refused: {e.read().decode(errors='replace')[:200]}") from None
    except (OSError, ValueError) as e:
        raise ValueError(f"Ollama does not answer at {cfg['ollama']} ({e}): is it installed and running?") from None


def model():
    """The Ollama model in use: the one in chat.json, else the first one Ollama has."""
    cfg = config()
    if cfg["model"]:
        return cfg["model"]
    have = [m["name"] for m in ask("/api/tags", timeout=5).get("models", [])]
    if not have:
        raise ValueError("Ollama has no model yet: ollama pull llama3.2")
    return have[0]


def spoken(text):
    """A model's answer as something to say: no hidden reasoning, no markdown, no emojis, not endless."""
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S | re.I)
    text = re.sub(r"(?m)^\s*(?:\d+[.)]|[-•*])\s+(.*?)[.;,]?\s*$", r"\1,", text)        # a list after all: its items, read in a row
    text = re.sub(r"[*_#`>|~]+", "", text)
    text = re.sub(r"[^\w\s.,;:!?'\"()%+\-/&€$£°]", "", text)
    text = " ".join(text.split())
    parts = re.findall(r"[^.!?]+[.!?]*", text)
    return "".join(parts[:3]).strip() or text[:300]


def company(who, cfg):
    """What the model is told about who it is talking to, as short facts: the people the duck sees (`who`), or its
    owner when it is not looking or sees nobody, and what chat.json's "people" says about each of them."""
    about = {k.lower(): v for k, v in (cfg.get("people") or {}).items()}
    names = list(who) or ([cfg["owner"]] if cfg.get("owner") else [])
    if not names:
        return []
    facts = [f"You are talking with {' and '.join(names)}" + (": you can see them in front of you." if who else ".")]
    facts += [f"{n} is {about[n.lower()].rstrip('.')}." for n in names if n.lower() in about]
    return facts + [f"If asked who they are or what their name is, the answer is {' and '.join(names)}."]


def think(asked, history=(), who=()):
    """The duck's answer to `asked`. `history`: earlier (asked, answered) pairs, oldest first. `who`: the names of
    the people the duck recognises in front of it just now, if it is looking."""
    cfg = config()
    # A small model uses what it is told plainly and last: the facts go in a list of their own, after the manner.
    facts = [datetime.datetime.now().strftime("Today is %A %d %B %Y and the time is %H:%M.")] + company(who, cfg)
    msgs = [dict(role="system", content=cfg["system"] + "\n\nFacts you know for certain, to be used without hedging:\n" + "\n".join("- " + f for f in facts))]
    for q, a in list(history)[-TURNS:]:
        msgs += [dict(role="user", content=q), dict(role="assistant", content=a)]
    out = ask("/api/chat", dict(model=model(), messages=msgs + [dict(role="user", content=asked)], stream=False, keep_alive="30m",
                                options=dict(num_predict=160, temperature=0.5)))
    return spoken(out.get("message", {}).get("content", "")) or "I have nothing to say to that."


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--wav":
        heard = listen(Path(sys.argv[2]).read_bytes())
        print("heard:", heard, "\nrequest:", request(heard))
    else:
        print("model:", model())
        print(think(" ".join(sys.argv[1:]) or "Who are you?"))
