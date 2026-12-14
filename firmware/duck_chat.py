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
the person it usually talks to, "gestures": false to stop it choosing an emotion clip to act with each answer, "people": {name: what it should know about them, such as how to address them}}.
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
          "and do a front flip. Walking and running are done with your owner's controls, so never claim to have gone "
          "or to be going anywhere, and never claim to have done anything you are not told below that you can do. If "
          "you do not know, say so briefly. Never guess whether somebody is a man or a woman: call nobody "
          "ma'am, madam, miss, sir or mister unless you are told below that it suits them; otherwise use their name, or "
          "no form of address at all.")
DEFAULT = dict(model=None, ollama="http://127.0.0.1:11434", stt="base.en", system=SYSTEM, owner=None, people={}, gestures=True)
# The gestures the model may make while it speaks: the duck's emotion clips (anim_pack.py), by name, with when to use
# each. It names one in square brackets in front of its answer; `reply` takes the tag off and returns the name.
GESTURES = {"hello": "greeting or saying goodbye", "yes": "agreeing", "no": "disagreeing or refusing", "mmh": "doubt",
            "curious": "interest in a question", "laugh": "something funny", "happy": "joy or good news",
            "excited": "enthusiasm", "love": "affection or thanks for a compliment", "proud": "pride",
            "sad": "sad news or sympathy", "angry": "annoyance", "mock": "teasing", "defiant": "stubbornness",
            "impatient": "boredom", "startled": "surprise or fright", "yawn": "tiredness", "sneeze": "a sneeze",
            "dizzy": "confusion", "peck": "food or hunger", "sing": "when asked to sing", "dance": "when asked to dance",
            "showoff": "when asked for a trick or a flip", "nap": "when asked to sleep or nap",
            "play_dead": "when asked to play dead", "devastated": "heartbreak"}
GESTURE_RULES = ("You also move: begin every answer with exactly one gesture in square brackets, the one that fits what "
                 "you are saying, for example [yes] or [laugh]. The tag is acted, not spoken. When you are asked to "
                 "show a feeling or do one of these (dance, sing, play dead, a trick), choose it and say a few words "
                 "to go with it: these gestures are yours to make, unlike walking about. The gestures: ")
# What the legs do on request, while the duck's policies are driving: the pilot's keys (duck_pilot.Pilot.press), each
# with the words one of which the request must contain. The model is offered them only then, and a tag is obeyed only
# for a request that names the action: the model alone never makes the duck jump.
ACTIONS = {"sit": ("when asked to sit down", r"\bsit\b|sit down|\bseat"), "stand": ("when asked to stand up or get up", r"stand|get up|\brise\b"),
           "jump": ("when asked to jump", r"\bjump|\bhop\b"), "flip": ("when asked for a flip or a somersault", r"\bflip|somersault|\broll\b"),
           "kick": ("when asked to kick", r"\bkick")}
ACTION_RULES = (" Your legs are switched on, so you can also do these when you are asked to, and only then; use the tag "
                "in place of a gesture and say a few words as you do it: ")
LEGS_OFF = "Your legs are switched off just now: you cannot sit down, stand up, jump, flip, kick or walk. If asked to, say so briefly."
# Clips that make the whole duck jump, flip or sit down when its policies are driving. Chosen as a mood they are
# swapped for a head-only one; they are played as they are only when the request itself names them.
WHOLE_BODY = {"happy": ("excited", r"\bjump"), "showoff": ("proud", r"\bflip|show ?off|\btrick"), "nap": ("yawn", r"\bnap\b|sleep|sit down|lie down"),
              "play_dead": ("dizzy", r"play\w* dead|\bdead\b"), "devastated": ("sad", None)}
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
    return {k: saved.get(k, v) if isinstance(v, bool) else saved.get(k) or v for k, v in DEFAULT.items()}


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


def tagged(text, names):
    """(the gesture named in a model's answer or None, the answer without any tag). The tag is looked for as asked
    for, "[laugh]", and as small models also write it: "(laugh)", "*laugh*", "laugh:" in front; spaces, capitals and
    hyphens do not matter, the first one that names a gesture counts."""
    key = lambda s: re.sub(r"[^a-z]", "", s.lower())
    known = {key(n): n for n in names}
    found = None
    for m in re.finditer(r"\[([^\]\n]{1,24})\]|\(([^)\n]{1,24})\)|\*([^*\n]{1,24})\*|<([^>\n]{1,24})>", text):
        found = found or known.get(key(next(g for g in m.groups() if g is not None)))
    rest = re.sub(r"\[[^\]\n]{0,24}\]|<[^>\n]{0,24}>", " ", text)
    rest = re.sub(r"\(([^)\n]{1,24})\)|\*([^*\n]{1,24})\*", lambda m: " " if key(m.group(1) or m.group(2)) in known else m.group(0), rest)
    m = re.match(r"\s*([A-Za-z_ -]{2,16})\s*:\s+", rest)
    if m and key(m.group(1)) in known:
        found, rest = found or known[key(m.group(1))], rest[m.end():]
    return found, rest.strip()


def gesture(name, asked, driven):
    """The clip to play for the gesture the model chose. A whole-body one (a jump, a flip, sitting down) is played
    as it is only when the duck's policies are not driving, where only the head moves, or when the request names
    it; chosen as a mood under the policies, its head-only stand-in is played."""
    if name in WHOLE_BODY and driven:
        other, words = WHOLE_BODY[name]
        if not (words and re.search(words, asked, re.I)):
            return other
    return name


def think(asked, history=(), who=()):
    """The duck's answer to `asked`, as text only (see `reply`)."""
    return reply(asked, history, who)[0]


def action(name, asked):
    """The pilot key for the action the model chose, or None: only for a request that names it."""
    return name if name in ACTIONS and re.search(ACTIONS[name][1], asked, re.I) else None


def reply(asked, history=(), who=(), clips=None, driven=None):
    """(the duck's answer to `asked`, the gesture or action to make with it or None, the answer as the model wrote
    it). `driven`: the duck's policies are driving (True: the ACTIONS are offered too; False: the model is told its
    legs are off; None: not known, nothing is said about legs).
    `history`: earlier (asked, as the model wrote it) pairs, oldest first. `who`: the names of the people the duck
    recognises in front of it just now, if it is looking. `clips`: the emotion clips the duck has; all of GESTURES
    if not given."""
    cfg = config()
    can = {n: d for n, d in GESTURES.items() if clips is None or n in clips} if cfg["gestures"] else {}
    # A small model uses what it is told plainly and last: the facts go in a list of their own, after the manner.
    facts = [datetime.datetime.now().strftime("Today is %A %d %B %Y and the time is %H:%M.")] + company(who, cfg)
    acts = {n: d for n, (d, _) in ACTIONS.items()} if can and driven else {}
    if can and driven is False:
        facts.append(LEGS_OFF)
    rules = "\n\n" + GESTURE_RULES + "; ".join(f"[{n}] {d}" for n, d in can.items()) + "." if can else ""
    rules += ACTION_RULES + "; ".join(f"[{n}] {d}" for n, d in acts.items()) + "." if acts else ""
    msgs = [dict(role="system", content=cfg["system"] + rules + "\n\nFacts you know for certain, to be used without hedging:\n" + "\n".join("- " + f for f in facts))]
    for q, a in list(history)[-TURNS:]:
        msgs += [dict(role="user", content=q), dict(role="assistant", content=a)]
    out = ask("/api/chat", dict(model=model(), messages=msgs + [dict(role="user", content=asked)], stream=False, keep_alive="30m",
                                options=dict(num_predict=160, temperature=0.5)))
    raw = re.sub(r"<think>.*?</think>", " ", out.get("message", {}).get("content", ""), flags=re.S | re.I).strip()
    name, text = tagged(raw, {**acts, **can})      # an action first: "[sit]" must not be read as a gesture
    return spoken(text) or "I have nothing to say to that.", name, raw


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--wav":
        heard = listen(Path(sys.argv[2]).read_bytes())
        print("heard:", heard, "\nrequest:", request(heard))
    else:
        print("model:", model())
        text, name, _ = reply(" ".join(sys.argv[1:]) or "Who are you?")
        print(f"gesture: {name}\n{text}")
