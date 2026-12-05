"""The duck's ears: the one reader of its microphone. Level and waveform for the studio, and the wake word.

Runs ON the duck, as a child of duck_agent.py (its `Pipe`): alive while the studio's Mic window is open or while the
duck is told to listen (POST /hear/1, which the agent remembers across restarts: the file ~/microduck/voice/on).
Only then does it listen for the wake word; with the switch off it measures the sound and nothing else. One JSON
line every 0.1 s:

    {"level": dBFS, "live": the line carries data, "wave": 64 samples,
     "hear": {"ok", "note", "phrase", "wakes": how many times heard, "last": when, "state", "clip": n, "clip_s", "follow", "cut"}}

Wake word: a streaming keyword spotter (sherpa-onnx, k2's 3.3 M-parameter English zipformer) that takes the phrase
as text, so no training: PHRASE below, or the first line of ~/microduck/voice/keywords.txt. When it hears the phrase
it records the request that follows, until the speaker has been quiet for QUIET s (MOST s at the longest), and
writes it to ~/microduck/voice/heard.wav (16 kHz mono 16-bit) for the computer that will understand it; `clip`
counts those. The phrase itself is left out when a pause follows it (`cut`); said in one breath with the request it
stays in the recording and the computer drops it from the words. After the phrase alone the duck waits WAIT s for
the request, silently.

Going on without the phrase: when the duck has just said something that invites an answer (the agent's `speak`
with a "listen" item: the file voice/follow), speech alone starts a request for that many seconds (`state`:
"following", and `follow` on the clip it makes). Nothing said: back to waiting for the phrase.

It needs ~/microduck/voice/lib (sherpa-onnx) and the model's four files in ~/microduck/voice:
`firmware/voice_setup.sh` puts them there. Without them the level and waveform still work and `hear.note` says why.

    python3 -u duck_ears.py            # on the duck: reads the microphone with arecord
    python3 -u duck_ears.py --stdin    # the same from raw audio on stdin (48 kHz, 32-bit, stereo), for tests
"""
import glob, json, math, os, subprocess, sys, time, wave

HERE = os.path.dirname(os.path.abspath(__file__))
VOICE = os.path.expanduser(os.environ.get("DUCK_VOICE", "~/microduck/voice"))
sys.path.insert(0, VOICE + "/lib")
import numpy as np

RATE, CHUNK = 48000, 4800           # the microphone: Hz, frames per reading (0.1 s), as in duck_agent.py
PHRASE = ("HEY DAISY", "▁HE Y ▁DA IS Y")      # what to say, and the same in the model's own word pieces
SCORE, THRESHOLD = 1.5, 0.2         # how much the phrase is favoured, how sure the spotter must be: 103 of 108 said
                                    # phrases caught and 0 of 218 near misses taken for it (docs/wake_word_results.json)
BEFORE, QUIET, LEAST, MOST = 1.5, 0.9, 1.0, 10.0      # s kept before the wake word; of quiet that end a request; shortest, longest request after it
LOUD = 3.0                          # speech: this many times the room's own level
VOICED = 2                          # loud readings (0.1 s each) after the phrase that count as "something is being said": the spotter
                                    # answers 0.3 to 0.6 s after the phrase ended, so its own tail is not among them
WAIT = 5.0                          # s the duck waits for a request after the phrase alone
LOOK = 0.8                          # s before the wake word was noticed in which the pause after the phrase is looked for
PAUSE = 0.12                        # s of quiet that count as that pause
FORCED = bool(os.environ.get("DUCK_EARS_ON"))      # listen whatever the switch says (voice_setup.sh's check, tests)


def spotter():
    """(the keyword spotter, the phrase it listens for) or (None, why not)."""
    try:
        import sherpa_onnx
        need = {k: sorted(glob.glob(f"{VOICE}/{k}*.int8.onnx") or glob.glob(f"{VOICE}/{k}*.onnx")) for k in ("encoder", "decoder", "joiner")}
        if not all(need.values()) or not os.path.exists(VOICE + "/tokens.txt"):
            return None, "the wake word model is not on the duck: run firmware/voice_setup.sh"
        words = VOICE + "/keywords.txt"
        if not os.path.exists(words):
            with open(words, "w") as f:
                f.write(f"{PHRASE[1]} @{PHRASE[0].replace(' ', '_')}\n")
        said = open(words).readline().split("@")[-1].strip().replace("_", " ").title()
        return sherpa_onnx.KeywordSpotter(tokens=VOICE + "/tokens.txt", encoder=need["encoder"][0], decoder=need["decoder"][0], joiner=need["joiner"][0],
                                          keywords_file=words, num_threads=1, keywords_score=SCORE, keywords_threshold=THRESHOLD), said
    except ImportError:
        return None, "the duck has no wake word engine: run firmware/voice_setup.sh"
    except Exception as e:
        return None, f"the wake word engine does not start: {str(e).strip().splitlines()[0][:140]}"


def after_phrase(buf, floor):
    """The end of `buf` (16 kHz, ending where the wake word was noticed) from the pause that follows the phrase: what
    is kept for the request. The spotter answers 0.1 to 0.5 s after the phrase, so the pause is looked for in the
    last LOOK s: the first PAUSE s or more of quiet there. No pause (the request ran straight on): all of it is kept,
    phrase included, and the computer drops the phrase from the words instead."""
    n, tail = 320, buf[-int(LOOK * 16000):]                      # 20 ms frames
    e = np.sqrt((tail[:len(tail) // n * n].reshape(-1, n) ** 2).mean(1))
    still = e < max(2.0 * floor / 3 ** 0.5, 0.12 * float(e.max()) if len(e) else 0.0)
    end, run = None, 0
    for i, q in enumerate(still):                                # the first pause of PAUSE or more: the one after the phrase,
        run = run + 1 if q else 0                                # not a stop inside the request's first words ("wha-t time")
        if run * n >= PAUSE * 16000:
            end = i
            while end + 1 < len(still) and still[end + 1]:
                end += 1
            break
    if end is None:
        return buf, False
    cut = len(buf) - len(tail) + max(0, end - 1) * n             # 40 ms of the quiet kept in front
    return buf[cut:], True


def main(source):
    kws, said = spotter()
    hear = dict(ok=kws is not None, note="" if kws else said, phrase=said if kws else PHRASE[0].title(), wakes=0, last=None, prompt=0,
                state="listening" if kws else "off", clip=0, clip_s=0.0, follow=False, cut=False)
    stream = kws.create_stream() if kws else None
    keep = int(BEFORE * 16000)
    past = np.zeros(0, "float32")           # the last BEFORE seconds, 16 kHz
    take, floor, quiet, dc = None, None, 0.0, 0.0
    voiced, spoke, kind = 0, False, "wake"  # of the request being recorded: loud readings so far, whether anything was said, how it began
    follow, lately, was_speaking = 0.0, 0, False      # s left in which a request needs no wake word; loud readings in a row; the duck was talking
    try:
        os.nice(5)
    except OSError:
        pass
    while True:
        raw = source.read(CHUNK * 8)
        if len(raw) < CHUNK * 8:
            break
        s = np.frombuffer(raw, "<i4")[1::2].astype("float32") / 2 ** 31        # right channel: the microphone is on MIC3R
        mean = float(s.mean())
        rms = float(np.sqrt(((s - mean) ** 2).mean()))
        dc += 0.05 * (mean - dc)
        x = (s - dc).reshape(-1, 3).mean(1)                                    # 48 -> 16 kHz
        on = FORCED or os.path.exists(VOICE + "/on")      # the agent's switch (POST /hear/1): off, the ears only measure
        try:                                             # and not while the duck itself speaks (the agent's `speak`): it would hear itself
            speaking = time.time() - os.path.getmtime(VOICE + "/speaking") < 60
        except OSError:
            speaking = False
        if was_speaking and not speaking:                # it has just finished: was that an answer to go on from?
            try:
                follow = float(open(VOICE + "/follow").read() or 0)
                os.remove(VOICE + "/follow")
            except (OSError, ValueError):
                follow = 0.0
            lately = 0
        was_speaking, on = speaking, on and not speaking
        if kws and not on:
            take = None
            hear["state"] = "off"
        elif kws:
            if hear["state"] == "off":
                hear["state"], stream = "listening", kws.create_stream()
            if floor is None:
                floor = rms
            loud = rms > LOUD * max(floor, 1e-5)
            if take is None:
                floor = min(rms, floor) * 1.002 + 0.02 * max(0.0, min(rms, 4 * floor) - floor)      # the room's own level: follows the quiet moments
                stream.accept_waveform(16000, x)
                while kws.is_ready(stream):
                    kws.decode_stream(stream)
                    if kws.get_result(stream):
                        kws.reset_stream(stream)
                        first, cut = after_phrase(np.concatenate([past, x]), floor)
                        n = 1600                                               # what is kept already holds some of the request?
                        said_already = sum(float(np.sqrt((first[i:i + n] ** 2).mean())) > LOUD * floor / 3 ** 0.5 for i in range(0, len(first) - n + 1, n)) if cut else 0
                        hear.update(wakes=hear["wakes"] + 1, last=round(time.time(), 2), state="recording", cut=cut)
                        take, quiet, voiced, spoke, kind, follow = [first], 0.0, said_already, said_already >= VOICED, "wake", 0.0
                        break
                if take is None and follow > 0:                                # after an answer: speech alone starts a request
                    follow -= CHUNK / RATE
                    lately = lately + 1 if loud else 0
                    hear["state"] = "following" if follow > 0 else "listening"
                    if lately >= VOICED:
                        take, quiet, voiced, spoke, kind, follow = [np.concatenate([past, x])[-int(0.5 * 16000):]], 0.0, VOICED, True, "follow", 0.0
                        hear.update(state="recording", cut=False)
            else:
                take.append(x)
                voiced += loud
                spoke = spoke or voiced >= VOICED
                quiet = 0.0 if loud else quiet + CHUNK / RATE
                got = sum(len(t) for t in take[1:]) / 16000
                if not spoke and quiet >= WAIT:                     # the phrase, and then nothing: back to listening for it
                    hear["state"] = "listening"
                    take, stream = None, kws.create_stream()
                elif spoke and got >= LEAST and quiet >= QUIET or got >= MOST:
                    clip = np.concatenate(take)
                    clip = clip[:len(clip) - int(max(0.0, quiet - 0.3) * 16000)]              # not the silence that ended it
                    clip = clip / max(1e-6, float(np.abs(clip).max())) * 0.9                    # as loud as it can be without clipping
                    with wave.open(VOICE + "/heard.tmp", "wb") as f:
                        f.setnchannels(1), f.setsampwidth(2), f.setframerate(16000)
                        f.writeframes((clip * 32767).astype("<i2").tobytes())
                    os.replace(VOICE + "/heard.tmp", VOICE + "/heard.wav")
                    hear.update(state="listening", clip=hear["clip"] + 1, clip_s=round(len(clip) / 16000, 1), follow=kind == "follow")
                    take, stream = None, kws.create_stream()
        if kws and on:
            past = np.concatenate([past, x])[-keep:]
        step = len(s) // 64
        print(json.dumps(dict(level=round(20 * math.log10(max(rms, 1e-9)), 1), live=len(set(raw[4:8000:8])) > 8,
                              wave=[round(float(s[i * step] - mean), 4) for i in range(64)], hear=hear)), flush=True)


if __name__ == "__main__":
    os.makedirs(VOICE, exist_ok=True)
    if "--stdin" in sys.argv:
        main(sys.stdin.buffer)
    else:
        sys.path.insert(0, HERE)
        import duck_agent
        p = subprocess.Popen(["arecord", "-q", "-D", duck_agent._pcm(), "-f", "S32_LE", "-r", str(RATE), "-c", "2", "-t", "raw"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            main(p.stdout)
        finally:
            p.kill()
