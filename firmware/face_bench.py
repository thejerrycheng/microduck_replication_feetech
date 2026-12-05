"""How fast can the duck recognise faces by itself? Runs ON the duck; `firmware/face_bench.sh` puts it there and starts it.

    python3 face_bench.py [--faces faces] [--seconds 8] [--json result.json]

`faces/` holds the two OpenCV models (face_detection_yunet*.onnx, face_recognition_sface*.onnx) and the pictures the
studio's Faces window collected (faces/<name>/*.png, upright 240 x 320). Measured, with 1 to 4 processor threads:

  find      YuNet on one frame, at the camera's size (240 x 320) and at twice that
  print     one face cut out, straightened and turned into SFace's 128 numbers: the expensive step
  match     one print against everybody's pictures
  frame     all of it on a frame with one face: the rate if every frame were recognised in full
  check     each person's pictures of one pose recognised from their other poses only (the same test as on the desktop)
  control   a stand-in for the policy loop (10 ms of arithmetic every 20 ms, in its own process) while faces are
            recognised beside it: how many of its ticks finish late, against the same loop on an idle duck
  camera    the duck's own camera for a few seconds, through the agent if it is running: frames, faces, names

Writes the numbers as JSON (--json) and prints a table. Changes nothing on the duck.
"""
import argparse, json, os, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))            # a private OpenCV (pip --target, by face_bench.sh) when the system has none
import numpy as np

W, H = 320, 240                                  # the camera's frame, on its side: upright it is 240 x 320
SAME = 0.363                                     # cosine above which two prints are one person (OpenCV, SFace)
AGENT = "http://127.0.0.1:8771"
TICK, WORK = 0.02, 0.010                         # the policy loop: every 20 ms, about 10 ms of it used (firmware/README.md)


def ticker(per, seconds):
    """The stand-in control loop, in its own process: `per` small matrix products every 20 ms. Prints what it saw."""
    a = np.random.rand(64, 64).astype("float32")
    took, late, nxt = [], 0, time.perf_counter()
    end = nxt + seconds
    while nxt < end:
        nxt += TICK
        t0 = time.perf_counter()
        for _ in range(per):
            a @ a
        took.append(time.perf_counter() - t0)
        slack = nxt - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
        else:                                    # the tick ran past its 20 ms
            late += 1
            nxt = time.perf_counter()
    took.sort()
    print(json.dumps(dict(ticks=len(took), late=late, work_ms=round(1e3 * took[len(took) // 2], 2), worst_ms=round(1e3 * took[-1], 1))))


def calibrate():
    """How many 64 x 64 products fill 10 ms on this processor, idle."""
    a, n, t0 = np.random.rand(64, 64).astype("float32"), 0, time.perf_counter()
    while time.perf_counter() - t0 < 0.5:
        for _ in range(20):
            a @ a
        n += 20
    return max(1, int(n * WORK / (time.perf_counter() - t0)))


def timed(fn, n):
    """(median, 90th percentile) of n calls, ms; one call first to warm up."""
    fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append(1e3 * (time.perf_counter() - t0))
    t.sort()
    return round(statistics.median(t), 1), round(t[int(0.9 * (len(t) - 1))], 1)


def read(path, default=""):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def temp():
    t = read("/sys/class/thermal/thermal_zone0/temp")
    return round(int(t) / 1000, 1) if t.isdigit() else None


def heat():
    """(board temperature in C, the speed the processor is allowed right now in MHz): a hot board is held below its
    full speed, and every time measured then is longer for it."""
    return temp(), int(read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "0")) // 1000


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--faces", default=str(HERE / "faces"))
    ap.add_argument("--seconds", type=float, default=8, help="length of each control-loop and camera run")
    ap.add_argument("--json")
    ap.add_argument("--ticker", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.ticker:
        ticker(int(a.ticker[0]), float(a.ticker[1]))
        raise SystemExit

    import cv2
    faces = Path(a.faces)
    models = [sorted(faces.glob(p)) for p in ("face_detection_yunet*.onnx", "face_recognition_sface*.onnx")]
    if not all(models):
        raise SystemExit(f"the two model files are not in {faces}")
    cores = os.cpu_count() or 1
    out = dict(when=time.strftime("%Y-%m-%d %H:%M"), host=os.uname().nodename, machine=os.uname().machine,
               board=read("/proc/device-tree/model").strip("\0"), cores=cores, python=sys.version.split()[0], numpy=np.__version__,
               opencv=cv2.__version__, governor=read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
               max_mhz=int(read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "0")) // 1000, load=read("/proc/loadavg")[:14], temp_start=temp())
    print(f"{out['host']}: {out['board'] or out['machine']}, {cores} cores at {out['max_mhz']} MHz ({out['governor']}), "
          f"load {out['load']}, {out['temp_start']} C | Python {out['python']}, numpy {out['numpy']}, OpenCV {out['opencv']}")
    try:
        st = json.load(urllib.request.urlopen(AGENT + "/status", timeout=4))
        out["pilot"] = bool((st.get("pilot") or {}).get("live"))
        print(f"agent: running, mode {st.get('mode')}, policies {'LIVE: the numbers below include their load' if out['pilot'] else 'off'}")
    except Exception:
        st = None
        print("agent: not running (no camera run)")

    det = cv2.FaceDetectorYN.create(str(models[0][-1]), "", (H, W), 0.7)
    rec = cv2.FaceRecognizerSF.create(str(models[1][-1]), "")

    def find(img):
        det.setInputSize((img.shape[1], img.shape[0]))
        rows = det.detect(img)[1]
        return sorted([] if rows is None else rows, key=lambda r: -r[2] * r[3])

    def prints(img, row):
        f = rec.feature(rec.alignCrop(img, row)).ravel()
        return f / max(1e-9, float(f @ f) ** 0.5)

    # ---- the collected pictures: everybody's prints, and whether each pose is recognised from the others ------------
    people, t0 = {}, time.perf_counter()
    for d in sorted(p for p in faces.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.png")):
            img = cv2.imread(str(f))
            rows = find(img) if img is not None else []
            if rows:
                people.setdefault(d.name, []).append((f.stem[4:], prints(img, rows[0]), int(rows[0][2]), img))
    n = sum(len(v) for v in people.values())
    if not n:
        raise SystemExit(f"no pictures with a face in {faces}/<name>/: collect some in the studio's Faces window first")
    out["pictures"] = {k: len(v) for k, v in people.items()}
    out["enrol_s"] = round(time.perf_counter() - t0, 1)
    print(f"\npictures: {out['pictures']}, read and turned into prints in {out['enrol_s']} s ({1e3 * out['enrol_s'] / n:.0f} ms each)")
    check = {}
    for name, pics in people.items():
        own, missed = [], 0
        for pose in dict.fromkeys(p[0] for p in pics):
            rest = np.array([p[1] for p in pics if p[0] != pose])
            for p in pics:
                if p[0] == pose and len(rest):
                    s = float((rest @ p[1]).max())
                    own.append(s)
                    missed += s < SAME
        others = [float((np.array([q[1] for q in pics]) @ p[1]).max()) for k, v in people.items() if k != name for p in v]
        check[name] = dict(own_min=round(min(own), 2) if own else None, own_median=round(statistics.median(own), 2) if own else None, missed=int(missed),
                           others_max=round(max(others), 2) if others else None, face_px=[min(p[2] for p in pics), max(p[2] for p in pics)])
        print(f"check {name}: from the other poses only, score {check[name]['own_min']} lowest, {check[name]['own_median']} median, "
              f"{missed} of {len(own)} under {SAME}" + (f"; best score of anybody else's picture {check[name]['others_max']}" if others else "")
              + f"; faces {check[name]['face_px'][0]}-{check[name]['face_px'][1]} px wide")
    out["check"] = check

    # ---- the steps, timed ------------------------------------------------------------------------------------------
    img = max((p for v in people.values() for p in v), key=lambda p: p[2])[3]        # the picture with the largest face
    big = cv2.resize(img, None, fx=2, fy=2)
    row = find(img)[0]
    one = prints(img, row)
    gallery = np.array([p[1] for v in people.values() for p in v])
    names = [k for k, v in people.items() for _ in v]

    def frame():
        return [names[int((gallery @ prints(img, r)).argmax())] for r in find(img)]

    out["steps"] = {}
    print(f"\n{'threads':>7} | {'find 240x320':>13} | {'find 480x640':>13} | {'print, 1 face':>13} | {'whole frame':>13} | frames/s        (ms: median / 9 in 10 under)")
    for th in sorted({1, 2, max(1, cores - 1), cores}):
        cv2.setNumThreads(th)
        r = dict(find=timed(lambda: find(img), 30), find_big=timed(lambda: find(big), 10), print=timed(lambda: prints(img, row), 20), frame=timed(frame, 20))
        r["temp"], r["mhz"] = heat()
        out["steps"][th] = r
        print(f"{th:7d} | " + " | ".join(f"{r[k][0]:6.1f}/{r[k][1]:6.1f}" for k in ("find", "find_big", "print", "frame")) + f" | {1e3 / r['frame'][0]:6.1f}   ({r['temp']} C, processor allowed {r['mhz']} MHz)")
    wide = np.tile(gallery, (max(1, 1000 // len(gallery)), 1))

    def micro(g):                                # one comparison against a set of pictures, microseconds
        t0 = time.perf_counter()
        for _ in range(500):
            (g @ one).argmax()
        return round(1e6 * (time.perf_counter() - t0) / 500, 1)
    out["match_us"] = {len(gallery): micro(gallery), len(wide): micro(wide)}
    print("match: one print against " + ", ".join(f"{k} pictures {v:.0f} microseconds" for k, v in out["match_us"].items()))

    # ---- beside the control loop -----------------------------------------------------------------------------------
    per, me = calibrate(), [sys.executable, str(Path(__file__).resolve())]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    out["control"] = {}
    print(f"\ncontrol loop stand-in ({1e3 * WORK:.0f} ms of work every {1e3 * TICK:.0f} ms, {a.seconds:.0f} s each):")
    print(f"{'recognising with':>22} | ticks late | its work, median | worst | faces/s meanwhile")
    for th in [0] + sorted({1, 2, max(1, cores - 1)}):
        cv2.setNumThreads(max(1, th))
        p = subprocess.Popen(me + ["--ticker", str(per), str(a.seconds)], stdout=subprocess.PIPE, text=True, env=env)
        done = 0
        while p.poll() is None:
            if th:
                frame()
                done += 1
            else:
                time.sleep(0.05)
        r = json.loads(p.stdout.read())
        r["faces_per_s"] = round(done / a.seconds, 1)
        r["temp"], r["mhz"] = heat()
        out["control"][th] = r
        print(f"{(str(th) + ' thread' + 's' * (th > 1)) if th else 'nothing (idle duck)':>22} | {100 * r['late'] / r['ticks']:8.1f} % | {r['work_ms']:13.1f} ms | {r['worst_ms']:5.1f} | "
              + (f"{r['faces_per_s']:.1f}" if th else "-") + f"   ({r['temp']} C, {r['mhz']} MHz)")

    # ---- the duck's own camera -------------------------------------------------------------------------------------
    if st is not None:
        cv2.setNumThreads(max(1, cores - 1))
        got = seen = new = 0
        who, last, first, t0 = {}, None, None, time.time()
        while time.time() - t0 < a.seconds + (8 if first is None else 0) and time.time() - t0 < a.seconds + 12:
            try:
                raw = urllib.request.urlopen(AGENT + "/camera", timeout=4).read()
            except Exception:
                raw = b""
            if len(raw) != W * H * 3 // 2:
                time.sleep(0.2)
                continue
            if first is None:
                first, t0 = time.time(), time.time()
            got += 1
            new += raw != last
            last = raw
            up = cv2.rotate(cv2.cvtColor(np.frombuffer(raw, "uint8").reshape(H * 3 // 2, W), cv2.COLOR_YUV2BGR_NV12), cv2.ROTATE_90_CLOCKWISE)
            for r in find(up):
                seen += 1
                s = gallery @ prints(up, r)
                k = names[int(s.argmax())] if float(s.max()) >= SAME else "someone else"
                who[k] = who.get(k, 0) + 1
        secs = max(1e-9, time.time() - t0)
        out["camera"] = dict(frames=got, new=new, per_s=round(got / secs, 1), new_per_s=round(new / secs, 1), faces=seen, who=who) if first else None
        print("\ncamera: " + (f"{got} frames recognised in {secs:.0f} s ({got / secs:.1f} a second; {new / secs:.1f} a second were new pictures), "
                              f"{seen} faces: {who or 'none in sight'}" if first else "the agent gave no picture"))
    out["temp_end"] = temp()
    print(f"\nboard temperature: {out['temp_start']} C at the start, {out['temp_end']} C now"
          + ("  <- hot: the board slows its processor from 75 C, so the later rows are worse than a cool duck's" if (out["temp_end"] or 0) >= 75 else ""))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
