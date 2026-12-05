"""The duck's half of recognising people: find the faces in the camera's picture and cut each one out.

Runs ON the duck, as a child of duck_agent.py: started by the first GET /faces, ended 3 s after the last one (the
agent's `Pipe`). The other half is on the computer the studio runs on (studio.py `face_seen`): it turns each cut-out
into a face print and says whose it is. The split follows the measured cost on the duck (docs/face_bench_results.json,
one core): finding the faces 73 ms a frame, the print 348 ms a face. So the duck does the cheap step, RATE times a
second on one core at low priority, and sends a few kB a face instead of the frame.

    python3 -u duck_faces.py [agent port]

One JSON line per look:
    {"t": seconds, "ms": time the look took, "faces": [{"box": [x, y, w, h], "row": [...15], "jpg": base64}]}
`box` is in the upright picture (240 x 320, as the studio shows it). `jpg` is the face with MARGIN around it, and
`row` is the detector's row for it (box, the five landmarks, score) in the cut-out's own pixels: what the recogniser
needs to straighten the face. When it cannot look: {"error": why}, once a second.

Needs OpenCV 4.8 or newer (the system's, or the private copy face_bench.sh leaves in ~/microduck/facebench/lib) and
the detector's model, face_detection_yunet*.onnx: beside this file (the studio sends it), in faces/ beside it, or in
~/microduck/facebench/faces.
"""
import base64, glob, json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.expanduser("~/microduck/facebench")
W, H = 320, 240                 # the camera's frame (NV12), on its side
RATE = 2                        # looks a second: enough to greet somebody, half the processor time of 4
MARGIN = 0.35                   # of the face's larger side, kept around it in the cut-out
MOST = 4                        # faces sent from one frame, largest first
QUALITY = 92                    # JPEG


def say(**k):
    print(json.dumps(k), flush=True)


def sorry(why):
    while True:                 # the agent keeps the newest line: say it until nobody asks any more
        say(error=why)
        time.sleep(1)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8771
    try:                        # one core, the last, and behind everything else: the policies come first
        os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
        os.nice(10)
    except (AttributeError, OSError):
        pass
    if os.path.isdir(BENCH + "/lib"):
        sys.path.insert(0, BENCH + "/lib")
    try:
        import numpy as np
        import cv2
        if tuple(int(v) for v in cv2.__version__.split(".")[:2]) < (4, 8):
            raise ImportError(f"OpenCV {cv2.__version__} is too old")
    except Exception as e:
        sorry(f"the duck has no usable OpenCV ({e}): run firmware/face_bench.sh once, it installs one")
    model = [f for d in (HERE, HERE + "/faces", BENCH + "/faces") for f in sorted(glob.glob(d + "/face_detection_yunet*.onnx"))]
    if not model:
        sorry("the duck has no face detector model (face_detection_yunet*.onnx): put it in firmware/faces and reconnect")
    try:
        cv2.setNumThreads(1)
        det = cv2.FaceDetectorYN.create(model[0], "", (H, W), 0.7)
    except Exception as e:
        sorry(f"the face detector does not load: {str(e).strip().splitlines()[0][:160]}")

    nxt = 0.0
    while True:
        time.sleep(max(0.0, nxt - time.time()))
        nxt = time.time() + 1 / RATE
        try:
            raw = urllib.request.urlopen(f"http://127.0.0.1:{port}/camera", timeout=3).read()
        except Exception as e:
            say(error=f"no picture from the camera: {e}")
            continue
        if len(raw) != W * H * 3 // 2:          # the camera is still starting
            say(t=round(time.time(), 2), ms=0, faces=[], starting=True)
            continue
        t0 = time.perf_counter()
        img = cv2.rotate(cv2.cvtColor(np.frombuffer(raw, "uint8").reshape(H * 3 // 2, W), cv2.COLOR_YUV2BGR_NV12), cv2.ROTATE_90_CLOCKWISE)
        rows = det.detect(img)[1]
        faces = []
        for r in sorted([] if rows is None else rows, key=lambda r: -r[2] * r[3])[:MOST]:
            x, y, w, h = (float(v) for v in r[:4])
            m = MARGIN * max(w, h)
            x0, y0, x1, y1 = max(0, int(x - m)), max(0, int(y - m)), min(img.shape[1], int(x + w + m) + 1), min(img.shape[0], int(y + h + m) + 1)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            row = [float(v) for v in r]
            for i in (0, 4, 6, 8, 10, 12):       # the box corner and the landmarks, in the cut-out's pixels
                row[i] -= x0
                row[i + 1] -= y0
            jpg = cv2.imencode(".jpg", img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1]
            faces.append(dict(box=[int(x), int(y), int(w), int(h)], row=[round(v, 2) for v in row], jpg=base64.b64encode(jpg).decode()))
        say(t=round(time.time(), 2), ms=round(1e3 * (time.perf_counter() - t0)), faces=faces)
