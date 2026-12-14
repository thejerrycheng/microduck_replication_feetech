# firmware — Duck Servo Studio

Find, rename, test and live-monitor the Microduck's 15 Feetech HD1910 servos from a browser.

```bash
~/.venvs/microduck_live/bin/python firmware/studio.py          # real bus (needs pyserial)
~/.venvs/microduck_live/bin/python firmware/studio.py --mock   # no hardware
```

**Hot-plug:** twice a second the studio drops servos that have been silent for 1.2 s and pings the factory and
joint IDs for new ones, so swapping servos needs no Scan. A lone new servo opens by itself; a pulled adapter
reconnects when it returns. If the duck's computer goes away while the bus runs through it, the port menu falls
back to the USB adapter; Connect refuses a port that is no longer there. A servo answers only with servo power
on: the USB adapter powers itself, not the bus.

**Set an ID:** plug in one new servo → Connect → tap it in the found row (orange dot = new) → tap the joint it belongs to → Set.

| IDs | Joints |
|---|---|
| 10–14 | right hip yaw, hip roll, hip pitch, knee, ankle |
| 20–24 | left hip yaw, hip roll, hip pitch, knee, ankle |
| 30–34 | neck pitch, head pitch, head yaw, head roll, mouth |

Bus: Feetech STS/SCS TTL, 1 Mbit. Map and registers follow
[kissqy/Microduck-kissqy](https://github.com/kissqy/Microduck-kissqy) (`hardware.json`, `duck-control/src/feetech.rs`),
which keeps the official Pollen numbering. The servo protocol is the one used for the MABEL ORCA hand.

**Select a servo** from the found row under the top bar, by its tag, or by clicking it on the duck. Green = answering, red = found earlier but silent now,
see-through = not on the bus, blue = selected. The card that opens plots its position, velocity, load and temperature
live (sampled at 40 Hz, one Sync Read of registers 40–70) and exports the last two minutes as CSV in raw units.
Velocity uses kissqy's HD1910 scale (1 count = 50 ticks/s), not yet checked against a real servo.

**P / D:** the position-loop gains. The servo runs on RAM registers 50 / 51, loaded at power-up from EEPROM
21 / 22; Set writes both and reads both back. A factory HD1910 reads P 32, D 40. **Duck** fills the replica's
gains: P 5, D 20, beak P 10 (kissqy console note v1.0.131; P 5 is also what the policies were trained against).
The official Pollen duck runs P 200, I 0, D 0 on Dynamixel XL330s, a different servo and scale.

**Zero:** makes the present pose read 2048 (Feetech offset calibration, instruction 0x0B). A saved calibration follows the servo: its zero shifts by the same amount, so it still means the same pose. A servo standing outside its joint range is the exception: its saved zero cannot be right, so the present pose becomes the joint zero.

**Joint range:** the slider and Test never leave the joint's travel in the model (`app/assets/microduck/robot_groundcontact.xml`,
read at start-up; the mouth, absent from the model, uses kissqy's −5° … 30°). Travel is taken about 2048, so pose the
joint at its zero pose and press Zero first. A servo that reads more than 5° outside its range is refused, not swung
back. Encoder direction per joint is kissqy's calibrated `hardware.json` (`FLIP` in `feetech.py`); it only changes the
result for the lopsided joints (hip yaw, neck pitch, mouth) and has not been checked on this duck. A servo without a
joint ID keeps ±45° about the pose where torque came on.

| ID | joint | ticks | servo frame, about 2048 |
|---|---|---|---|
| 10 | right_hip_yaw | 1707–2332 | -30° … 25° |
| 11 | right_hip_roll | 1798–2298 | -22° … 22° |
| 12 | right_hip_pitch | 1024–3072 | -90° … 90° |
| 13 | right_knee | 1024–3072 | -90° … 90° |
| 14 | right_ankle | 1024–3072 | -90° … 90° |
| 20 | left_hip_yaw | 1764–2389 | -25° … 30° |
| 21 | left_hip_roll | 1798–2298 | -22° … 22° |
| 22 | left_hip_pitch | 1024–3072 | -90° … 90° |
| 23 | left_knee | 1024–3072 | -90° … 90° |
| 24 | left_ankle | 1024–3072 | -90° … 90° |
| 30 | neck_pitch | 1024–2731 | -90° … 60° |
| 31 | head_pitch | 1024–3072 | -90° … 90° |
| 32 | head_yaw | 114–3982 | -170° … 170° |
| 33 | head_roll | 1764–2332 | -25° … 25° |
| 34 | mouth | 1707–2105 | -30° … 5° |

| File | |
|---|---|
| `feetech.py` | serial bus, ID map, mock bus |
| `studio.py` | local server and routes |
| `web/index.html` | the page |
| `web/duck.bin` | 3-D duck, baked by `bake_duck.py` from `app/assets/microduck` |
| `duck_agent.py` | runs on the duck's computer; serves its sensors (and a mock of them) |
| `run_log.py`, `test_run_log.py` | the record of every policy run, kept on the duck; pull, summary, plot, CSV and replay on the Mac; its test |
| `duck_voice.py` | the duck's voice: Pollen's vocalisation synth, ported; renders the sound bank |
| `tof/` | ST's VL53L5CX / L8CX driver (BSD-3, via Pollen) and `main.c`, built on the duck |
| `sd_flash.sh`, `sd_wifi.sh` | write an image to the microSD card; put Wi-Fi (and USB networking) on it |
| `mode_install.sh` | on the duck, once: the Setup / Run permission, and `mediad` off |
| `net_install.sh`, `duck_net.py` | on the duck, once: Wi-Fi retried forever, fallback hotspot, USB networking (not yet run on a duck) |

Safety: an ID is refused if another servo already answers on it; the Test wiggle ramps at 44°/s, the slider commands the servo directly (full speed) within the joint range
above, and Disconnect releases every servo.

## Battery

The top bar shows the charge left as a percentage, with the pack voltage in the tooltip; it turns orange under 40 %
and red under 15 %, where a warning also pops up. The voltage is the servos' own supply reading (the median of the
connected servos, or one servo read by the agent when only the duck is connected), smoothed. Percent comes from a
typical lithium-ion discharge curve for 2 cells in series (`feetech.CELL`): 8.4 V = 100 %, 7.4 V = 42 %,
7.0 V = 14 %, 6.0 V = 0 %. It is an estimate: voltage sags under load, the readings step by 0.1 V (about 8 %), and
the curve is not this pack's own. On a wired supply it shows whatever that voltage maps to.

## Board temperature

Beside the battery the top bar shows the temperature of the duck's processor (the RK3566's own sensor, read by the
agent each time it reports status), with the load average in the tooltip. It turns orange from 75 °C and red from
85 °C, where a warning also pops up: those are the board's own two throttling points (`soc-thermal` passive trips;
it switches itself off at 115 °C). `HOT` in `web/index.html`. It shows only while the duck's computer is connected.

## One hardware bridge

`duck_agent.py` is the only program on the duck that opens a device: camera, microphone, speaker, ToF ranger and
the servo bus (servos and IMU). It runs as the systemd user service `duck-agent`, enabled at boot and restarted
2 s after it dies. Every client asks it over HTTP on the duck's loopback: the Mac's studio through an SSH tunnel,
and the duck's own studio (`duck-studio`, for the phone). Neither starts an agent or opens a device. A Mac studio
that connects only checks that the duck has its version of the agent and installs or updates the service if not.

Each device is opened when first asked for and opened again after it fails: a reader that exits is started again
at the next request, one that stays silent for 30 s is ended and started again, the ToF reader resets its sensor
after 3 s without a frame, and the serial port is reopened after an error. The agent starts with any device
absent. At the first start after a boot it stops the vendor runtime (`robotd`, `tofd`, enabled in the image), so
the duck comes up in Setup with the bridge owning everything; Run hands the servo bus and the ToF to that runtime
until Setup is chosen again.

This follows Pollen's runtime (pollen-robotics/microduck, `docs/design/architecture.md`): systemd-supervised
daemons, one owner per device, clients on a socket, daemons that keep running and retry when hardware is missing.
Pollen splits it into `robotd` (servos and IMU), `tofd` and `mediad`; here it is one process.

Measured with `test_bridge.py` on 2026-11-18, through the duck's own server with no Mac studio running; time from
the interruption until camera, ToF and microphone all deliver changing data again (`docs/bridge_results.json`,
`docs/figures/bridge_recovery.pdf`):

| interruption | n | recovered | mean (s) | range (s) |
|---|---|---|---|---|
| bridge killed | 5 | 5 | 5.2 | 4.8 to 5.7 |
| camera reader killed | 5 | 5 | 2.3 | 1.9 to 2.6 |
| ToF reader killed | 5 | 5 | 2.4 | 2.0 to 2.7 |
| microphone reader killed | 5 | 5 | 2.5 | 2.3 to 2.7 |

After all 20 recoveries no process other than the bridge and its own readers held a device. Not yet measured:
start at boot (the login could not reboot the duck; `mode_install.sh` now grants that), a cable physically
unplugged and replugged, and the servos and IMU (servo power was off).

## Driving: the policies on the duck

The seven policies Duck Live drives with (walk and stand, run, sprint, sit and stand, jump, front flip, get up) run on
the duck itself. The page has two halves, switched in the top bar as on the phone app:

- **Setup**: the joints, calibration, gains and sensors.
- **Control**: the phone app's pad at the bottom of the page. A row of animations to scroll through, power and the
  speed slider (1 to 5), the stick (forward / back, sidestep), sit, run, jump, flip, and the turn slider; the chip under
  the bar shows what the pilot is doing, the speed it commands and the loop rate. Keys: arrows, Shift = run, S sit,
  Space jump, R flip, A / D speed. `http://127.0.0.1:8770/#control` opens straight into it.
  **Gentle walk** (the wave button, G; on by default when the pack has it): OpenMicroDuck's own walk and stand
  policies for the HD1910 in place of this project's walk policy, deployed as their README says (walk actions at
  0.7, leg goals low-passed). Simulated (`firmware/test_gentle.py`): leg goals move 3-4 deg a tick instead of 13-16,
  no fall with the hip pitch zeros 5 deg off (the other policy falls stepping back), about half the speed, capped at
  speed 3, no running. A jump from it lands in a lean the stand-up policy straightens (3 of 3 simulated). Not yet
  run on the duck. `policy_pack.py` packs the pair from an OpenMicroDuck checkout beside this repository.

The switch only changes what is on screen. Power starts the policies (pressed twice: the legs move) and, pressed twice
again, sits the duck down and lets every joint go limp; Shift-click is a dry run (it reads and computes, nothing
moves). Going back to Setup with the policies on does the same sit-and-let-go first. While the policies have the duck
a red stop button sits beside Power (key: Esc): one press ends the policy and lets every joint go limp at once, with
no sitting down first, so the duck drops where it is. The duck also stops a live run by itself, the same way, when
a joint pushes at 90 % of its stall load or more for 1.5 s without moving (against its stop; not while getting up,
jumping, flipping or kicking), or when the supply stays under 6.0 V for 1 s (`Drive.STALL_*`, `LOW_*` in
`duck_agent.py`); the reason shows where the panel says "Ready" and in the run's log.

| piece | file | what it is |
|---|---|---|
| pack | `policy_pack.py` -> `policies.npz`, kept on the duck in `/data` | the seven actors as 16-bit weights, 2.58 MB (the ONNX exports: 5.6 MB) |
| network | `policy_net.py` | the actor in numpy: no ONNX runtime on the duck |
| pilot | `duck_pilot.py` | which policy, what command: Duck Live's operator logic with only an IMU and joints |
| runner | `duck_agent.Drive` | 50 Hz on the bridge: read IMU and 14 joints, pilot, write 14 targets |

**Dry run** reads and computes and writes nothing. **Start** (pressed twice) drives the servos: torque on where each
joint is, one second of blending to the policy's target. **Stop** lets every joint go limp. Sticks not refreshed for
0.5 s count as released; ten ticks in a row without a full reading stop a live run.

Measured (`docs/policy_pack_results.json`, `docs/pilot_results.json`, `docs/figures/pilot_sim.pdf`), 2026-11-18:

- Pack against ONNX over a 32 s simulated scenario (1600 ticks): worst action difference 0.3 to 0.5 mrad for run,
  sprint, sit-stand, jump and flip, 5.7 mrad for walk (RMS 0.84 mrad). Closed loop with the pack: 0 falls, as ONNX;
  the duck ends 1.66 m from where ONNX took it, because a jump and a flip amplify any difference.
- Pilot in the simulator, 10 trials with random start and servo delay (walk, turn, run, sprint, sit, stand, back,
  sidestep, jump, flip): 8 without a fall; 2 falls, both stopping from a sprint (Duck Live's own benchmark: 4 falls in
  8 trials), each recovered by the walk policy. Walk 0.42 m/s for 0.40 asked, run 0.62 for 0.70, sprint 1.33; jump
  rise 24 to 28 mm; 10 of 10 flips end upright.
- On the duck, dry run: 49.5 Hz, 10.3 ms of each 20 ms tick used, about 7 % of ticks late, no missed reading.

Not yet done on the real duck: a live run. Open before it: the jump is timed by the clock (launch flag until 0.36 s,
the simulator's touchdown) because the duck has no foot contacts; the IMU's axes against the model's trunk frame and
the servo gains (the policies were trained at P 5) are not verified; the stand-up policy was not reached in the tests.

## Run log

Every policy run, live or dry, is recorded on the duck tick by tick (`run_log.py`, written by `duck_agent.Drive`):
`/data/runs/run_NNNN_<UTC time>.f32` (one row of 241 float32 per 20 ms tick, appended once a second by a
thread of its own) and `.json` (the columns, the calibration, the servos' P and D, the pack's SHA-256, how the run
ended). A run cut by a power loss keeps its rows up to the last second and has no end record.

| in a row | columns |
|---|---|
| the policy | `obs` (the 61 numbers given to the network), `action` (its 14 outputs), `role` and `state`, `cmd`, `target` (rad, after the head mix and neck limit), `goal` (ticks written; in a dry run, what would have been) |
| the joints | `pos` (ticks), `vel` (counts) as read for the policy; per servo with the beak as the 15th: `load` (-1000..1000, 0.1 % of stall: the servo's torque measure), `current` (counts), `temp` (deg C), `volt` (V), `status` |
| the IMU | `quat` (body, calibrated), `quat_raw` (the chip's), `gyro` (sensor axes) and `rate` (body axes), deg/s |
| the battery | `volt`; `run_log.battery` gives percent of charge from its median (low under load, as in Battery above) |
| the loop | `t`, `ms`, `late`, `missed`, `blend`, `stick`, `keys`, `clip`, `level`, `tilt`, `falls`, `cpu_temp`, `cpu_load` |

Load, current, temperature and voltage need a second bus read (registers 60-70 of the 15 servos, 255 reply bytes,
about 2.6 ms at 1 Mbit). It is made after the goals are written, so the policy's reading and its write are no later
than without the log, and it is skipped (NaN in the row) on a tick already past 14 ms. The log never stops a run: on
any error it stops recording and the status says why (`log_error`). The folder is kept under 500 MB
(173.5 MB per hour of driving), the oldest runs deleted first.

```bash
~/.venvs/microduck_live/bin/python firmware/run_log.py pull [host]   # new runs -> logs/duck_runs/ (not in git); host: the duck's SSH name, default microduck
~/.venvs/microduck_live/bin/python firmware/run_log.py list
~/.venvs/microduck_live/bin/python firmware/run_log.py show      # the newest run: rate, falls, tracking error, load, temperature, battery
~/.venvs/microduck_live/bin/python firmware/run_log.py plot      # docs/figures/run_<name>.pdf
~/.venvs/microduck_live/bin/python firmware/run_log.py csv
~/.venvs/microduck_live/bin/python firmware/run_log.py replay    # logged obs through the pack: the logged actions?
```

`run_log.load(path)` gives the columns as arrays (`run["obs"]`, `run["load"]`, ...) and the header as `run.meta`.

Measured with `test_run_log.py` on 2026-11-22 (`docs/run_log_results.json`, `docs/figures/run_log_test.pdf`): the real
drive loop, pilot and pack against a simulated servo bus on the Mac, 6 s each, dry, live, and live with the
beak's servo silent. In all three: one row per tick (315, 313, 314 rows), the logged
observation through the pack gives the logged action exactly (worst difference 0e+00 rad), the joint angles
in `obs` are the logged ticks through the calibration to 1e-07 rad, the goals are the logged targets to
0.50 tick (rounding), load, current and temperature are the bus's own, the silent servo's columns are
NaN, and the key press and the walk are in the log. With a log folder that cannot be made the run went on
(50 ticks in 1 s) and reported why. Filling a row costs 18 us on the Mac.

Not yet measured: anything on the real duck. The cost of the second bus read on its loop (expected about +2.6 ms
on a 10.7 ms tick, outside the read-to-write path) and how often it is skipped are the first things to read from
the first real run (`show`: `tick_ms_mean`, `late_pct`, `extras_read_pct`). The simulated bus has no physics, so
the figure's joint traces mean nothing about the duck. The pack holds no export names, so a run identifies its
policies by the pack's SHA-256 only. The current's scale is not published by Feetech (counts, as elsewhere here).

## Animations

The 27 emotion clips of Duck Live (`app/animations`: Pollen's 14 and the 13 originals) play on the real duck from the
row of animations at the top of the **Control** pad. The duck plays them by itself: the bridge (`duck_agent.Player`) runs the clip on
a 50 Hz thread, writing the head's four joints and the beak (servos 30-34) and playing the sound, so it is the same
from the Mac, from the phone's server, or with nobody connected. The legs are never written: they stay limp or held.
Seven clips also walk, jump, flip or sit in the simulator (orange dot); here they play their head, beak and sound
only. Pressing the clip that is playing stops it and lets the head go limp. A clip needs a calibrated duck.

A clip plays at once whether or not the policies are driving (Control). In Setup the bridge moves the head itself.
Under the policies the clip jumps in on top, as in Duck Live: the legs stay with the policy, which balances against
the moving head; the head's four joints are mixed into the runner's own targets (eased in over 0.5 s and out over
0.4 s, offsets kept to Duck Live's standing limits) and the beak and sound are played beside it.

The clips live on the duck, on its always-writable partition (`/data/animations`), so they survive power cuts and
the read-only lock. `anim_pack.py` builds the pack and a Mac studio sends it when it connects, only if the duck's
differs (compared by SHA-256):

| | in the repo | on the duck |
|---|---|---|
| motion, 27 clips, 98.3 s | 257 kB (keyframe JSON, 50 ms steps) | 31 kB (head and beak only, redundant keyframes dropped) |
| sound | 8.23 MB (16-bit 48 kHz WAV) | 2.11 MB (8-bit mu-law, 24 kHz) |
| sent over the link | | 0.74 MB (zip) |

Measured on the real duck with `test_anim.py` on 2026-11-18 (`docs/anim_results.json`,
`docs/figures/anim_tracking.pdf`), servos 30-34 read 18 times a second while the clip plays:

| clip | length (s) | largest commanded swing (deg) | tracking error, RMS (deg) | request to motion (s) | off rest at the end (deg) |
|---|---|---|---|---|---|
| yes | 1.4 | 40.1 | 1.59 | 0.12 | 0.65 |
| hello | 2.6 | 34.4 | 0.83 | 0.14 | 0.14 |
| curious | 2.9 | 45.8 | 2.22 | 0.12 | 0.75 |

The worst single samples (6 to 23 deg) fall on the fastest moves, where a 50 ms sampling gap is itself a large
angle. Only these three clips were measured; the other 24 were not played by the test. Not checked: whether the
beak opens the right way on this duck, and head yaw (none of the three clips turns the head).

## Sensors

The studio connects to the duck by itself: every four seconds it looks for the duck on the Wi-Fi and, once it
answers, starts the agent there. If the duck drops off it reconnects when it is back. **Duck** in the top bar switches
this off (and on again). The link is to the duck's own computer over SSH (host alias `microduck` in `~/.ssh/config`,
key login). The studio copies `duck_agent.py` to `/tmp` there, runs it, and reads it through an SSH tunnel; the agent
listens on the duck's loopback only, needs no root and installs nothing. Closing the connection stops it.

The dock on the left has one button per sensor, and each sensor is also a part of the 3-D duck that lights up like a
servo housing (the lens, the speaker, the HAT board for the microphone; a small chip for the ToF and IMU, which have
no part in the model). Click either to turn
it on: its window opens in the dock and it draws into the scene. Colours match the servos: green = present,
red = missing, grey = duck not connected, blue = on.

| Sensor | Window | In the 3-D scene | On a real duck |
|---|---|---|---|
| Camera (IMX219) | live picture, 320 × 240 | the picture on the camera's view frustum (62° wide) | `v4l2-ctl` raw NV12 frames, converted in the page |
| ToF (VL53L5CX / L8CX) | 8 × 8 distance grid, nearest distance | 64 tiles at the measured distances (45° field), warm = near | ST's driver, built on the duck from `tof/` (`tof/build.sh`); the sensor goes on the HAT socket marked **IO2/3** (I2C3) |
| IMU | horizon; roll, pitch, yaw | the whole duck turns to the IMU's orientation | `imu_to_servo` board on the servo bus, ID 200 (gyro + quaternion at register 124) |
| Mic | waveform, level in dBFS | the HAT board glows with level | HAT codec TLV320AIC3104 on I2C3, set up from user space (the image has no driver); MIC3R → right channel |
| Speaker | Quack, Greet, Coo, Peck, Ask, Alarm: a random variant each | – | same codec's line outputs; plays the duck's voice bank (`duck_voice.py`, 64 sounds in `~/microduck/sounds`) |

Sensor positions come from the model (Pollen's `microduck_rl` MJCF): the `head_camera`, `tof` and `imu` sites, the
`speaker` part, and for the microphone the centre of the robot HAT board (`elec_rpi_robot_hat_pcb`), which carries
the MEMS microphone. Where on that board the microphone sits is not in the model. Both lookers are drawn facing +x from the standing pose; they do not follow the head joints yet.

**Servos through the duck.** When the servos are wired to the duck's own computer (the HAT, UART `/dev/ttyS2`) and
not to a USB adapter on the Mac, the port list gains a `duck` entry: packets then travel through the agent, and Scan,
Set ID, the live plots and the rest work as with an adapter. The duck's user must be allowed to open the port:
`sudo usermod -aG dialout radxa` on the duck, then reboot. Checked only against a fake servo on a pseudo-terminal
(with and without the transmit echo a half-duplex adapter produces), not on the duck.

### Faces: collecting a person's pictures

The **Faces** button in the dock (last one) collects the pictures the duck needs to tell people apart. Type a name,
press Start, look at the duck: it asks for seven head poses (straight, left, right, chin up, chin down, 40 cm, 1 m)
and keeps three pictures of each, 21 in about a minute. The computer says each pose aloud and the duck pecks at
every picture it keeps. A frame is kept only when the middle of the picture is neither dark nor burnt out and has
held still. The pictures stay on the computer the studio runs on, in `firmware/faces/<name>/<nnn>_<pose>.png`
(upright, 240 × 320; the folder is not in git). A name's chip fills the field to add more; its × (pressed twice)
deletes that person's pictures.

**Recognise** (the button under the names) is the demo: four times a second the frame goes to the studio, which
finds every face in it (YuNet), turns each into SFace's 128 numbers and compares them with the collected pictures;
the picture shows a green box with the name, or an orange one with "?" when nobody matches (cosine under 0.363,
OpenCV's threshold for this model).

The work is shared with the duck, following what each step costs on its processor (`face_bench.sh`, one core:
finding the faces 73 ms a frame, the print 348 ms a face; `docs/face_bench_results.json`):

| where | file | what it does |
|---|---|---|
| duck | `duck_faces.py`, a child of the agent (GET `/faces`) | finds the faces, 4 times a second, on one core at low priority; sends each one cut out as a JPEG (2.5 to 19 kB) with its landmarks. Runs only while somebody asks; stops 3 s after |
| this computer | `studio.py` `face_seen` | straightens each cut-out, turns it into a print, names it from the collected pictures |

The window's heading says which way is in use: "Duck finds, computer names", or "Computer only" when the duck's
half cannot run (hover the text for the duck's reason), in which case the whole frame is sent and this computer does
both steps, as in the first version. The duck's half needs an OpenCV on the duck (`face_bench.sh` leaves one in
`~/microduck/facebench/lib`) and the detector's model, which the studio sends with the agent when it is in
`firmware/faces/`.

Both need OpenCV 4.8 or newer in the studio's Python (`pip install opencv-python-headless`; Ubuntu 22.04's 4.5.4
cannot load the models) and, in `firmware/faces/`, `face_detection_yunet_2023mar.onnx` and
`face_recognition_sface_2021dec.onnx` from OpenCV's model zoo. With them, collecting also refuses a frame with no
face in it or a face under 32 px wide. Without them the studio prints `faces: no face check` once, collecting keeps
every frame that passes the checks above, and Recognise says what is missing.

Tested 2026-12-04 with OpenCV 5.1.0: the routes over HTTP against the mock studio; two public photos of two people
enrolled, both named in a third photo of them together (0.77, 0.95), two strangers refused (0.12, 0.22); the page's
collecting and recognising sequences in a simulated page. The shared way, on this computer with a stand-in for the
duck's camera (14 of the collected pictures as NV12 frames, through the agent's own `Pipe` and `duck_faces.py`): the
same person and box as the computer-only way, score 0.94 to 0.99 against 1.00 for the identical picture (the
cut-out's JPEG). Not yet tested: the shared way on the duck itself, and the page in a browser with these changes.

### Greeting by name

Faces window, **Greet**: the duck says hello, aloud and by name, to somebody it knows who comes into sight
("Good evening, Alex. Welcome back."), after its own greeting sound. It uses the shared recognition above: the duck
looks twice a second (`duck_faces.py`), this computer names the faces and decides (`studio.py` `greet`, `_greet`).
A name counts when 3 of the last 5 looks agree, so one false match greets nobody; the same person is greeted again
only after two minutes out of sight (`GREET_AFTER`), and not in the middle of a conversation. Switching Greet off
and on forgets who was greeted. While it is on, the conversation's model is told who is in front of the duck. The
studio must be running; the duck's camera and face finder then run all the time, on a board that idles hot.

Tested 2026-12-05 with scripted sightings on the desktop: no greeting for nobody, a stranger, or a single-look
match; one greeting when a known person stays; none while they stay; "welcome back" after the absence; two people
greeted in turn; none in mid-conversation. Not yet tested on the duck.

### Wake word: "Hey Daisy"

The duck listens for its phrase by itself; understanding what is said after it is the computer's job (not built yet).

| where | file | what it does |
|---|---|---|
| duck | `duck_ears.py`, a child of the agent | the one reader of the microphone: level and waveform for the Mic window, a streaming keyword spotter (sherpa-onnx, k2's 3.3 M-parameter English zipformer; the phrase is given as text, nothing is trained), and after the phrase a recording of the request |
| duck | the agent: `POST /hear/1`, `/hear/0`, `GET /clip` | listening on or off, remembered across restarts; the last request as a WAV file |
| computer | `voice_setup.sh [host]`, once per duck | downloads the model (17 MB, into `firmware/voice/`, not in git), sends the duck its four files and installs the engine in `~/microduck/voice/lib` with pip |

**Gain** in the Mic window is the microphone amplifier in the duck's audio chip, 0 to 59.5 dB, set at once and
remembered by the duck (`~/microduck/voice/mic_db`; the agent's `POST /micgain/<dB>`). The agent now starts at
32 dB where the chip's set-up had 20 dB, at which a voice had to be right at the duck. More gain brings the room
up with the voice: what counts is how far speech stands above the quiet in the level readout (10 dB or more), and
that a close voice does not distort. With the kernel's codec driver it is the mixer control "PGA Capture Volume";
without it, registers 15 and 16. Tested 2026-12-05 against stand-ins for both; not yet on the duck.

In the studio: Mic window, **Wake word**. The button turns green with the phrase, red while the duck records what
follows, and ▶ plays the last recording back. A request is kept from 1.5 s before the phrase until 0.9 s of quiet
(10 s at most) as `~/microduck/voice/heard.wav`, 16 kHz mono. Another phrase: its word pieces in
`~/microduck/voice/keywords.txt` on the duck (the model's `bpe.model` and sentencepiece give them).

Tested 2026-12-04 on the desktop only, with synthetic speech (`docs/wake_word_results.json`): 103 of 108 spoken
phrases caught and none of 218 near misses ("Hey David", "lazy dog", "daisies", "Hey Siri") taken for it, across
three voices, three speeds, quiet and noisy; `duck_ears.py` on a 34 s synthetic microphone recording heard 3 of 3
and kept the three requests. Not yet tested: on the duck, with its microphone, with a real voice, or the page in
a browser. Listening took 1.1 % of a desktop core; on the duck `voice_setup.sh` prints the share it measures.

### The duck's speaking voice

`duck_talk.py`, on the computer: a text becomes speech, shaped. The default (back to it on 2026-12-05) is Daisy,
the duck voice: Piper's voice "amy" with **Pitch** 1.45 (played faster: higher, a smaller mouth), **Rasp** 0.5
(loudness chopped about 70 times a second), **Beak** 0.3 (the band a quack is loudest in raised, the low end
removed) and the duck's own quack before or after a sentence now and then (**Quacks** 0.35). The calm assistant
tried in between is still on the controls: voice "alan", pitch 1, rasp 0, beak 0, **Sheen** 0.4 (the voice faintly
doubled a few milliseconds later, a small bright room, a little more presence), quacks 0.15. Either way it is a
stock synthetic voice shaped by these steps: not made from, and not imitating, any recording of a character or an
actor.

In the studio: Speaker window. Type a text; **Say** plays it on the duck (the agent's `POST /speak`: the speech made
here, the quacks from the duck's own bank), **▶** on this computer. The voice and the six sliders are remembered
(`firmware/voice/talk.json`) and are what the duck will answer with later. While the duck speaks its ears do not
listen. From a terminal: `python firmware/duck_talk.py "Hello, I am Daisy." out.wav --pitch 1.6`.

**Volume** at the top of the Speaker window, 0 to 100, is how loud everything the duck plays is (its own sounds,
the animations', what it says); the duck remembers it (`~/microduck/volume`, the agent's `POST /volume/<n>`) and
quacks at the new level when it is moved. It scales the samples before they reach the sound card, with the square
of the setting: 100 is the card's full scale, 70 (the default) half of it, which is what the duck always played at.
Tested 2026-12-05 on the scaling alone; not yet on the duck.

The beak moves with the words: while the agent plays a speech it opens the beak's servo (34) as far as the sound
is loud at that moment, 25 times a second, up to the animations' 0.42 rad, shut between words and at the end, and
leaves the servo as it found it (held or limp). Only that servo, inside its calibrated range; not without a
calibration, in Run mode, during a calibration, or while an animation has the head. Tested 2026-12-05 against a
simulated servo (a 3.4 s sentence: 90 moves, opening 0 to 0.42 rad, shut 24 % of the time, following the loudness
with a correlation of 0.72); not yet on the duck.

Needs `piper-tts`, numpy and scipy in the studio's Python; the voice (`en_US-amy-medium`, 64 MB) is fetched into
`firmware/voice/` on first use.

The assistant voice, with and without sheen, deeper, and with quacks: one three-sentence text, heard word for
word by a small speech recogniser (Whisper tiny) in all six variants. The first duck voice, six sentences, the
same recogniser as the listener:

| setting | pitch, rasp, beak | voice pitch | words understood |
|---|---|---|---|
| ordinary voice | 1.0, 0, 0 | 202 Hz | 53 of 56 |
| gentle | 1.3, 0.3, 0.4 | 260 Hz | 50 of 56 |
| default until 2026-12-04 | 1.45, 0.5, 0.6 | 294 Hz | 49 of 56 |
| **default** (less beak, chosen by ear) | 1.45, 0.5, 0.3 | not measured | not measured |
| strong | 1.7, 0.8, 0.9 | 340 Hz | 22 of 56 |
| extreme | 2.0, 1.0, 1.0 | 408 Hz | 7 of 56 |

A 4.3 s answer took 1.8 s to make (the first one loads the voice) and is 365 kB on its way to the duck. Not yet
tested: by ear, on the duck's speaker, or the sliders in a browser. People follow a distorted voice better than a
small recogniser does, so the table is a floor, not a verdict on how it sounds.

### Conversation

Say "Hey Daisy, what time is it?" and the duck answers. Each part runs where it fits:

| step | where | file |
|---|---|---|
| wake word, recording the request | duck | `duck_ears.py` |
| speech to text (Whisper base.en, sherpa-onnx, on the processor) | computer | `duck_chat.py` `listen` |
| the answer (a model served by Ollama at 127.0.0.1:11434) | computer | `duck_chat.py` `think` |
| the answer in the duck's voice | computer, played on the duck | `duck_talk.py`, the agent's `POST /speak` |
| the loop that joins them | computer | `studio.py` `chat`, `_chat`, `_answer` |

In the studio: Mic window, **Conversation**. The button shows where it is (listening, hearing, understanding,
thinking, speaking, go on), the lines under it what was said, and the field below asks in writing instead of
aloud. It switches the wake word on. The request is recorded after "Hey Daisy", in one breath or after a pause
(the duck waits five seconds, silently), and the duck coos when it has it. The phrase is cut from the recording
where a pause follows it, and dropped from the words otherwise. After each answer the duck listens on for six
seconds (`GO_ON`): a further question needs no "Hey Daisy"; with nothing said it goes back to waiting for the
phrase. In that time one word alone, or what Whisper writes for noise, is ignored without a sound. While the duck
speaks it does not listen. The model only talks: nothing it says moves the duck.

Needs on the computer: Ollama with a model pulled (`ollama pull llama3.2`), and `sherpa-onnx` and `piper-tts` in
the studio's Python. Whisper (200 MB) is fetched into `firmware/voice/` on first use. Optional
`firmware/voice/chat.json`: `{"model": ..., "stt": "small.en", "system": "who the duck is", "owner": "Alex",
"people": {"Alex": "a man: address him as Alex or sir"}}`. The model is told not to guess whether somebody is
a man or a woman and to use a name instead of "sir" or "ma'am" unless `people` says what suits them; it is told
about the people the duck sees when Greet is on, and about the owner otherwise.
`python firmware/duck_chat.py "Who are you?"` checks Ollama on its own.

**Gestures.** The model also chooses one of the duck's emotion clips for each answer: it is told the clips by name
with when each fits, writes one as a tag in front of its answer (`[laugh] ...`), and the studio takes the tag off,
says the rest and plays that clip on the duck while it speaks, without the clip's own sound and without its beak
(the speech has both). Asked to dance, sing or play dead, it picks that clip. With the policies driving, a clip
that jumps, flips or sits down is played only when the request names it (`duck_chat.WHOLE_BODY`); chosen as a mood
it becomes a head-only one (happy -> excited). While the policies drive, it can also be asked to sit down, stand up, jump,
flip or kick: the model answers with that tag (`[sit]`) and the studio presses the pilot's key, but only when the
request itself contains the word (`duck_chat.ACTIONS`); with the policies off the model is told its legs are off.
`"gestures": false` in `chat.json` switches this off. Tested with a
stand-in for the model (tag forms, the swap, the history); not yet with Ollama or on the duck.

Works on the duck with a real voice and an Ollama model since 2026-12-05, spoken from close to it. The version
with the phrase cut off and the six seconds of listening on is tested on the desktop only, with synthetic speech fed
in at real speed: eight of eight requests understood word for word over two sets of sentences (after the phrase
with a pause, in one breath, after the phrase alone, and without the phrase after an answer), nothing recorded
for speech once the six seconds were over, and noise in those six seconds answered with silence.
Earlier, 2026-12-04, with stand-ins (synthetic speech, a stand-in duck, a stand-in Ollama): the ears on
four scripted cases (one breath; phrase, pause, request; phrase and nothing; a short request); Whisper word for
word on four of five requests in 0.1 to 0.6 s (the name once as "Desi", which the request still drops); three
spoken exchanges and one written through the whole loop, with the earlier exchanges passed on to the model; a
model's markdown, emojis and hidden reasoning removed before speaking; Ollama absent reported in the log.

### Setting up a freshly flashed duck

For the JoyandAI first-version image on a Radxa Zero 3W with the Zero Robot HAT (logins `radxa`/`radxa`,
`rock`/`rock`). Everything the sensors need, in order; each step is run once and survives reboots.

| Step | Command | Why |
|---|---|---|
| Wi-Fi (card in the Mac) | `sudo bash firmware/sd_wifi.sh` | writes the network to the card's `config` partition; the duck joins it on first boot |
| SSH key | `ssh-copy-id rock@radxa-zero3.local`, and a `Host microduck` entry in `~/.ssh/config` | the studio logs in without a password |
| Servo port, runtime sockets | `sudo usermod -aG robot,dialout rock` | `/dev/ttyS2` is `root:dialout`; the runtime's sockets are `root:robot` |
| I2C3 on header pins 3/5 | `sudo cp /boot/dtbo/rk3568-i2c3-m0.dtbo.disabled /boot/dtbo/zz-i2c3-m0.dtbo && sudo u-boot-update` | the HAT's audio codec (0x18) and ToF socket (0x29) are on I2C3; the image's `rk3568-i2s3-m0` overlay switches it off, so the copy must sort after it |
| Setup / Run switch, camera | `sudo bash /tmp/mode_install.sh` (copy `firmware/mode_install.sh` over first), then reboot | lets the studio pause the runtime; switches `mediad` off, which otherwise breaks the camera at every boot |

Everything else is done by the studio when it connects: it copies the agent and the voice synth, builds the ToF
reader (`tof/build.sh`), renders the voice bank, and programs the audio codec.

**Setup / Run.** The duck's own runtime (`robotd`, `tofd`) holds the servo bus (exclusively) and the ToF ranger.
The switch in the top bar pauses it (**Setup**: the studio has the servos, IMU and ToF) or starts it again
(**Run**). Connecting the `duck` servo port switches to Setup by itself. The runtime starts at every boot, so a
freshly booted duck is in Run. Pausing the runtime makes a standing duck go limp.

**What broke, and the fix for each** (all found on the real duck):

| Symptom | Cause | Fix |
|---|---|---|
| Speaker silent, microphone constant | no kernel driver for the TLV320AIC3104; only a "dummy" I2S card | `duck_agent.Sensors.codec` programs the codec over I2C (clock from BCLK through the PLL, DACs to line out, MIC3R to the right ADC); both streams 32-bit |
| Codec and ToF absent from every bus | I2C3 disabled by the I2S overlay | the `zz-i2c3-m0` overlay above |
| IMU absent | it is not on I2C: it is the `imu_to_servo` board, ID 200 on the servo bus | read register 124 (gyro + quaternion) through the bus |
| Servos unreachable | port permission; then the runtime holding the port | `dialout` group; Setup mode |
| ToF never produces a frame after the runtime has used it | a sensor that already has its firmware rejects a second upload for 60 s | `tof/main.c` ranges first and uploads only if no frame arrives |
| Camera: green noise at 0.1 fps, or bright bands | `mediad` leaves the sensor in a mode the ISP mishandles; stopping it does not undo that | `mediad` disabled; the camera then boots in its default mode (measured: 11 frames/s to the studio, clean) |
| Camera picture sideways | the sensor is mounted on its side | the page turns it a quarter turn clockwise |
| Board drops off the network | under-powered: a Mac USB port or an empty pack cannot hold it up | 5 V / 2 A or more on the `OTG` port; a steady (not blinking) LED means it has not booted |
| Studio connects, then loses the duck | the agent announced itself before it was listening; two studio copies killing each other's tunnel | announce after bind; a new `studio.py` takes over from an old one |

Measured on this duck in Setup mode: 15 servos answering at 16 readings/s over Wi-Fi, IMU live, ToF 13 frames/s
(VL53L5CX), camera 11 frames/s, a quack raising the microphone from -56 to -11 dBFS, pack at 8.0 V (83 %).
Not yet done on the real duck: joint calibration, the USB-cable link (`radxa-ncm` is enabled but fails to start),
and the three-way network setup in `net_install.sh`.

## Gains vs. responsiveness (measured)

`step_response.py` steps one servo ±10° under a grid of gains (RAM only, restored afterwards) and writes
`docs/figures/servo_step_response.pdf` + `docs/servo_step_response.json`. One unloaded HD1910 (ID 22), 7.6 V, one
step per setting, ~1400 Hz sampling:

| P / D | time to 90 % | overshoot | settled within 5 % |
|---|---|---|---|
| 5 / 20 (replica) | 261 ms | none | 345 ms |
| 10 / 20 | 124 ms | none | 170 ms |
| 20 / 20 | 51 ms | none | 56 ms |
| 32 / 40 (factory) | 35 ms | 4 % | 37 ms |
| 50 / 40 | 31 ms | 18 % | 63 ms |
| 80 / 40 | 30 ms | 27 % | 85 ms |

Above P ≈ 32 the servo is speed-limited: no faster, only more overshoot. The policies were trained with P 5.

## Which duck

The studio talks to the duck named `daisy` in `~/.ssh/config` unless told otherwise. The gear beside **Duck** takes
another one: its address as for `ssh` (`duck@192.168.1.20`, a name, an alias) and, the first time, its password.
The password is used once, to put this computer's SSH key on the duck (the key `ssh` would offer for that host,
else `~/.ssh/id_ed25519`, made if there is none); it is not kept, and every later connection uses the key. The
address is remembered in `firmware/voice/duck.json`. A new duck's host key is accepted as found. Tested with a
stand-in for `ssh` (the password reaches it through `SSH_ASKPASS`, never the command line; a second run adds no
second key; a wrong password and a malformed address are refused); not yet against a real duck.

## Calibration

**Calibrate** (top bar, needs all 15 servos) records where the duck's home pose is, so every joint angle and limit
is measured from the real mechanism instead of from an assumed 2048.

1. Press **Calibrate**: every servo goes limp. Lay the duck flat on its back and pose it by hand at home: every
   joint at the model's zero pose (shins in line with the trunk, soles square to them, thighs slanting back to the
   knees, head straight, beak closed), which is the pose the 3-D duck shows.
   A printed tray does the posing: `cad/calibration_jig/out/calibration_jig.stl` (or `_body` + `_head`, two pieces
   with a dovetail, for beds under 250 mm). The duck lies in it on its back with both heels, both knees (the back of
   the thighs), the back of the trunk shells and the back of the head in their seats, which fixes all 14 joints at zero; on a level table it is also
   the "on its back, beak straight up" pose of the IMU calibration. `cad/calibration_jig/build_jig.py` builds it
   from OpenMicroDuck's printed parts and says in its header what each pocket touches.
2. Switch **Hold** on: every joint holds where it is. Click a joint and trim it with the slider or the ‹ › buttons
   (0.2° a step, at most ±22° from where it was caught). A joint's own torque switch releases just that joint to
   move it by hand again.
   If a joint cannot be trimmed, its home pose sits at the end of the servo's encoder (within 400 ticks of 0 or
   4095), where the servo cannot move both ways. The studio names such joints; select one and press **Zero**
   (Feetech offset calibration: the present position will read 2048), then switch its torque back on.
3. **Save**. Each joint's present servo position becomes its zero, the IMU's mounting rotation is taken from the
   same pose (a duck on its back has its nose pointing up), and the torque is released. **Cancel** changes nothing.

**Live pose.** Once a calibration is saved, the 3-D duck takes the real joints' angles: every state update (8-16
a second over Wi-Fi) each calibrated joint's angle is applied to the model, and the ID tags, sensor parts and
overlays move with it. `bake_duck.py` stores, for every part, the chain of joints that carries it; the page poses
a chain as the product, trunk first, of each joint's rotation about its baked zero-pose axis. While calibrating,
the model stays at home, as the target to match. The beak (34) has no joint in Pollen's model, so `bake_duck.py`
adds one the way the Duck Live app draws it: the two lower-beak meshes turn about the beak servo's axis, positive =
open. The iOS app does the same from the `jaw` entry in `duck.bin`.
Joint directions are still kissqy's, unmeasured: a joint that turns the wrong way on screen has the wrong sign.

The IMU can also be re-levelled alone: stand the duck upright on a level surface and press **Level** in the IMU
window. Hold the duck still for either; a reading with more than 3°/s of rotation is refused.

The result is one file, `~/microduck/calibration.json` on the duck, with a copy at `firmware/calibration.json`:
per joint `{name, id, zero_raw, direction, min_rad, max_rad, calibrated}` (the kissqy `hardware.json` fields) and
`imu.mount`, a quaternion. Joint angle = (ticks - zero_raw) x 360/4096 x direction. Only Save and Level write it;
the studio reads it when it connects to the duck and never changes it otherwise. After calibration the slider's
limits are the model's joint range about the calibrated zero and the card shows the joint angle.

IMU maths: the chip reports q_raw (sensor to its own gravity-aligned world). With the body at a known orientation
q_pose, mount = q_raw^-1 x q_pose, and from then on body orientation = q_raw x mount. Roll and pitch are absolute;
yaw has no reference and drifts.

Directions (`direction`) start as kissqy's and are not measured; with a zero-pose home they do not affect the
zeros, only which way positive angle runs. **Flip**, in a calibrated joint's card, reverses one: use it when the
joint on screen turns the opposite way to the real one. The choice is stored in the calibration and kept when
the duck is calibrated again. Checked against the mock only; no real duck has been calibrated yet.

