#!/usr/bin/env bash
# Train the walking policy for the plain Microduck replica (no prop pods, HD1910 servos) in flying_duck's
# training environment: mjlab + microduck_rl, conda env "flying-duck". The tasks are in scripts/mjlab_nowings.
#
# usage: scripts/train_walk_nowings.sh [--flat] [--no-backlash] [--envs N] [--iters N] [--name NAME] [--wandb]
#                                      [--play [run dir]] [-- extra mjlab train/play arguments]
#   default       Mjlab-Velocity-Rough-Backlash-MicroDuck-HD1910, 4096 robots, the recipe's own iteration budget
#   --flat        flat ground only            --no-backlash   without the +-1 deg gear play model
#   --envs N      number of robots (4096 wants ~24 GB of GPU memory; on 8 GB use 1024, or 512 if it stops with
#                 "Failed to allocate")
#   --iters N     PPO iterations              --name NAME     run name suffix (default: nowings)
#   --play [run]  play the newest (or the given) run instead of training; exports the ONNX next to the checkpoint
#
# Logs and checkpoints: logs/rsl_rl/<experiment>/<date>_<name>/ in this repository, a checkpoint every 250
# iterations. Watch with: tensorboard --logdir logs/rsl_rl
# Long run: start it in tmux, or  nohup scripts/train_walk_nowings.sh > logs/train_walk_nowings.out 2>&1 &
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FD="${FLYING_DUCK_DIR:-$HOME/personal_projects/flying_duck}"
PY="${PYTHON:-$HOME/mambaforge/envs/flying-duck/bin/python}"
[ -x "$PY" ] || { echo "python of the flying-duck env not found: $PY (set PYTHON)" >&2; exit 1; }
[ -d "$FD/third_party/microduck_rl/src" ] || { echo "flying_duck not found at $FD (set FLYING_DUCK_DIR)" >&2; exit 1; }

terrain=Rough; backlash=-Backlash; envs=4096; iters=""; name=nowings; logger=tensorboard; mode=train; run=""
while [ $# -gt 0 ]; do
  case "$1" in
    --flat) terrain=Flat ;;
    --no-backlash) backlash="" ;;
    --envs) envs="$2"; shift ;;
    --iters) iters="$2"; shift ;;
    --name) name="$2"; shift ;;
    --wandb) logger=wandb ;;
    --play) mode=play; case "${2:-}" in ""|-*) ;; *) run="$2"; shift ;; esac ;;
    -h|--help) sed -n 2,16p "$0"; exit 0 ;;
    --) shift; break ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
  shift
done
task="Mjlab-Velocity-${terrain}${backlash}-MicroDuck-HD1910"

# this repo's tasks, then flying_duck's own sources (its env's editable installs may point at an old checkout)
export PYTHONPATH="$ROOT/scripts/mjlab_nowings:$FD/third_party/microduck_rl/src:$FD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
cd "$ROOT"
mkdir -p logs

if [ "$mode" = play ]; then
  if [ -z "$run" ]; then
    run="$(ls -td logs/rsl_rl/*/*_"$name" 2>/dev/null | head -1 || true)"
    [ -n "$run" ] || { echo "no run named *_$name under logs/rsl_rl" >&2; exit 1; }
  fi
  ckpt="$(ls "$run"/model_*.pt | sort -t_ -k2 -n | tail -1)"
  echo "play $task  checkpoint $ckpt"
  exec "$PY" -c 'import duck_nowings; from mjlab.scripts.play import main; main()' "$task" \
    --checkpoint-file "$ckpt" "$@"
fi

echo "train $task  envs $envs  iterations ${iters:-recipe default}  run $name  logger $logger"
exec "$PY" -c 'import sys, duck_nowings; from mjlab_microduck.train_cli import main; sys.exit(main())' "$task" \
  --env.scene.num-envs "$envs" ${iters:+--agent.max-iterations "$iters"} --agent.save-interval 250 \
  --agent.run-name "$name" --agent.logger "$logger" "$@"
