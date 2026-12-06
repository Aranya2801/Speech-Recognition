#!/usr/bin/env bash
# Reproduces every number in the README. On a 2-core laptop CPU this takes
# roughly 5 hours; the two queues run side by side with one thread each.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/fsdd}
bash scripts/fetch_fsdd.sh "$DATA"

train_eval() {  # config, extra overrides...
  local cfg=$1; shift
  local name
  name=$(python -c "import yaml,sys; print(yaml.safe_load(open('$cfg'))['name'])")
  for ov in "$@"; do case $ov in name=*) name=${ov#name=};; esac; done
  mkdir -p "runs/$name"
  python -m speechrec.train "$cfg" --data "$DATA" --threads 1 --out "runs/$name" --set "$@" > "runs/$name/train.log" 2>&1
  python -m speechrec.evaluate "runs/$name/best.pt" --data "$DATA" --threads 1 > "runs/$name/eval.log" 2>&1
}

queue_a() {
  train_eval configs/bigru_mct.yaml
  train_eval configs/bigru_clean.yaml
  train_eval configs/conformer_mct.yaml
  train_eval configs/bigru_matched.yaml
  for spk in george jackson lucas; do train_eval configs/loso.yaml "split=speaker:$spk" "name=loso_$spk"; done
}
queue_b() {
  train_eval configs/gru_mct.yaml
  train_eval configs/bigru_sa.yaml
  train_eval configs/gru_mct.yaml train.epochs=30 name=gru_mct_long
  train_eval configs/loso.yaml   # bigru_short, the control for the held-out-speaker runs
  for spk in nicolas theo yweweler; do train_eval configs/loso.yaml "split=speaker:$spk" "name=loso_$spk"; done
}

queue_a & queue_b & wait
python scripts/spike_timing.py runs/bigru_clean/best.pt runs/bigru_mct/best.pt runs/conformer_mct/best.pt runs/gru_mct/best.pt runs/gru_mct_long/best.pt
python scripts/make_report.py
