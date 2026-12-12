#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export PYTHONUNBUFFERED=1

train() {
  local name=$1; shift
  if [[ -f runs/$name/results.json ]]; then echo "[skip] $name"; return; fi
  mkdir -p runs/$name
  $PY -m scripts.train_allo --run.name $name "$@" > runs/$name/log.txt 2>&1
  echo "[done] $name"
}

# sensitivity to c: spirals, one seed
for c in 1 30 300 3000; do
  train sens_c$c --data.name spirals --allo.graph-coef $c --run.seeds 0
done

# datasets
train spirals    --data.name spirals --allo.graph-coef 300 --run.steps 15000
train moons      --data.name moons   --allo.graph-coef 200 --run.steps 15000
train circles    --data.name circles --allo.graph-coef 400 --run.steps 15000
train coil20     --data.name coil20  --allo.graph-coef 25  --run.steps 20000 --allo.d 20
train fmnist     --data.name fmnist  --allo.graph-coef 50  --run.steps 20000 --allo.d 15
train mnist      --data.name mnist   --allo.graph-coef 50  --run.steps 20000 --allo.d 15
