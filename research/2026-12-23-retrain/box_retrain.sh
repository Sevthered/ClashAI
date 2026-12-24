#!/bin/bash
# 2026-12-23 retrain chain on the GPU box (nohup). Corpus rebuild -> data -> d256x6 -> X-Bow fine-tune -> tests -> panel.
# Every step stops the chain when it fails. Log: logs/rebuild/chain.out
# Safe to start again after the box went down: finished steps are skipped, training continues from its last state file.
cd ~/clashai || exit 1
export ROYALE_RUNTIME=unpinned-linux
P=.venv/bin/python; C=scratchpad/gauntlet/ext/corpus_il2; L=logs/rebuild; V3=xbow30/data/pipeline/s1_dataset.npz
OLD=logs/gen/gen_sweep_d256x4_s0.pt
die() { echo "CHAIN FAILED: $1 $(date)"; exit 1; }
quiet() { # the box is shared: start heavy work only after 5 minutes without a PDF conversion
  local q=0; while [ $q -lt 5 ]; do
    if ps -eo comm=,args= | grep -E "^(python|mineru|pdf2wiki)" | grep -qE "mineru|pdf2wiki"; then q=0; else q=$((q+1)); fi; sleep 60
  done; }
exec 9> $L/chain.lock; flock -n 9 || { echo "chain already running"; exit 1; }
echo "== chain start $(date)"
until [ -f $L/corpus.done ]; do sleep 30; done
for s in all parent; do [ "$($P -c "import json; print(json.load(open('$L/$s.json'))['written'] > 100000)")" = True ] || die "corpus $s"; done
if [ ! -f $L/data.done ]; then
quiet
echo "== data $(date)"
nice $P -m pipeline.dataset_gen --corpus $C/all $C/parent --out data/gen/gen2_ws80.npz --grid floor --wait-stride 80 --workers 12 \
  --truth --body-names --sample 40000 --late-extra 50000 --ref-deck xbow30 --v3val-npz $V3 > $L/gen2.json 2> $L/gen2.log || die "generalist data"
nice $P -m pipeline.dataset_gen --corpus $C/all $C/parent --out data/gen/xbow30_2_ws80.npz --grid floor --wait-stride 80 --workers 12 \
  --truth --body-names --ref-deck xbow30 --only-ref --v3val-npz $V3 --vocab-from data/gen/gen2_ws80.json > $L/xbow2.json 2> $L/xbow2.log || die "X-Bow data"
$P -c "
import json
for f in ('gen2_ws80','xbow30_2_ws80'):
    m=json.load(open(f'data/gen/{f}.json')); print(f, m['replays'], m['truth'], m['skipped'], {k: m['stats'].get(k) for k in ('rows_before_truth','rows_truth_cut')})"
touch $L/data.done
fi
if [ ! -f logs/gen2/final_gen_d256x6_s0.json ]; then
echo "== train $(date)"
$P -m pipeline.train_gen --data data/gen/gen2_ws80.npz --out-dir logs/gen2 --tag d256x6 --seed 0 --d 256 --layers 6 --d-c 64 \
  --bs 512 --lr 3e-4 --epochs 12 --amp bf16 --grid floor --live-inputs --trim-units --state-every 1000 >> $L/train.log 2>&1 || die "training"
fi
if [ ! -f logs/gen2/final_gen_ft_xbow30_s0.json ]; then
echo "== fine-tune $(date)"
$P -m pipeline.train_gen --data data/gen/xbow30_2_ws80.npz --out-dir logs/gen2 --tag ft_xbow30 --seed 0 --bs 512 --lr 1e-4 --epochs 10 \
  --patience 3 --amp bf16 --grid floor --live-inputs --finetune-from logs/gen2/gen_d256x6_s0.pt --trim-units --state-every 500 >> $L/ft.log 2>&1 || die "fine-tune"
fi
echo "== behaviour $(date)"
$P -m pipeline.behaviour_tests --ckpt logs/gen2/gen_d256x6_s0.pt logs/gen2/gen_ft_xbow30_s0.pt --data data/gen/xbow30_2_ws80.npz \
  --device cuda --out $L/behaviour.json > $L/behaviour.out 2>&1; cat $L/behaviour.out
echo "== panel $(date)"
N=$($P -c "from pipeline.live_noise import CALIBRATED; print(CALIBRATED.replace('name=0.2', 'name=0.12'))")   # the namer is on now
run() { [ -f $L/panel_$1.done ] && return
  [ -e $L/panel_$1 ] && mv $L/panel_$1 $L/panel_$1.part_$(date +%s)          # search_s0 refuses a non-empty folder
  CUDA_VISIBLE_DEVICES="" nice $P -m pipeline.search_s0 --out $L/panel_$1 --seeds 0:200 --opps gen --arms plain --gen $2 --opp-gen $OLD \
    --forms-mode deck --learner-deck Xbow,Tesla@evolution,Knight,Archer@evolution,Fireball,Skeletons,ElectroSpirit,Log \
    --tau-plain $3 --workers 14 --threads 1 --obs-noise "$N" > $L/panel_$1.log 2>&1; local rc=$?
  [ $rc = 0 ] && touch $L/panel_$1.done; echo "panel $1 exit $rc $(date)"; }
run old_d256x4_t0.65 $OLD 0.65
for t in 0.5 0.65; do run new_t$t logs/gen2/gen_d256x6_s0.pt $t; run newft_t$t logs/gen2/gen_ft_xbow30_s0.pt $t; done
echo "CHAIN DONE $(date)"
