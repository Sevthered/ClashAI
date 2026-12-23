#!/bin/bash
# full re-simulation of both replay datasets with presses / random deals (2026-12-23); resume skips written matches
cd ~/clashai || exit 1
export ROYALE_RUNTIME=unpinned-linux
O=scratchpad/gauntlet/ext/corpus_il2
nice .venv/bin/python -m pipeline.replay_resim --deck all --workers 6 --out $O/all > logs/rebuild/all.json 2> logs/rebuild/all.log &
nice .venv/bin/python -m pipeline.replay_resim --data data/il_replay_parent --deck all --workers 8 --out $O/parent > logs/rebuild/parent.json 2> logs/rebuild/parent.log &
wait
echo "done $(date)" > logs/rebuild/corpus.done
