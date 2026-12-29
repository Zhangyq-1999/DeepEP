#!/usr/bin/env bash
set -o pipefail
NODE="${1:?node_rank}"
MPORT="${2:-32149}"
SPORT="${SPORT:-29671}"
OUT=/data00/zyq/ep32-debug-results
if [ "$NODE" = "0" ]; then CONTAINER=zyq_deepep_ubx1; else CONTAINER=zyq_deepep; fi
export NODE MPORT SPORT OUT
docker exec -e NODE -e MPORT -e SPORT -e OUT "$CONTAINER" bash -lc '
set -o pipefail
source /usr/local/Ascend/cann-9.2.T101/set_env.sh
export PATH=/data00/zyq/miniconda3/envs/zyq_deepep/bin:$PATH
export DEEPEP_NATIVE_ROCE=1
export DEEPEP_LL_BACKEND=rdma
export HCCL_SOCKET_IFNAME=eth1
export GLOO_SOCKET_IFNAME=eth1
export DEEPEP_SHMEM_ENDPOINT="tcp://28.138.108.122:${SPORT}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
ulimit -Sn 65536 || true
mkdir -p "$OUT"
if [ -d "$OUT/ep32dbg_b1" ]; then mv "$OUT/ep32dbg_b1" "$OUT/ep32dbg_b1_old_$(date +%s)"; fi
cd /data00/zyq/ep32-535fix-src
exec timeout -k 20 400 /data00/zyq/ep32-535fix-venv/bin/python -u tests/elastic/test_ep_debug.py \
  --smooth shared --backend rdma --num-processes 16 --num-nodes 2 \
  --node-rank "$NODE" --master-addr 28.138.108.122 --master-port "$MPORT" \
  --num-tokens 1 --num-max-tokens-per-rank 512 \
  --hidden 4096 --num-topk 8 --num-experts 640 --dtype bf16 --route normal \
  --num-bytes 8589934592 --do-cpu-sync 0 --do-handle-copy 0 \
  --clock-align --clock-align-mode graph --clock-align-lead-us 2000000 \
  --warmup 1 --num-iters 2 --perf-tail 0 \
  --output-dir "$OUT" --run-name ep32dbg_b1'
