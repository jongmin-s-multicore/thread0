# Bounded wait for GPU memory and RAM at the start of a job (Hardware's request of 2026-11-12: a short shortage of RAM should not end the job with rc != 0 at once). Coder, 2026-11-12.
# Sourced by ao_chain_lib.sh and run_eval_b.sh. wait_resources <gpu index or ""> <need MiB> <need RAM GB> [limit s]: returns 0 when the GPU has <need MiB> free and RAM has <need GB> available,
# 1 when the limit (AO_WAIT_S, default 3600 s) has passed first. It logs the state every 5 minutes. AO_SMOKE=1 skips the GPU part, MS_FORCE=1 returns 0 at once (logging the state).
ram_avail_gb() { awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo; }
gpu_free_mib() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null | awk -F, '{print $1 - $2}'; }
wait_resources() {
  local gpu=$1 need_mb=$2 need_gb=$3 limit=${4:-${AO_WAIT_S:-3600}} t0=$SECONDS last=-1000 free="" ram ok
  while :; do
    ram=$(ram_avail_gb); free=""; ok=1
    [ "$ram" -ge "$need_gb" ] 2> /dev/null || ok=0
    if [ -n "$gpu" ] && [ "${AO_SMOKE:-0}" != 1 ]; then free=$(gpu_free_mib "$gpu"); [ -n "$free" ] && [ "$free" -ge "$need_mb" ] || ok=0; fi
    if [ $ok = 1 ] || [ "${MS_FORCE:-0}" = 1 ]; then echo "[$(date -u +%FT%TZ)] resources: GPU ${gpu:-none} free ${free:-n/a} MiB (needs $need_mb), RAM available $ram GB (needs $need_gb)"; return 0; fi
    if [ $((SECONDS - t0)) -ge "$limit" ]; then echo "[$(date -u +%FT%TZ)] resources not free after ${limit} s: GPU ${gpu:-none} free ${free:-n/a} MiB (needs $need_mb), RAM available $ram GB (needs $need_gb)"; return 1; fi
    if [ $((SECONDS - last)) -ge 300 ]; then echo "[$(date -u +%FT%TZ)] waiting for resources: GPU ${gpu:-none} free ${free:-n/a} MiB (needs $need_mb), RAM available $ram GB (needs $need_gb), $((SECONDS - t0)) s of $limit s"; last=$SECONDS; fi
    sleep 30
  done
}
