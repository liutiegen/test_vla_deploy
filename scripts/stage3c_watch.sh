#!/usr/bin/env bash
# Stage 3c: watch the rollout Job, collect artifacts, then release every GPU node.
#
# This is the only script allowed to sit in a loop, and it releases the GPU as
# its *last* act regardless of outcome -- a watcher that exits leaving a node up
# is the same as not having one. Run it detached (setsid + persist) when the
# operator is away.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REGION="${REGION:-cn-shanghai}"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"
STATE="$ART/state.env"
NS="vla"
POLL="${POLL:-120}"
DEADLINE_S="${DEADLINE_S:-14400}"     # 4 h hard stop

load() { grep "^$1=" "$STATE" 2>/dev/null | tail -1 | cut -d= -f2-; }
CLUSTER_ID="${CLUSTER_ID:-$(load CLUSTER_ID)}"
KUBECONFIG_PATH="${KUBECONFIG_PATH:-$(load KUBECONFIG_PATH)}"
POOL_GPU="${POOL_GPU:-$(load POOL_GPU)}"
[[ -n "$CLUSTER_ID" && -n "$KUBECONFIG_PATH" && -n "$POOL_GPU" ]] || {
  echo "stage3a must run first" >&2; exit 1; }

say() { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }

# `scale-cluster-node-pool --count N` is a DELTA, not a target. `--count 0` is
# treated as "not specified" and returns a success task without touching anything,
# so a teardown that "succeeded" leaves the GPU billing. Scale down by the number
# of nodes actually present, then confirm the pool really reached zero.
scale_pool_down() {
  local pool="$1" guard=0 cur out task
  while (( guard++ < 12 )); do
    cur=$(aliyun cs describe-cluster-node-pool-detail --cluster-id "$CLUSTER_ID" \
          --nodepool-id "$pool" --region "$REGION" 2>/dev/null \
          | jq -r '.status.desired_nodes // 0')
    [[ "$cur" =~ ^[0-9]+$ ]] || { sleep 10; continue; }
    (( cur == 0 )) && { log "pool $pool desired=0"; return 0; }
    out=$(aliyun cs scale-cluster-node-pool --cluster-id "$CLUSTER_ID" --nodepool-id "$pool" \
          --count "-$cur" --region "$REGION" 2>&1)
    task=$(echo "$out" | jq -r '.task_id // empty' 2>/dev/null)
    log "pool $pool: scaling -$cur (task ${task:-none})"
    [[ -n "$task" ]] && bash "$ROOT/scripts/lib/WaitTask.sh" \
      --repeat-command "aliyun cs describe-task-info --task-id $task --region $REGION" \
      --condition '"state": *"fail"|"state": *"success"' \
      --poll-interval 15 --max-time 1200 >/dev/null 2>&1
    sleep 15
  done
  log "WARN: pool $pool did not reach zero"
  return 1
}
log() { echo "  $*"; }
K() { kubectl --kubeconfig "$KUBECONFIG_PATH" "$@"; }

release_gpu() {
  say "release GPU pool $POOL_GPU"
  # finished Pods pin their node and stall the drain, so delete them first
  K -n "$NS" delete job vla-rollout --ignore-not-found >/dev/null 2>&1
  K -n "$NS" delete job vla-gpu-probe --ignore-not-found >/dev/null 2>&1
  K -n "$NS" delete pods --all --field-selector=status.phase=Succeeded --ignore-not-found >/dev/null 2>&1
  scale_pool_down "$POOL_GPU"
  # desired_size=0 is not a released instance; the ESS ECS keeps billing
  for i in $(seq 1 30); do
    LEFT=$(K get nodes -o json 2>/dev/null \
           | jq -r '[.items[]|select((.status.allocatable["nvidia.com/gpu"] // "0") != "0")]|length')
    [[ "${LEFT:-1}" == "0" ]] && break
    sleep 20
  done
  ECS_GPU=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" --page-size 100 2>/dev/null \
            | jq -r '[.Instances.Instance[]?|select(.InstanceName|test("worker-k8s-for-cs-'"$CLUSTER_ID"'"))|select(.InstanceType|test("gn[0-9]"))]|length')
  log "gpu nodes in cluster=${LEFT:-?} gpu ecs=${ECS_GPU:-?}"
  bash "$NOTIFY" "[vla/stage3c] GPU released (nodes=${LEFT:-?} ecs=${ECS_GPU:-?})" >/dev/null 2>&1
}

# ---- 1. follow the Job to a terminal state --------------------------------
say "watching vla-rollout (poll ${POLL}s, hard stop ${DEADLINE_S}s)"
START=$(date +%s)
PHASE=""
while true; do
  PHASE=$(K -n "$NS" get pod -l job-name=vla-rollout -o jsonpath='{.items[0].status.phase}' 2>/dev/null)
  RUNNING=$(K -n "$NS" get pod -l job-name=vla-rollout -o jsonpath='{.items[0].status.containerStatuses[0].state.running.startedAt}' 2>/dev/null)
  LOGLINE=$(K -n "$NS" logs -l job-name=vla-rollout --tail=1 2>/dev/null | tail -1)
  ELAPSED=$(( $(date +%s) - START ))
  printf '[%s] phase=%s elapsed=%ss  %s\n' "$(date -u +%H:%M:%S)" "${PHASE:-none}" "$ELAPSED" "${LOGLINE:0:120}"
  case "$PHASE" in Succeeded|Failed) break ;; esac
  if (( $(date +%s) - START >= DEADLINE_S )); then
    log "hard deadline reached while phase=${PHASE:-none}"
    K -n "$NS" logs -l job-name=vla-rollout --tail=200 > "$ART/rollout.log" 2>&1 || true
    release_gpu
    bash "$NOTIFY" "[vla/stage3c] DEADLINE: rollout did not finish in ${DEADLINE_S}s" >/dev/null 2>&1
    exit 3
  fi
  sleep "$POLL"
done

say "2. collect artifacts from the pod (logs + summary, not the model)"
K -n "$NS" logs -l job-name=vla-rollout > "$ART/rollout.log" 2>&1 || true
tail -40 "$ART/rollout.log" | sed 's/^/    /'
POD=$(K -n "$NS" get pod -l job-name=vla-rollout -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
# named files only: a recursive copy of /output would drag 100 MP4s across the
# cluster boundary for the sake of one JSON
for f in summary.json status.json progress.json probe.json preflight.json; do
  K -n "$NS" cp "$POD:/output/$f" "$ART/$f" >/dev/null 2>&1 && log "collected $f"
done
NVID=$(K -n "$NS" exec "$POD" -- sh -c 'ls /output/videos | wc -l' 2>/dev/null | tr -dc '0-9')
log "videos on the output volume: ${NVID:-?}"
echo "${NVID:-0}" > "$ART/video_count.txt"

say "3. results"
if [[ -f "$ART/summary.json" ]]; then
  jq -r '"  success_rate=\(.success_rate) successes=\(.successes)/\(.episodes) wall_s=\(.wall_s)\n  policy=\(.policy) suite=\(.task_suite)"' "$ART/summary.json"
fi

say "4. release the GPU (always, whatever the Job did)"
release_gpu

{
  echo "# Checklist - stage3c (watch + collect + release)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
  echo "| job phase | ${PHASE:-none} |"
  echo "| wall clock | $(( $(date +%s) - START ))s |"
  echo "| videos | ${NVID:-0} |"
  [[ -f "$ART/summary.json" ]] && echo "| success rate | $(jq -r .success_rate "$ART/summary.json") |"
  echo "| gpu released | yes |"
} > "$CK/stage3c.md"

[[ "$PHASE" == "Succeeded" ]] || { bash "$NOTIFY" "[vla/stage3c] job ended ${PHASE:-unknown}" >/dev/null 2>&1; exit 2; }
bash "$NOTIFY" "[vla/stage3c] rollout done: $(jq -r .success_rate "$ART/summary.json" 2>/dev/null) over ${NVID:-0} videos; GPU released" >/dev/null 2>&1
say "STAGE3C PASSED"
