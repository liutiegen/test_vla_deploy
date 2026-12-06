#!/usr/bin/env bash
# Stage 3b: volumes + secrets, the headless preflight on a CPU node, the GPU
# probe, then the rollout Job.
#
# Spending discipline in one place:
#   * the preflight runs on a CPU node, so an import/config error costs ~0.4 CNY/h
#     instead of a GPU node-hour;
#   * the GPU pool is scaled to 1 only after that passes;
#   * the GPU probe proves the vLLM/OpenVLA/MuJoCo stack end-to-end before the
#     full 10x10 rollout is queued;
#   * nothing here scales down: scripts/stage3c_watch.sh and teardown.sh own that,
#     so a crashed stage3b cannot leave a GPU node behind unnoticed.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REGION="${REGION:-cn-shanghai}"
ACR_USER="${ACR_USER:-aliyun0806965638}"
ACR_PASS="${ACR_PASS:-test-nkj1}"
TAG="${TAG:-$(cat "$ROOT/artifacts/image_tag.txt" 2>/dev/null)}"
TASK_SUITE="${TASK_SUITE:-libero_object}"
TRIALS="${TRIALS:-10}"
NS="vla"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"
STATE="$ART/state.env"
PY="$ROOT/.venv/bin/python"

load() { grep "^$1=" "$STATE" 2>/dev/null | tail -1 | cut -d= -f2-; }
CLUSTER_ID="${CLUSTER_ID:-$(load CLUSTER_ID)}"
KUBECONFIG_PATH="${KUBECONFIG_PATH:-$(load KUBECONFIG_PATH)}"
POOL_GPU="${POOL_GPU:-$(load POOL_GPU)}"
POOL_CPU="${POOL_CPU:-$(load POOL_CPU)}"
[[ -n "$CLUSTER_ID" && -n "$KUBECONFIG_PATH" && -n "$POOL_GPU" ]] || {
  echo "stage3a must run first ($STATE)" >&2; exit 1; }
[[ -n "$TAG" ]] || { echo "stage2 must run first (artifacts/image_tag.txt)" >&2; exit 1; }

say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log()  { echo "  $*"; }
die()  { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2
         bash "$NOTIFY" "[vla/stage3b] FAILED: $*" >/dev/null 2>&1; exit 1; }
K() { kubectl --kubeconfig "$KUBECONFIG_PATH" "$@"; }

# `--count N` on scale-cluster-node-pool is a DELTA, not a target: 0 is treated as
# unset and returns a success task while nothing changes. Scale by -current.
scale_pool_down() {
  local pool="$1" guard=0 cur out task
  while (( guard++ < 12 )); do
    cur=$(aliyun cs describe-cluster-node-pool-detail --cluster-id "$CLUSTER_ID" \
          --nodepool-id "$pool" --region "$REGION" 2>/dev/null \
          | jq -r '.status.desired_nodes // 0')
    [[ "$cur" =~ ^[0-9]+$ ]] || { sleep 10; continue; }
    (( cur == 0 )) && return 0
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
  return 1
}

wait_job() {  # wait_job <name> <timeout_s>; echoes Succeeded|Failed|Timeout
  local name="$1" tmo="${2:-3600}" st=""
  for _ in $(seq 1 $(( tmo / 10 ))); do
    st=$(K -n "$NS" get pod -l job-name="$name" -o jsonpath='{.items[0].status.phase}' 2>/dev/null)
    case "$st" in Succeeded|Failed) echo "$st"; return 0 ;; esac
    sleep 10
  done
  echo "Timeout"
}

say "1. render manifests for tag $TAG, suite $TASK_SUITE, $TRIALS trials/task"
"$PY" "$ROOT/scripts/gen_manifests.py" --tag "$TAG" --task-suite "$TASK_SUITE" \
      --trials "$TRIALS" | sed 's/^/  /' || die "gen_manifests failed"

say "2. namespace, service account, OSS volumes, ACR pull secrets"
K apply -f "$ROOT/k8s/gen/00_namespace.yaml" 2>&1 | sed 's/^/  /'
K -n "$NS" create secret generic oss-ak \
  --from-literal=akId="$(awk -F= '/accessKeyID/{print $2}' ~/.ossutilconfig)" \
  --from-literal=akSecret="$(awk -F= '/accessKeySecret/{print $2}' ~/.ossutilconfig)" \
  --dry-run=client -o yaml 2>/dev/null | K apply -f - >/dev/null 2>&1 \
  || die "cannot create oss-ak secret"
# The node pulls from the -vpc host because the cluster is in the registry's
# region. The secret must carry an entry for BOTH hostnames: a pull that names a
# host absent from the secret fails `authorization failed` even though the other
# host works.
# ONE secret carrying both hostnames. `create secret docker-registry` writes a
# single-entry .dockerconfigjson, so creating it once per host means the second
# apply overwrites the first -- and the kubelet then fails the pull it needs with
# `insufficient_scope: authorization failed`, which looks like a permissions
# problem rather than a missing key.
AUTH=$(printf '%s:%s' "$ACR_USER" "$ACR_PASS" | base64 -w0)
# kubectl base64-encodes the literal itself; pre-encoding it here stores raw JSON
# as the value and the API server rejects it as invalid .dockerconfigjson
DOCKERCFG=$(printf '{"auths":{"test-acr-business-registry-vpc.%s.cr.aliyuncs.com":{"auth":"%s"},"test-acr-business-registry.%s.cr.aliyuncs.com":{"auth":"%s"}}}' \
            "$REGION" "$AUTH" "$REGION" "$AUTH")
K -n "$NS" create secret generic acr-cred --type=kubernetes.io/dockerconfigjson \
  --from-literal=.dockerconfigjson="$DOCKERCFG" \
  --dry-run=client -o yaml 2>/dev/null | K apply -f - >/dev/null 2>&1 \
  || die "cannot create acr-cred secret"
# verify both hosts really are in the stored secret before any pod depends on it
STORED=$(K -n "$NS" get secret acr-cred -o jsonpath='{.data.\.dockerconfigjson}' | base64 -d)
for h in "test-acr-business-registry-vpc.$REGION" "test-acr-business-registry.$REGION"; do
  echo "$STORED" | grep -q "$h" || die "acr-cred is missing an entry for $h"
done
log "oss-ak + acr-cred written (both registry hosts)"
K apply -f "$ROOT/k8s/gen/01_volumes.yaml" 2>&1 | sed 's/^/  /'
for pvc in pv-input pv-output; do
  PH=""
  for i in $(seq 1 40); do
    PH=$(K -n "$NS" get pvc "$pvc" -o jsonpath='{.status.phase}' 2>/dev/null)
    [[ "$PH" == "Bound" ]] && break
    sleep 5
  done
  [[ "$PH" == "Bound" ]] || die "pvc $pvc not Bound (phase=${PH:-none})"
  log "pvc $pvc Bound"
done

say "3. preflight on a CPU node (no GPU billing yet)"
aliyun cs scale-cluster-node-pool --cluster-id "$CLUSTER_ID" --nodepool-id "$POOL_CPU" \
  --count 1 --region "$REGION" > "$ART/scale_cpu.json" 2>&1 || die "scale cpu pool"
CPU_NODE=""
for i in $(seq 1 60); do
  CPU_NODE=$(K get nodes -o json 2>/dev/null | jq -r '
    .items[] | select(.status.conditions[]|select(.type=="Ready" and .status=="True"))
    | select((.status.allocatable["nvidia.com/gpu"] // "0") == "0")
    | select(.spec.taints == null) | .metadata.name' | head -1)
  [[ -n "$CPU_NODE" ]] && break
  sleep 15
done
[[ -n "$CPU_NODE" ]] || die "no schedulable CPU node after 15 min"
log "cpu node $CPU_NODE"
K label node "$CPU_NODE" vla-role=cpu --overwrite >/dev/null 2>&1

# pin the preflight to the CPU node so it can never land on the GPU pool later
sed "s/^      tolerations:/      nodeSelector:\n        vla-role: cpu\n      tolerations:/" \
  "$ROOT/k8s/gen/10_probe.yaml" > "$ART/probe_cpu.yaml"
K -n "$NS" delete job vla-probe --ignore-not-found >/dev/null 2>&1
K apply -f "$ART/probe_cpu.yaml" 2>&1 | sed 's/^/  /'
ST=$(wait_job vla-probe 1500)
K -n "$NS" logs -l job-name=vla-probe --tail=200 2>/dev/null | sed 's/^/    /' | tee "$ART/preflight.log"
[[ "$ST" == "Succeeded" ]] || die "preflight job $ST; see artifacts/preflight.log"
grep -q 'PROBE_RESULT:PASS' "$ART/preflight.log" || die "preflight reported FAIL (see artifacts/preflight.log)"
log "preflight PASSED"
K -n "$NS" get pod -l job-name=vla-probe -o jsonpath='{.items[0].metadata.name}' >/dev/null 2>&1 \
  && K -n "$NS" cp "$(K -n "$NS" get pod -l job-name=vla-probe -o jsonpath='{.items[0].metadata.name}' 2>/dev/null):/output/preflight.json" \
       "$ART/preflight.json" >/dev/null 2>&1 && log "preflight.json collected"

say "4. release the CPU node (its job is done)"
scale_pool_down "$POOL_CPU" && log "cpu pool released"

say "5. scale the GPU pool to 1 (billing starts here)"
aliyun cs scale-cluster-node-pool --cluster-id "$CLUSTER_ID" --nodepool-id "$POOL_GPU" \
  --count 1 --region "$REGION" > "$ART/scale_gpu.json" 2>&1 \
  || die "scale gpu pool: $(cat "$ART/scale_gpu.json")"
bash "$NOTIFY" "[vla/stage3b] GPU node scaling up" >/dev/null 2>&1
GPU_NODE=""
for i in $(seq 1 90); do
  GPU_NODE=$(K get nodes -o json 2>/dev/null | jq -r '
    .items[] | select(.status.conditions[]|select(.type=="Ready" and .status=="True"))
    | select((.status.allocatable["nvidia.com/gpu"] // "0") != "0") | .metadata.name' | head -1)
  [[ -n "$GPU_NODE" ]] && break
  sleep 20
done
[[ -n "$GPU_NODE" ]] || die "no Ready GPU node after 30 min (check inventory_health_status on $POOL_GPU)"
K get node "$GPU_NODE" -o custom-columns='NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu,INSTANCE:.metadata.labels.node\.kubernetes\.io/instance-type' 2>/dev/null | sed 's/^/    /'
K get node "$GPU_NODE" -L aliyun.accelerator/nvidia_name 2>/dev/null | sed 's/^/    /'
echo "$GPU_NODE" > "$ART/gpu_node.txt"

say "6. GPU probe: one real action + a 3-step rollout"
K -n "$NS" delete job vla-gpu-probe --ignore-not-found >/dev/null 2>&1
K apply -f "$ROOT/k8s/gen/15_gpu_probe.yaml" 2>&1 | sed 's/^/  /'
ST=$(wait_job vla-gpu-probe 2400)
K -n "$NS" logs -l job-name=vla-gpu-probe --tail=400 2>/dev/null | sed 's/^/    /' | tee "$ART/gpu_probe.log"
if [[ "$ST" != "Succeeded" ]]; then
  # the expensive failure: release the GPU immediately, then report
  scale_pool_down "$POOL_GPU"
  die "gpu probe $ST (GPU released); see artifacts/gpu_probe.log"
fi
grep -q 'PROBE_RESULT:PASS' "$ART/gpu_probe.log" || {
  scale_pool_down "$POOL_GPU"
  die "gpu probe ran but did not report PASS (GPU released)"
}
log "gpu probe PASSED"

say "7. start the rollout Job"
K -n "$NS" delete job vla-rollout --ignore-not-found >/dev/null 2>&1
K apply -f "$ROOT/k8s/gen/20_rollout.yaml" 2>&1 | sed 's/^/  /'

{
  echo "# Checklist - stage3b (probe + run)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
  echo "| cluster | $CLUSTER_ID |"
  echo "| image tag | $TAG |"
  echo "| preflight (cpu node) | PASS ($CPU_NODE) |"
  echo "| gpu node | $GPU_NODE |"
  echo "| gpu probe | PASS |"
  echo "| rollout job | vla-rollout ($TASK_SUITE, ${TRIALS} trials/task) |"
} > "$CK/stage3b.md"
say "STAGE3B PASSED - rollout job submitted; watch with scripts/stage3c_watch.sh"
