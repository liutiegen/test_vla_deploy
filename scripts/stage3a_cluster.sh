#!/usr/bin/env bash
# Stage 3a: VPC objects + ACK cluster + node pools, all at desired_size=0.
#
# Ordering and why: vSwitch -> cluster -> empty node pools. Creating a pool costs
# nothing, so the later `scale --count N` is the single deliberate spending
# decision and no bug in this file can leave a GPU node running.
#
# The VPC is the one the ACR instance is already linked to. A second VPC would
# need a second ACR VPC endpoint, and this instance is at its linked-VPC limit
# (INSTANCE_ACCESS_VPC_LIMIT_EXCEED), so image pulls would have to leave the VPC
# and crawl over the public internet.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REGION="${REGION:-cn-shanghai}"
ZONE="${ZONE:-cn-shanghai-n}"
RG="${RG:-rg-aek545ssz77373q}"
VPC_ID="${VPC_ID:-vpc-uf60rmh8tz5wdtl4kwrdx}"
KEYPAIR="${KEYPAIR:-vla_secret}"
CLUSTER_NAME="${CLUSTER_NAME:-vla-cluster}"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"
STATE="$ART/state.env"; touch "$STATE"
PY="$ROOT/.venv/bin/python"

say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log()  { echo "  $*"; }
die()  { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2
         bash "$NOTIFY" "[vla/stage3a] FAILED: $*" >/dev/null 2>&1; exit 1; }
save() { grep -q "^$1=" "$STATE" 2>/dev/null && sed -i "s|^$1=.*|$1=$2|" "$STATE" || echo "$1=$2" >> "$STATE"; }
load() { grep "^$1=" "$STATE" 2>/dev/null | tail -1 | cut -d= -f2-; }

GPU_TYPES_STOCKED="$(load GPU_TYPES_STOCKED)"
say "1. GPU stock at $ZONE (re-read now: stock moves by the hour)"
# Distinguish "API call failed" from "no stock". An earlier version piped the
# response straight into jq, so a transient API error produced an empty string and
# was reported as no-stock -- which would have silently blocked the run while
# gn7i sat available in this very zone. Fetch to a file, validate it parses, then
# filter.
WANT=$("$PY" -c "import sys;sys.path.insert(0,'$ROOT/src');from common.config import GPU_INSTANCE_TYPES as T;print(','.join(T))")
STOCK=""
for attempt in 1 2 3 4 5; do
  if aliyun ecs describe-available-resource --biz-region-id "$REGION" --region "$REGION" \
       --destination-resource InstanceType --instance-charge-type PostPaid \
       --zone-id "$ZONE" 2>/dev/null > "$ART/available_resource_$ZONE.json"; then
    if "$PY" -c "import json;json.load(open('$ART/available_resource_$ZONE.json'))" 2>/dev/null; then
      STOCK=$("$PY" - "$ART/available_resource_$ZONE.json" "$WANT" <<'PYG'
import json, sys
path, want = sys.argv[1], set(sys.argv[2].split(","))
d = json.load(open(path))
out = set()
for z in d.get("AvailableZones", {}).get("AvailableZone", []):
    for ar in z.get("AvailableResources", {}).get("AvailableResource", []):
        for sr in ar.get("SupportedResources", {}).get("SupportedResource", []):
            if sr.get("Value") in want and sr.get("Status") == "Available":
                out.add(sr["Value"])
print(",".join(sorted(out)))
PYG
)
      [[ -n "$STOCK" ]] && break || break   # parsed fine, so empty really means no stock
    fi
  fi
  log "inventory query attempt $attempt failed; retrying"
  sleep 10
done
log "configured=$WANT stocked=${STOCK:-none} (zone $ZONE)"
[[ -n "$STOCK" ]] || die "no stock for $WANT at $ZONE -- if this repeats, check $ART/available_resource_$ZONE.json parses; a failed query must not be read as no-stock"
save GPU_TYPES_STOCKED "$STOCK"
GPU_TYPES_JSON=$(echo "$STOCK" | jq -Rc 'split(",")')

say "2. key pair $KEYPAIR (the ESS scaling group requires one)"
PEM="$HOME/ecs_secrets/$REGION/$KEYPAIR.pem"
mkdir -p "$(dirname "$PEM")"
if [[ ! -s "$PEM" ]]; then
  # the private key only ever comes back from create-key-pair; recreate the pair
  # if the local copy is missing, or every node boots with an unusable key
  aliyun ecs describe-key-pairs --biz-region-id "$REGION" --region "$REGION" \
      --key-pair-names "[\"$KEYPAIR\"]" 2>/dev/null | jq -e '.KeyPairs.KeyPair[0]' >/dev/null \
    && aliyun ecs delete-key-pairs --biz-region-id "$REGION" --region "$REGION" \
         --key-pair-names "[\"$KEYPAIR\"]" >/dev/null 2>&1
  aliyun ecs create-key-pair --biz-region-id "$REGION" --region "$REGION" \
    --biz-key-pair-name "$KEYPAIR" 2>/dev/null | jq -r '.PrivateKeyBody' > "$PEM"
  chmod 600 "$PEM"
fi
[[ -s "$PEM" ]] || die "empty private key for $KEYPAIR"
log "key pair $KEYPAIR ready"; save KEYPAIR "$KEYPAIR"

say "3. vSwitches in the ACR-linked VPC"
mk_vsw() {  # mk_vsw <name> <cidr>; echoes the vswitch id
  local name="$1" cidr="$2" id
  id=$(aliyun vpc describe-vswitches --biz-region-id "$REGION" --region "$REGION" \
        --vpc-id "$VPC_ID" 2>/dev/null | jq -r --arg n "$name" \
        '.VSwitches.VSwitch[]?|select(.VSwitchName==$n)|.VSwitchId' | head -1)
  if [[ -z "$id" ]]; then
    id=$(aliyun vpc create-vswitch --biz-region-id "$REGION" --region "$REGION" \
         --zone-id "$ZONE" --cidr-block "$cidr" --vpc-id "$VPC_ID" \
         --vswitch-name "$name" 2>&1 | jq -r '.VSwitchId // empty')
    [[ -n "$id" ]] || { echo "create-vswitch $name failed" >&2; return 1; }
  fi
  echo "$id"
}
VSW_NODE=$(mk_vsw vla-node-vsw 10.152.0.0/24) || die "node vSwitch"
VSW_POD=$(mk_vsw vla-pod-vsw 10.153.0.0/24) || die "pod vSwitch"
[[ -n "$VSW_NODE" && -n "$VSW_POD" ]] || die "empty vSwitch id"
log "node vSwitch $VSW_NODE / pod vSwitch $VSW_POD"
save VPC_ID "$VPC_ID"; save VSW_NODE "$VSW_NODE"; save VSW_POD "$VSW_POD"

say "4. security group for the cluster (this VPC has no default one)"
SG_NAME="vla-sg"
SG=$(aliyun ecs describe-security-groups --biz-region-id "$REGION" --region "$REGION" --page-size 100 2>/dev/null \
     | jq -r --arg n "$SG_NAME" --arg v "$VPC_ID" \
       '.SecurityGroups.SecurityGroup[]?|select(.VPC==$v or .VpcId==$v)|select(.SecurityGroupName==$n)|.SecurityGroupId' | head -1)
if [[ -z "$SG" ]]; then
  SG=$(aliyun ecs create-security-group --biz-region-id "$REGION" --region "$REGION" \
       --vpc-id "$VPC_ID" --security-group-name "$SG_NAME" \
       --description "vla-deploy" --resource-group-id "$RG" 2>&1 | jq -r '.SecurityGroupId // empty')
  aliyun ecs authorize-security-group --biz-region-id "$REGION" --region "$REGION" \
    --security-group-id "$SG" --ip-protocol all --port-range=-1/-1 \
    --source-cidr-ip 10.0.0.0/8 --priority 1 >/dev/null 2>&1
  aliyun ecs authorize-security-group --biz-region-id "$REGION" --region "$REGION" \
    --security-group-id "$SG" --ip-protocol tcp --port-range 22/22 \
    --source-cidr-ip 0.0.0.0/0 --priority 2 >/dev/null 2>&1
fi
[[ -n "$SG" ]] || die "cannot create or find security group $SG_NAME"
log "security group $SG"; save SG_ID "$SG"

say "4b. k8s version ACK will actually accept"
K8S_VERSION=$(aliyun cs describe-kubernetes-version-metadata --biz-region "$REGION" \
  --cluster-type ManagedKubernetes --region "$REGION" 2>/dev/null \
  | jq -r 'if type=="array" then .[0].version else .[keys[0]] end')
[[ -n "$K8S_VERSION" && "$K8S_VERSION" != "null" ]] || die "cannot query supported k8s versions"
log "using kubernetes $K8S_VERSION"
save K8S_VERSION "$K8S_VERSION"

say "5. ACK cluster $CLUSTER_NAME"
CLUSTER_ID=$(load CLUSTER_ID)
if [[ -z "$CLUSTER_ID" ]]; then
  CLUSTER_ID=$(aliyun cs describe-clusters-v1 --region "$REGION" 2>/dev/null \
               | jq -r --arg n "$CLUSTER_NAME" '.clusters[]?|select(.name==$n)|.cluster_id' | head -1)
fi
if [[ -n "$CLUSTER_ID" ]]; then
  log "cluster $CLUSTER_ID already exists, reusing"
else
  # K8S_VERSION is queried from the API, not hardcoded: ACK only creates clusters
  # on its recent versions and a stale literal fails with
  # ExtendedSupportPolicyRequired.
  OUT=$(aliyun cs create-cluster \
    --addons name=metrics-server \
    --addons name=coredns \
    --addons name=csi-plugin \
    --addons name=managed-csiprovisioner \
    --addons '{"name":"terway-eniip","config":"{\"IPVlan\":\"false\",\"NetworkPolicy\":\"false\",\"ENITrunking\":\"true\"}"}' \
    --addons name=ack-node-local-dns \
    --addons name=ack-node-problem-detector \
    --cluster-spec ack.pro.small \
    --cluster-type ManagedKubernetes \
    --deletion-protection false \
    --endpoint-public-access true \
    --ip-stack ipv4 \
    --kubernetes-version "$K8S_VERSION" \
    --name "$CLUSTER_NAME" \
    --pod-vswitch-ids "$VSW_POD" \
    --biz-region-id "$REGION" \
    --resource-group-id "$RG" \
    --service-cidr 192.168.0.0/16 \
    --snat-entry true \
    --timezone Asia/Shanghai \
    --vpcid "$VPC_ID" \
    --vswitch-ids "$VSW_NODE" \
    --region "$REGION" 2>&1)
  echo "$OUT" > "$ART/cluster_create.json"
  CLUSTER_ID=$(echo "$OUT" | jq -r '.cluster_id // empty' 2>/dev/null)
  TASK_ID=$(echo "$OUT" | jq -r '.task_id // empty' 2>/dev/null)
  if [[ -z "$CLUSTER_ID" ]]; then
    log "create-cluster failed: $(echo "$OUT" | head -c 500)"
    die "create-cluster"
  fi
  log "cluster $CLUSTER_ID creating (task ${TASK_ID:-none})"
  if [[ -n "$TASK_ID" ]]; then
    bash "$ROOT/scripts/lib/WaitTask.sh" \
      --repeat-command "aliyun cs describe-task-info --task-id $TASK_ID --region $REGION" \
      --condition '"state": *"fail"|"state": *"success"' \
      --poll-interval 30 --max-time 3000 > "$ART/cluster_task.json" 2>&1 \
      || die "cluster creation task failed; see artifacts/cluster_task.json"
    grep -q '"state": *"success"' "$ART/cluster_task.json" || die "cluster task did not succeed"
  fi
fi
save CLUSTER_ID "$CLUSTER_ID"

say "6. kubeconfig -> ~/.kube/config_<cluster_id>"
KC="$HOME/.kube/config_$CLUSTER_ID"; mkdir -p "$HOME/.kube"
aliyun cs describe-cluster-user-kubeconfig --cluster-id "$CLUSTER_ID" \
  --private-ip-address false --region "$REGION" 2>/dev/null | jq -r '.config' > "$KC"
[[ -s "$KC" ]] || die "empty kubeconfig for $CLUSTER_ID"
chmod 600 "$KC"; save KUBECONFIG_PATH "$KC"
log "kubeconfig $KC"

say "7. kubectl works and this identity is cluster-admin"
for i in $(seq 1 20); do
  kubectl --kubeconfig "$KC" get nodes >/dev/null 2>&1 && break
  sleep 15
done
kubectl --kubeconfig "$KC" get nodes 2>&1 | sed 's/^/    /'
CANI=$(kubectl --kubeconfig "$KC" auth can-i '*' '*' -A 2>&1 | head -1)
log "can-i *: $CANI"
[[ "$CANI" == "yes" ]] || die "cluster $CLUSTER_ID is not cluster-admin for this identity
  A Forbidden here usually means the cluster was created by a different identity with a
  non-standard spec; this identity self-creates clusters with is_owner=1 and always gets admin."

say "8. node pools at desired_size=0 (no nodes, no cost)"
mk_pool() {  # mk_pool <name> <instance-types-json> <data-disk-GiB> [snapshot]
  # Called inside $( ), so a `die` here would only leave the subshell and the
  # caller would continue with an empty id. Report on stderr and return non-zero.
  local name="$1" types="$2" dsize="$3" snap="${4:-}" out pool task
  pool=$(aliyun cs describe-cluster-node-pools --cluster-id "$CLUSTER_ID" --region "$REGION" 2>/dev/null \
         | jq -r --arg n "$name" '.nodepools[]?|select(.nodepool_info.name==$n)|.nodepool_info.nodepool_id' | head -1)
  if [[ -n "$pool" ]]; then echo "$pool"; return 0; fi
  local disk="{\"category\":\"cloud_essd\",\"encrypted\":\"false\",\"performance_level\":\"PL0\",\"size\":$dsize}"
  [[ -n "$snap" ]] && disk="{\"category\":\"cloud_essd\",\"encrypted\":\"false\",\"performance_level\":\"PL0\",\"snapshot_id\":\"$snap\"}"
  out=$(aliyun cs create-cluster-node-pool \
    --cluster-id "$CLUSTER_ID" \
    --nodepool-info "{\"name\":\"$name\",\"type\":\"ess\",\"resource_group_id\":\"$RG\"}" \
    --auto-scaling '{"enable":false}' \
    --management '{"enable":false}' \
    --scaling-group "{\"key_pair\":\"$KEYPAIR\",\"vswitch_ids\":[\"$VSW_NODE\"],\"instance_types\":$types,\"instance_charge_type\":\"PostPaid\",\"image_id\":\"aliyun_4_x64_20G_container_optimized_alibase_20261103.vhd\",\"image_type\":\"AliyunLinux4ContainerOptimized\",\"system_disk_category\":\"cloud_essd\",\"system_disk_performance_level\":\"PL0\",\"data_disks\":[$disk],\"system_disk_size\":120,\"desired_size\":0,\"internet_charge_type\":\"PayByTraffic\",\"internet_max_bandwidth_out\":100}" \
    --node-config '{"node_os_config":{}}' \
    --kubernetes-config '{"runtime":"containerd","runtime_version":"2.3.4","unschedulable":false}' \
    --tee-config '{"tee_enable":false}' \
    --region "$REGION" 2>&1)
  echo "$out" > "$ART/nodepool_$name.json"
  pool=$(echo "$out" | jq -r '.nodepool_id // empty')
  task=$(echo "$out" | jq -r '.task_id // empty')
  if [[ -z "$pool" ]]; then
    echo "node pool $name: $(echo "$out" | head -c 400)" >&2; return 1
  fi
  if [[ -n "$task" ]]; then
    bash "$ROOT/scripts/lib/WaitTask.sh" \
      --repeat-command "aliyun cs describe-task-info --task-id $task --region $REGION" \
      --condition '"state": *"fail"|"state": *"success"' \
      --poll-interval 20 --max-time 1800 > "$ART/nodepool_${name}_task.json" 2>&1 || {
        echo "node pool $name task failed; see $ART/nodepool_${name}_task.json" >&2; return 1; }
    grep -q '"state": *"success"' "$ART/nodepool_${name}_task.json" || {
      echo "node pool $name task did not succeed" >&2; return 1; }
  fi
  echo "$pool"
}

# GPU pool: tainted so no other workload can take the 24 GiB card, labelled so
# the Job can select it without relying on the instance-type label
POOL_GPU=$(mk_pool vla-gpu-np "$GPU_TYPES_JSON" 200) \
  || die "gpu node pool creation failed (see artifacts/nodepool_vla-gpu-np.json)"
[[ -n "$POOL_GPU" ]] || die "gpu node pool id empty"
# --kubernetes-config alone. Passing --nodepool-info in the same call rewrites the
# whole node-pool spec and silently drops the labels/taints, which the GPU Job then
# fails to match. Verify instead of trusting the exit code.
aliyun cs modify-cluster-node-pool --cluster-id "$CLUSTER_ID" --nodepool-id "$POOL_GPU" \
  --kubernetes-config '{"labels":[{"key":"vla-role","value":"gpu"}],"taints":[{"key":"nvidia.com/gpu","value":"present","effect":"NoSchedule"}]}' \
  --region "$REGION" >/dev/null 2>&1
sleep 8
GPU_LABELS=$(aliyun cs describe-cluster-node-pool-detail --cluster-id "$CLUSTER_ID" \
             --nodepool-id "$POOL_GPU" --region "$REGION" 2>/dev/null \
             | jq -r '[.kubernetes_config.labels[]?.key]|join(",")')
GPU_TAINTS=$(aliyun cs describe-cluster-node-pool-detail --cluster-id "$CLUSTER_ID" \
             --nodepool-id "$POOL_GPU" --region "$REGION" 2>/dev/null \
             | jq -r '[.kubernetes_config.taints[]?.key]|join(",")')
log "gpu pool labels=[$GPU_LABELS] taints=[$GPU_TAINTS]"
[[ "$GPU_LABELS" == *vla-role* && "$GPU_TAINTS" == *nvidia.com/gpu* ]] \
  || die "gpu pool label/taint patch did not stick (labels=[$GPU_LABELS] taints=[$GPU_TAINTS])"
log "gpu node pool $POOL_GPU"; save POOL_GPU "$POOL_GPU"

# CPU pool for the headless preflight probe: a preflight mistake then costs
# ~0.4 CNY/h instead of a GPU hour
POOL_CPU=$(mk_pool vla-cpu-np "$(echo '["ecs.g7.2xlarge","ecs.c7.2xlarge"]' | jq -Rc 'fromjson? // .')" 100) \
  || die "cpu node pool creation failed (see artifacts/nodepool_vla-cpu-np.json)"
[[ -n "$POOL_CPU" ]] || die "cpu node pool id empty"
log "cpu node pool $POOL_CPU"; save POOL_CPU "$POOL_CPU"

{
  echo "# Checklist - stage3a (network + cluster)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
  echo "| region / zone | $REGION / $ZONE |"
  echo "| resource group | $RG |"
  echo "| vpc | $VPC_ID (ACR-linked) |"
  echo "| node / pod vswitch | $VSW_NODE / $VSW_POD |"
  echo "| security group | $SG |"
  echo "| cluster | $CLUSTER_ID |"
  echo "| kubeconfig | $KC |"
  echo "| gpu node pool | $POOL_GPU (desired_size=0) |"
  echo "| cpu node pool | $POOL_CPU (desired_size=0) |"
  echo "| gpu instance types | $GPU_TYPES_STOCKED |"
  echo
  echo "**STAGE3A PASSED** - nothing is billing yet: both pools are at 0 nodes"
} > "$CK/stage3a.md"
bash "$NOTIFY" "[vla/stage3a] cluster $CLUSTER_ID ready, pools at 0 nodes" >/dev/null 2>&1
say "STAGE3A PASSED"