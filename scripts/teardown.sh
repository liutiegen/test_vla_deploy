#!/usr/bin/env bash
# Release every billable resource this run created, then prove it.
#
# Cost discipline is the point: a GPU node bills whether or not a Pod is using
# it, so teardown must be callable at any moment -- after success, after failure,
# or right now by a human who is about to close the laptop.
#
# Two rules learned the hard way:
#   * Only touch resources whose names this project creates. The account is
#     shared; `scale all pools to 0` / `delete every ECS` destroys someone
#     else's run.
#   * Be idempotent. A re-run against an already-clean account must exit 0 in
#     seconds with a verdict, not spin through every wait loop and then die at
#     the last step because `set -u` met an unset variable.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$CK"
NOTIFY="$ROOT/scripts/lib/notify.sh"
STATE="$ART/state.env"
MD="$CK/teardown.md"

REGION="${REGION:-cn-shanghai}"
RG="${RG:-rg-aek545ssz77373q}"
ACR_INSTANCE="${ACR_INSTANCE:-cri-49hkfmbw85y3jjt4}"
# every name this project creates; nothing outside this list is ever deleted
ECS_NAME_GLOB="${ECS_NAME_GLOB:-vla-*}"
CLUSTER_NAME_GLOB="${CLUSTER_NAME_GLOB:-vla-*}"
VSW_NAME_GLOB="${VSW_NAME_GLOB:-vla-*}"
SG_NAME="${SG_NAME:-vla-sg}"

say() { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log() { echo "  $*"; }
row() { echo "| $1 | $2 |" >> "$MD"; }
load() { grep "^$1=" "$STATE" 2>/dev/null | tail -1 | cut -d= -f2-; }

{
  echo "# Checklist - teardown"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
} > "$MD"

say "1. ECS instances named $ECS_NAME_GLOB (staging / prep nodes)"
REMOVED=0
for iid in $(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" \
               --page-size 100 2>/dev/null \
             | jq -r --arg g "$ECS_NAME_GLOB" \
               '.Instances.Instance[]?|select(.InstanceName|test($g))|.InstanceId'); do
  aliyun ecs modify-instance-attribute --instance-id "$iid" --region "$REGION" \
    --deletion-protection false >/dev/null 2>&1
  aliyun ecs delete-instance --instance-id "$iid" --biz-force true --force-stop true \
    --region "$REGION" >/dev/null 2>&1
  log "force-released $iid"
  row "ecs $iid" "released"
  REMOVED=$((REMOVED+1))
done
log "released: $REMOVED"

say "2. ACK clusters named $CLUSTER_NAME_GLOB (node pools first: that is the cost)"
for cid in $(aliyun cs describe-clusters-v1 --region "$REGION" 2>/dev/null \
               | jq -r --arg g "$CLUSTER_NAME_GLOB" '.clusters[]?|select(.name|test($g))|.cluster_id'); do
  log "cluster $cid"
  # finished Pods pin nodes and stall a scale-down, so clear them before scaling
  KC="$HOME/.kube/config_$cid"
  if [[ -s "$KC" ]]; then
    kubectl --kubeconfig "$KC" delete jobs --all -A --ignore-not-found >/dev/null 2>&1
    kubectl --kubeconfig "$KC" delete pods --all -A --field-selector=status.phase=Succeeded \
      --ignore-not-found >/dev/null 2>&1
  fi
  for pool in $(aliyun cs describe-cluster-node-pools --cluster-id "$cid" --region "$REGION" 2>/dev/null \
                 | jq -r '.nodepools[]?.nodepool_info.nodepool_id'); do
    # --count is a DELTA: 0 is ignored and returns success, leaving nodes billing.
    cur=$(aliyun cs describe-cluster-node-pool-detail --cluster-id "$cid" \
          --nodepool-id "$pool" --region "$REGION" 2>/dev/null \
          | jq -r '.status.desired_nodes // 0')
    if [[ "$cur" =~ ^[0-9]+$ ]] && (( cur > 0 )); then
      aliyun cs scale-cluster-node-pool --cluster-id "$cid" --nodepool-id "$pool" \
        --count "-$cur" --region "$REGION" >/dev/null 2>&1
      log "  pool $pool: -$cur"
    else
      aliyun cs scale-cluster-node-pool --cluster-id "$cid" --nodepool-id "$pool" \
        --count 0 --region "$REGION" >/dev/null 2>&1
      log "  pool $pool already at 0"
    fi
    row "pool $pool" "scaled to 0"
  done
  # desired_size=0 is NOT a released instance: the ESS ECS keeps billing until
  # it is actually gone, and it carries deletion protection
  for iid in $(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" \
                 --instance-name "worker-k8s-for-cs-$cid*" --page-size 100 2>/dev/null \
               | jq -r '.Instances.Instance[]?|select(.Status!="Stopped")|.InstanceId'); do
    aliyun ecs modify-instance-attribute --instance-id "$iid" --region "$REGION" \
      --deletion-protection false >/dev/null 2>&1
    aliyun ecs delete-instance --instance-id "$iid" --biz-force true --force-stop true \
      --region "$REGION" >/dev/null 2>&1
    log "  worker ecs $iid released"
    row "worker $iid" "released"
  done
  aliyun cs modify-cluster --cluster-id "$cid" --deletion-protection false \
    --region "$REGION" >/dev/null 2>&1
  OUT=$(aliyun cs delete-cluster --cluster-id "$cid" --retain-all-resources false \
        --keep-slb false --region "$REGION" 2>&1)
  TASK=$(echo "$OUT" | jq -r '.task_id // empty' 2>/dev/null)
  if [[ -n "$TASK" ]]; then
    bash "$ROOT/scripts/lib/WaitTask.sh" \
      --repeat-command "aliyun cs describe-task-info --task-id $TASK --region $REGION" \
      --condition '"state": *"fail"|"state": *"success"' \
      --poll-interval 20 --max-time 1800 > "$ART/delete_cluster_task.json" 2>&1 || true
  fi
  row "cluster $cid" "deleted"
  log "  cluster $cid deletion requested"
done

say "3. vSwitches + security group this project created (inside the shared VPC)"
VPC_ID="${VPC_ID:-$(load VPC_ID)}"
VPC_ID="${VPC_ID:-vpc-uf60rmh8tz5wdtl4kwrdx}"
for vid in $(aliyun vpc describe-vswitches --biz-region-id "$REGION" --region "$REGION" \
               --vpc-id "$VPC_ID" 2>/dev/null \
             | jq -r --arg g "$VSW_NAME_GLOB" '.VSwitches.VSwitch[]?|select(.VSwitchName|test($g))|.VSwitchId'); do
  # A deleted cluster leaves its SNAT entries behind, and they hold the vSwitch
  for ngw in $(aliyun vpc describe-nat-gateways --biz-region-id "$REGION" --region "$REGION" \
                 --vpc-id "$VPC_ID" 2>/dev/null | jq -r '.NatGateways.NatGateway[]?.NatGatewayId'); do
    aliyun vpc describe-snat-table-entries --biz-region-id "$REGION" --region "$REGION" \
      --nat-gateway-id "$ngw" 2>/dev/null \
      | jq -r --arg v "$vid" '.SnatTableEntries.SnatTableEntry[]?
            |select(.SourceVSwitchId==$v)|"\(.SnatTableId) \(.SnatEntryId)"' \
      | while read -r table entry; do
          [[ -z "$table" ]] && continue
          aliyun vpc delete-snat-entry --biz-region-id "$REGION" --region "$REGION" \
            --snat-table-id "$table" --snat-entry-id "$entry" >/dev/null 2>&1
          log "  snat $entry removed"
        done
  done
  # deletion is asynchronous and can fail while the cluster's SNAT entry lingers;
  # reporting "deleted" from the exit code alone is exactly how a teardown lies
  if aliyun vpc delete-vswitch --biz-region-id "$REGION" --region "$REGION" \
       --vswitch-id "$vid" >/dev/null 2>&1; then
    log "vswitch $vid delete requested"
    row "vswitch $vid" "delete requested"
  else
    log "vswitch $vid delete FAILED (still referenced?)"
    row "vswitch $vid" "**delete failed**"
  fi
done
for sg in $(aliyun ecs describe-security-groups --biz-region-id "$REGION" --region "$REGION" \
              --page-size 100 2>/dev/null \
            | jq -r --arg n "$SG_NAME" '.SecurityGroups.SecurityGroup[]?|select(.SecurityGroupName==$n)|.SecurityGroupId'); do
  aliyun ecs delete-security-group --biz-region-id "$REGION" --region "$REGION" \
    --security-group-id "$sg" >/dev/null 2>&1
  log "security group $sg deleted"
  row "security group $sg" "deleted"
done

say "3b. ESS stragglers: an ECS that survived its pool's scale-in"
# Scaling a pool to desired=0 does not delete the instance: ESS leaves it Running
# with DeletionProtection=true, and it keeps billing. Name-scoped so shared
# resources are never touched.
for iid in $(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" \
               --page-size 100 2>/dev/null \
             | jq -r --arg rg "$RG" '.Instances.Instance[]?|select(.ResourceGroupId==$rg)
                 |select(.InstanceName|test("k8s-for-cs|^vla-"))|.InstanceId'); do
  aliyun ecs modify-instance-attribute --instance-id "$iid" --region "$REGION" \
    --deletion-protection false >/dev/null 2>&1
  aliyun ecs delete-instance --instance-id "$iid" --biz-force true --force-stop true \
    --region "$REGION" >/dev/null 2>&1
  log "deleted straggler $iid"
  row "straggler $iid" "deleted"
done

say "4. verification - the only numbers that matter"
# vSwitch deletion is asynchronous; count after it has had a chance to land
sleep 30
ECS_LEFT=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" --page-size 100 2>/dev/null \
           | jq -r --arg rg "$RG" '[.Instances.Instance[]?|select(.ResourceGroupId==$rg)]|length')
GPU_LEFT=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" --page-size 100 2>/dev/null \
           | jq -r --arg rg "$RG" '[.Instances.Instance[]?|select(.ResourceGroupId==$rg)|select(.InstanceType|test("gn[0-9]"))]|length')
CL_LEFT=$(aliyun cs describe-clusters-v1 --region "$REGION" 2>/dev/null \
          | jq -r --arg g "$CLUSTER_NAME_GLOB" '[.clusters[]?|select(.name|test($g))]|length')
# one transient API error here reads as "?" and turns a clean teardown into a
# failure verdict, so retry until a number comes back
VSW_LEFT=""
for i in 1 2 3 4 5; do
  VSW_LEFT=$(aliyun vpc describe-vswitches --biz-region-id "$REGION" --region "$REGION" --vpc-id "$VPC_ID" 2>/dev/null \
             | jq -r --arg g "$VSW_NAME_GLOB" '[.VSwitches.VSwitch[]?|select(.VSwitchName|test($g))]|length' 2>/dev/null)
  [[ "$VSW_LEFT" =~ ^[0-9]+$ ]] && break
  sleep 5
done
BAL=$(aliyun bssopenapi query-account-balance 2>/dev/null | jq -r '.Data.AvailableAmount // "?"')
log "ecs_in_rg=${ECS_LEFT:-?} gpu_in_rg=${GPU_LEFT:-?} clusters=${CL_LEFT:-?} vswitches=${VSW_LEFT:-?} balance=${BAL}"
row "ecs in resource group" "${ECS_LEFT:-?}"
row "gpu instances in resource group" "${GPU_LEFT:-?}"
row "project clusters" "${CL_LEFT:-?}"
row "project vswitches" "${VSW_LEFT:-?}"
row "account balance" "${BAL:-?}"

# the OSS bucket is the deliverable and is deliberately kept
NMODEL=$(ossutil ls "oss://bucket-vla-deploy/model/" -s 2>/dev/null | awk '/Object Number/{print $4}')
row "oss model objects (kept)" "${NMODEL:-0}"

CLEAN=1
[[ "${ECS_LEFT:-1}"   == "0" ]] || CLEAN=0
[[ "${GPU_LEFT:-1}"   == "0" ]] || CLEAN=0
[[ "${CL_LEFT:-1}"    == "0" ]] || CLEAN=0
[[ "${VSW_LEFT:-1}"   == "0" ]] || CLEAN=0

{
  echo
  echo "## Summary"
  echo
  if [[ $CLEAN -eq 1 ]]; then
    echo "**TEARDOWN COMPLETE** - no ECS, no GPU, no cluster, no project vSwitch billing"
  else
    echo "**TEARDOWN INCOMPLETE** - review the rows above"
  fi
} >> "$MD"

bash "$NOTIFY" "[vla/teardown] ecs=${ECS_LEFT:-?} gpu=${GPU_LEFT:-?} cluster=${CL_LEFT:-?} bal=${BAL:-?}" >/dev/null 2>&1
say "TEARDOWN $( [[ $CLEAN -eq 1 ]] && echo COMPLETE || echo INCOMPLETE )"
cat "$MD"
[[ $CLEAN -eq 1 ]] || exit 1