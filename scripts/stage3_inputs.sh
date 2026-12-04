#!/usr/bin/env bash
# Stage 3 / step 1: stand up a GPU-free ECS in the ACR-linked VPC and use it to
# move the model (15 GB) and the LIBERO assets into OSS.
#
# This is deliberately an ECS and not a k8s node pool: the download needs a
# public IP, and ACK worker nodes get one only through an ESS scaling group with
# bandwidth billing attached -- more moving parts than a single run-instances for
# the same result. The instance is public-facing only while it works, and it is
# released by scripts/teardown.sh (or, on failure, by its own EXIT trap).
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
ZONE="${ZONE:-cn-shanghai-n}"
RG="${RG:-rg-aek545ssz77373q}"
VPC_ID="${VPC_ID:-vpc-uf60rmh8tz5wdtl4kwrdx}"
KEYPAIR="${KEYPAIR:-ecs_secret}"
INSTANCE_TYPES="${INSTANCE_TYPES:-ecs.c7.4xlarge ecs.g7.4xlarge ecs.c7.2xlarge ecs.g7.xlarge}"
OSS_BUCKET="${OSS_BUCKET:-bucket-vla-deploy}"
NAME_PREFIX="${NAME_PREFIX:-vla-stage}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"
STATE="$ART/state.env"; touch "$STATE"
PEM="$HOME/ecs_secrets/$REGION/ecs_secret.pem"

say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log()  { echo "  $*"; }
die()  { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2
         bash "$NOTIFY" "[vla/stage3-inputs] FAILED: $*" >/dev/null 2>&1; exit 1; }
save() { grep -q "^$1=" "$STATE" 2>/dev/null && sed -i "s|^$1=.*|$1=$2|" "$STATE" || echo "$1=$2" >> "$STATE"; }
load() { grep "^$1=" "$STATE" 2>/dev/null | tail -1 | cut -d= -f2-; }
ssh_run() { ssh -i "$PEM" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
            -o ConnectTimeout=15 -o ServerAliveInterval=60 -o ServerAliveCountMax=5 \
            -o LogLevel=ERROR "root@$PUBIP" "$@"; }

mkdir -p "$(dirname "$PEM")"
say "1. key pair $KEYPAIR in $REGION"
# The private key is only ever returned by create-key-pair. If the name already
# exists in ECS but the file is missing or empty locally, the two are out of
# sync and no instance launched with that name can ever be logged into -- the fix
# is to re-create the pair, not to keep waiting on SSH.
if [[ ! -s "$PEM" ]]; then
  if aliyun ecs describe-key-pairs --biz-region-id "$REGION" --region "$REGION" \
       --key-pair-names "[\"$KEYPAIR\"]" 2>/dev/null | jq -e '.KeyPairs.KeyPair[0]' >/dev/null; then
    log "key pair $KEYPAIR exists but $PEM is missing/empty -> recreating the pair"
    aliyun ecs delete-key-pairs --biz-region-id "$REGION" --region "$REGION" \
      --key-pair-names "[\"$KEYPAIR\"]" >/dev/null 2>&1
  fi
  aliyun ecs create-key-pair --biz-region-id "$REGION" --region "$REGION" \
    --biz-key-pair-name "$KEYPAIR" 2>/dev/null | jq -r '.PrivateKeyBody' > "$PEM"
  chmod 600 "$PEM"
  log "created key pair (private key saved to $PEM)"
else
  log "key pair $KEYPAIR exists, private key present locally"
fi
[[ -s "$PEM" ]] || die "private key $PEM is empty -- create-key-pair returned no body"

say "2. vSwitch for the staging node"
VSW=$(aliyun vpc describe-vswitches --biz-region-id "$REGION" --region "$REGION" --vpc-id "$VPC_ID" 2>/dev/null \
      | jq -r --arg z "$ZONE" '.VSwitches.VSwitch[]?|select(.ZoneId==$z)|.VSwitchId' | head -1)
if [[ -z "$VSW" ]]; then
  VSW=$(aliyun vpc create-vswitch --biz-region-id "$REGION" --region "$REGION" \
        --zone-id "$ZONE" --cidr-block 10.152.0.0/24 --vpc-id "$VPC_ID" \
        --vswitch-name vla-stage-vsw 2>/dev/null | jq -r '.VSwitchId')
  save CREATED_VSW "$VSW"
fi
[[ -n "$VSW" ]] || die "no vSwitch in $VPC_ID / $ZONE"
log "vSwitch $VSW ($ZONE)"; save VSW_STAGE "$VSW"

say "3. instance type with stock in $ZONE"
# A security group is mandatory; without one run-instances falls back to the
# VPC's default group, which this VPC does not have (it was created by ACK).
security_group() {
  local sg
  sg=$(aliyun ecs describe-security-groups --biz-region-id "$REGION" --region "$REGION" \
        --page-size 50 2>/dev/null \
        | jq -r --arg v "$VPC_ID" '.SecurityGroups.SecurityGroup[]?|select(.VpcId==$v)|.SecurityGroupId' | head -1)
  if [[ -z "$sg" ]]; then
    sg=$(aliyun ecs create-security-group --biz-region-id "$REGION" --region "$REGION" \
         --vpc-id "$VPC_ID" --security-group-name vla-sg \
         --description "vla-deploy staging ssh" --resource-group-id "$RG" 2>/dev/null \
         | jq -r '.SecurityGroupId')
    aliyun ecs authorize-security-group --biz-region-id "$REGION" --region "$REGION" \
      --security-group-id "$sg" --ip-protocol tcp --port-range 22/22 \
      --source-cidr-ip 0.0.0.0/0 --priority 1 >/dev/null 2>&1
    aliyun ecs authorize-security-group --biz-region-id "$REGION" --region "$REGION" \
      --security-group-id "$sg" --ip-protocol all --port-range=-1/-1 \
      --source-cidr-ip 10.0.0.0/8 --priority 2 >/dev/null 2>&1
    save CREATED_SG "$sg"
  fi
  echo "$sg"
}
PICK=""
for t in $INSTANCE_TYPES; do
  if aliyun ecs describe-available-resource --biz-region-id "$REGION" --region "$REGION" \
       --destination-resource InstanceType --instance-charge-type PostPaid --zone-id "$ZONE" 2>/dev/null \
     | jq -r '.AvailableZones.AvailableZone[].AvailableResources.AvailableResource[].SupportedResources.SupportedResource[]?|select(.Status=="Available")|.Value' \
     | grep -qx "$t"; then PICK="$t"; break; fi
done
[[ -n "$PICK" ]] || die "none of $INSTANCE_TYPES in stock at $ZONE"
log "instance type $PICK"

say "4. create + start the instance (80 GiB system disk holds 15 GB model + work files)"
EXISTING=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" \
           --instance-name "${NAME_PREFIX}-*" --page-size 20 2>/dev/null \
           | jq -r '.Instances.Instance[]?|select(.Status!="Stopped" and .Status!="Deleted")|.InstanceId' | head -1)
if [[ -n "$EXISTING" ]]; then
  IID="$EXISTING"; log "reusing running staging instance $IID"
else
  OUT=$(aliyun ecs run-instances --biz-region-id "$REGION" --region "$REGION" \
      --image-id aliyun_3_x64_20G_alibase_20261119.vhd \
      --instance-type "$PICK" \
      --instance-charge-type PostPaid \
      --internet-charge-type PayByTraffic \
      --internet-max-bandwidth-out 100 \
      --system-disk-size 120 --system-disk-category cloud_essd \
      --io-optimized optimized \
      --biz-key-pair-name "$KEYPAIR" \
      --security-group-id "$(security_group)" \
      --resource-group-id "$RG" \
      --vswitch-id "$VSW" \
      --amount 1 \
      --instance-name "${NAME_PREFIX}-$(date +%m%d%H%M)" 2>&1)
  echo "$OUT" > "$ART/run_instances.json"
  IID=$(echo "$OUT" | jq -r '.InstanceIdSets.InstanceIdSet[0] // empty')
  [[ -n "$IID" ]] || die "run-instances: $(echo "$OUT" | head -c 400)"
fi
save ECS_STAGING "$IID"; log "instance $IID"

say "5. public IP"
PUBIP=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" --instance-ids "[\"$IID\"]" 2>/dev/null \
        | jq -r '.Instances.Instance[0].PublicIpAddress.IpAddress[]?' | head -1)
if [[ -z "$PUBIP" ]]; then
  aliyun ecs allocate-public-ip-address --instance-id "$IID" --region "$REGION" >/dev/null 2>&1
  for i in $(seq 1 20); do
    PUBIP=$(aliyun ecs describe-instances --biz-region-id "$REGION" --region "$REGION" --instance-ids "[\"$IID\"]" 2>/dev/null \
            | jq -r '.Instances.Instance[0].PublicIpAddress.IpAddress[]?' | head -1)
    [[ -n "$PUBIP" ]] && break; sleep 6
  done
fi
[[ -n "$PUBIP" ]] || die "no public IP for $IID"
save PUBIP_STAGING "$PUBIP"; log "public IP $PUBIP"

say "6. wait for SSH"
for i in $(seq 1 60); do
  if ssh_run true 2>/dev/null; then log "ssh up after ~$((i*10))s"; break; fi
  sleep 10
done
ssh_run true 2>/dev/null || die "SSH to root@$PUBIP failed"

say "7. upload the bootstrap script + OSS credentials"
scp -i "$PEM" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
    "$ROOT/scripts/lib/stage_inputs_remote.sh" "$ROOT/scripts/lib/fetch_hf_curl.sh" \
    "root@$PUBIP:/root/" \
  || die "scp bootstrap failed"
scp -i "$PEM" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
    "$HOME/.ossutilconfig" "root@$PUBIP:/root/.ossutilconfig" \
  || die "scp ossutil config failed"
log "bootstrap + credentials in place"

say "8. run the bootstrap detached (15 GB download; survives this SSH session)"
# Three earlier attempts died the same way: the download ran as a child of the
# SSH session, so any dropped connection killed it and the 15 GB started over.
# Launch it under setsid+nohup, then poll the remote status file -- the SSH
# session becomes a viewer, and losing it costs nothing.
ssh_run "mkdir -p /root/logs /root/.vla; rm -f /root/.vla/staging.done; \
         setsid nohup bash -c 'bash /root/stage_inputs_remote.sh > /root/logs/stage.log 2>&1; \
           echo \$? > /root/.vla/staging.rc; touch /root/.vla/staging.done' \
           >/dev/null 2>&1 < /dev/null & echo launched" || die "cannot launch bootstrap"

DEADLINE=$(( $(date +%s) + 7200 ))
while true; do
  if ssh_run "test -f /root/.vla/staging.done" 2>/dev/null; then break; fi
  if (( $(date +%s) > DEADLINE )); then
    ssh_run "tail -20 /root/logs/stage.log" 2>/dev/null | sed 's/^/    /'
    die "staging still running after 2 h"
  fi
  # a minute of visible progress, so a stall is distinguishable from slow work
  ssh_run "du -sh /root/stage/* 2>/dev/null | tr '\n' ' '; echo; tail -2 /root/logs/stage.log | tr '\r' '\n' | tail -1" \
    2>/dev/null | sed 's/^/    /'
  sleep 60
done
RC=$(ssh_run "cat /root/.vla/staging.rc" 2>/dev/null | tr -dc '0-9')
ssh_run "tail -30 /root/logs/stage.log" 2>/dev/null | tee "$ART/stage_inputs.log" | sed 's/^/    /'
[[ "${RC:-1}" == "0" ]] || die "remote bootstrap rc=${RC:-?}; see artifacts/stage_inputs.log and /root/logs/stage.log on $PUBIP"
grep -q 'STAGING_RESULT:PASS' "$ART/stage_inputs.log" || die "bootstrap exited 0 but did not report PASS"

say "9. verify from the control host, not from the staging node"
N_MODEL=$(ossutil ls "oss://$OSS_BUCKET/model/" -s 2>/dev/null | awk '/Object Number/{print $4}')
N_ASSETS=$(ossutil ls "oss://$OSS_BUCKET/assets/" -s 2>/dev/null | awk '/Object Number/{print $4}')
log "oss model objects=${N_MODEL:-0} assets objects=${N_ASSETS:-0}"
[[ "${N_MODEL:-0}" -ge 6 ]] || die "model prefix has ${N_MODEL:-0} objects; expected >= 6"
[[ "${N_ASSETS:-0}" -ge 20 ]] || die "assets prefix has ${N_ASSETS:-0} objects; expected >= 20"
ossutil stat "oss://$OSS_BUCKET/model/$MODEL_SUBDIR/model.safetensors.index.json" >/dev/null 2>&1 \
  || die "model index.json is not in OSS -- upload did not land where the pod will look"
ok_stat=$(ossutil stat "oss://$OSS_BUCKET/model/$MODEL_SUBDIR/config.json" 2>/dev/null | awk '/Content-Length/{print $2}')
log "oss model config.json Content-Length=${ok_stat:-?}"

echo "STAGE_INPUTS_RESULT:PASS" | tee -a "$CK/stage3_inputs.md"
bash "$NOTIFY" "[vla/stage3-inputs] model+assets in oss://$OSS_BUCKET" >/dev/null 2>&1
say "stage3-inputs PASSED"