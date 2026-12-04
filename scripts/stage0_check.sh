#!/usr/bin/env bash
# Stage 0: environment, resource and custom pre-checks. READ-ONLY, no spend.
#
# Each check appends to checklists/stage0.md so the pass/fail state is a document
# rather than a memory, and any blocking failure stops the run before money is
# spent.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REGION="${REGION:-cn-shanghai}"
ZONE="${ZONE:-cn-shanghai-n}"
RG="${RG:-rg-aek545ssz77373q}"
ACR_INSTANCE="${ACR_INSTANCE:-cri-49hkfmbw85y3jjt4}"
ACR_REPO_ID="${ACR_REPO_ID:-crr-683kadg3sy0lnny8}"
OSS_BUCKET="${OSS_BUCKET:-bucket-vla-deploy}"
GITHUB_REPO="${GITHUB_REPO:-liutiegen/test_vla_deploy}"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
PY="$ROOT/.venv/bin/python"
MD="$CK/stage0.md"

PASS=0; FAIL=0; WARN=0
say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
ok()   { printf '  \033[32mPASS\033[0m %s\n' "$*"; echo "- PASS | $*" >> "$MD"; PASS=$((PASS+1)); }
bad()  { printf '  \033[31mFAIL\033[0m %s\n' "$*"; echo "- **FAIL** | $*" >> "$MD"; FAIL=$((FAIL+1)); }
warn() { printf '  \033[33mWARN\033[0m %s\n' "$*"; echo "- WARN | $*" >> "$MD"; WARN=$((WARN+1)); }

{
  echo "# Checklist - stage0 (environment / resources / pre-checks)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "## config.environment.local.necessary_cli_tools"
  echo
} > "$MD"

say "1. required CLI tools"
for t in git uv ossutil gh aliyun kubectl jq python3 bc openssl curl unzip ssh scp; do
  if command -v "$t" >/dev/null 2>&1; then ok "cli: $t ($(command -v $t))"; else bad "cli: $t missing"; fi
done
[[ -x "$PY" ]] && ok "project venv python ($PY)" || bad "project venv missing ($PY)"

say "2. aliyun credential"
if aliyun sts GetCallerIdentity >/dev/null 2>&1; then
  IDENT=$(aliyun sts GetCallerIdentity | jq -r '"\(.IdentityType) \(.AccountId) \(.PrincipalId)"')
  ok "aliyun identity: $IDENT"
else
  bad "aliyun credentials not usable"
fi
if aliyun configure list 2>/dev/null | grep -q '^default'; then
  ok "aliyun profile default (region=$(aliyun configure list 2>/dev/null | awk '/^default/{print $5}'))"
else
  bad "no default aliyun profile"
fi

say "3. resource group + budget"
RGOUT=$(aliyun resourcemanager get-resource-group --resource-group-id "$RG" 2>&1)
if echo "$RGOUT" | jq -e '.ResourceGroup.Status == "OK"' >/dev/null 2>&1; then
  ok "resource group $RG ($(echo "$RGOUT" | jq -r '.ResourceGroup.DisplayName'))"
  echo "$RGOUT" | jq -r '.ResourceGroup.RegionStatuses.RegionStatus[]?.RegionId' | grep -qx "$REGION" \
    && ok "resource group covers $REGION" || warn "resource group has no explicit status for $REGION"
else
  bad "resource group $RG not OK: $(echo "$RGOUT" | head -c 200)"
fi
BAL=$(aliyun bssopenapi query-account-balance 2>/dev/null | jq -r '.Data.AvailableAmount // ""')
if [[ -n "$BAL" ]] && awk "BEGIN{exit !($BAL > 30)}"; then
  ok "account balance $BAL CNY (a gn7i 24G node-hour is ~9.7 CNY)"
else
  warn "account balance ${BAL:-unknown} CNY -- postpaid launch reserves ~3 h of the rate"
fi

say "4. strategy.pre_check: user-provisioned GitHub repo + ACR repo, and their binding"
REPO=$(aliyun cr get-repository --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" --region "$REGION" 2>&1)
if echo "$REPO" | jq -e '.IsSuccess == true' >/dev/null 2>&1; then
  NS=$(echo "$REPO" | jq -r .RepoNamespaceName); RN=$(echo "$REPO" | jq -r .RepoName)
  ok "acr repo $NS/$RN id=$(echo "$REPO" | jq -r .RepoId) buildType=$(echo "$REPO" | jq -r .RepoBuildType)"
  echo "  ACR_NAMESPACE=$NS ACR_REPO=$RN" >> "$MD"
else
  bad "acr repo $ACR_REPO_ID missing: $(echo "$REPO" | head -c 200)"
fi
BIND=$(aliyun cr get-repo-source-code-repo --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" --region "$REGION" 2>&1)
if [[ "$(echo "$BIND" | jq -r '.CodeRepoDomain // ""')" == "https://github.com" ]] && \
   [[ "$(echo "$BIND" | jq -r '.CodeRepoName // ""')" == "test_vla_deploy" ]]; then
  ok "source binding: $(echo "$BIND" | jq -r '.CodeRepoDomain + "/" + .CodeRepoNamespaceName + "/" + .CodeRepoName')"
else
  bad "ACR repo not bound to github.com/liutiegen/test_vla_deploy: $(echo "$BIND" | head -c 240)"
fi
if gh repo view "$GITHUB_REPO" >/dev/null 2>&1; then
  ok "github repo $GITHUB_REPO reachable (isEmpty=$(gh repo view "$GITHUB_REPO" --json isEmpty -q .isEmpty))"
else
  bad "github repo $GITHUB_REPO not reachable with gh"
fi

say "5. stage2.available_source_registry present in the artifact-subscription rules"
RULES=$(aliyun cr list-artifact-subscription-rule --instance-id "$ACR_INSTANCE" --region "$REGION" 2>&1)
echo "$RULES" | jq -r '.Rules[]? | "    rule=\(.RuleId) src=\(.SourceDomain)/\(.SourceNamespaceName)/\(.SourceRepoName) -> \(.NamespaceName)/\(.RepoName):\(.TagRegexp)"'
if echo "$RULES" | jq -e '[.Rules[]?|select(.SourceDomain=="docker.m.daocloud.io")]|length>=1' >/dev/null 2>&1; then
  ok "artifact-subscription rule with source docker.m.daocloud.io"
else
  bad "no artifact-subscription rule with source docker.m.daocloud.io (strategy.pull_base_image cannot run)"
fi

say "6. base image already mirrored (vLLM 0.34.0, carries torch 2.14 + CUDA 13)"
BASE_REPO=$(aliyun cr list-repository --instance-id "$ACR_INSTANCE" --repo-name test --repo-namespace-name test-llm-compressor --region "$REGION" 2>/dev/null | jq -r '.Repositories[]?|select(.RepoName=="test")|.RepoId' | head -1)
if [[ -n "$BASE_REPO" ]]; then
  if aliyun cr list-repo-tag --instance-id "$ACR_INSTANCE" --repo-id "$BASE_REPO" --region "$REGION" 2>/dev/null \
      | jq -e '[.Images[]?|select(.Tag=="v0.34.0")]|length>=1' >/dev/null 2>&1; then
    ok "base image test-llm-compressor/test:v0.34.0 present"
  else
    bad "base image tag v0.34.0 absent; stage2 must pull it first"
  fi
else
  bad "namespace test-llm-compressor has no repo 'test'"
fi

say "7. OSS bucket + credentials"
if ossutil ls "oss://$OSS_BUCKET/" >/dev/null 2>&1; then
  ok "OSS bucket $OSS_BUCKET reachable"
else
  bad "OSS bucket $OSS_BUCKET not reachable with ~/.ossutilconfig"
fi
[[ -s ~/.ossutilconfig ]] && ok "~/.ossutilconfig present" || bad "~/.ossutilconfig missing"

say "8. ACR VPC endpoint (decides which registry host the cluster must use)"
EP=$(aliyun cr get-instance-vpc-endpoint --instance-id "$ACR_INSTANCE" --region "$REGION" 2>&1)
echo "$EP" | jq -c '.LinkedVpcs[]?' | sed 's/^/    /'
VPC_LINKED=$(echo "$EP" | jq -r '.LinkedVpcs[]?.VpcId' | head -1)
if [[ -n "$VPC_LINKED" ]]; then
  ok "ACR VPC endpoint enabled on $VPC_LINKED (cluster must live in this VPC for in-VPC pulls)"
else
  bad "ACR instance has no linked VPC -- in-cluster pulls would go over the public internet"
fi
if aliyun vpc describe-vpcs --biz-region-id "$REGION" --region "$REGION" --vpc-id "$VPC_LINKED" >/dev/null 2>&1; then
  ok "VPC $VPC_LINKED exists in $REGION"
fi

say "9. GPU supply for the configured 24 GiB types"
WANT=$("$PY" -c "import sys;sys.path.insert(0,'$ROOT/src');from common.config import GPU_INSTANCE_TYPES;print(','.join(GPU_INSTANCE_TYPES))" 2>/dev/null)
STOCK=$(aliyun ecs describe-available-resource --biz-region-id "$REGION" --region "$REGION" \
  --destination-resource InstanceType --instance-charge-type PostPaid --zone-id "$ZONE" 2>/dev/null \
  | jq -r --arg w "$WANT" '($w|split(",")) as $want
      | [.AvailableZones.AvailableZone[].AvailableResources.AvailableResource[]
         .SupportedResources.SupportedResource[]?
         | select(.Value as $v | $want | index($v)) | select(.Status=="Available") | .Value] | unique | join(",")')
echo "    configured=$WANT stocked=${STOCK:-none} (zone $ZONE)"
if [[ -n "$STOCK" ]]; then ok "GPU stock at $ZONE: $STOCK"; else bad "no stock for $WANT at $ZONE"; fi
# snapshot the whole region too: zone-level stock moves, and the pool may need
# to fall back to another zone inside the same VPC
for z in $(aliyun ecs describe-available-resource --biz-region-id "$REGION" --region "$REGION" \
            --destination-resource InstanceType --instance-charge-type PostPaid 2>/dev/null \
          | jq -r '.AvailableZones.AvailableZone[].ZoneId'); do
  ZS=$(aliyun ecs describe-available-resource --biz-region-id "$REGION" --region "$REGION" \
        --destination-resource InstanceType --instance-charge-type PostPaid --zone-id "$z" 2>/dev/null \
      | jq -r --arg w "$WANT" '($w|split(",")) as $want
          | [.AvailableZones.AvailableZone[].AvailableResources.AvailableResource[]
             .SupportedResources.SupportedResource[]?
             | select(.Value as $v | $want | index($v)) | select(.Status=="Available") | .Value] | unique | join(",")')
  [[ -n "$ZS" ]] && echo "    $z: $ZS" && echo "- INFO | gpu stock $z: $ZS" >> "$MD"
done

say "10. GPU price (budget arithmetic, not a guess)"
PRICE=$(aliyun ecs describe-price --biz-region-id "$REGION" --region "$REGION" \
  --instance-type "$(echo "$WANT" | cut -d, -f1)" --price-unit Hour --resource-type instance \
  --amount 1 --instance-network-type vpc --system-disk-category cloud_essd --system-disk-size 80 2>/dev/null \
  | jq -r '.PriceInfo.Price.OriginalPrice')
ok "hourly rate for $(echo "$WANT" | cut -d, -f1) = ${PRICE:-unknown} CNY/h"

say "11. inputs currently in OSS"
# `ossutil ls -s` prints "Object Number is: N"; taking `$3` yields "is:" and a
# naive grep for the label reports an empty prefix as present. Parse the number.
for p in model/ assets/; do
  N=$(ossutil ls "oss://$OSS_BUCKET/$p" -s 2>/dev/null | awk '/Object Number/{print $4}')
  N=${N:-0}
  if [[ "$N" -gt 0 ]]; then
    ok "oss://$OSS_BUCKET/$p present ($N objects)"
  else
    warn "oss://$OSS_BUCKET/$p empty (stage3_inputs prepares it)"
  fi
done

{
  echo
  echo "## Summary"
  echo
  echo "- passed: $PASS / failed: **$FAIL** / warnings: $WARN"
  echo
  if [[ $FAIL -eq 0 ]]; then echo "**STAGE0 PASSED**"; else echo "**STAGE0 FAILED - do not proceed**"; fi
} >> "$MD"

printf '\n\033[36m== summary: %s passed, %s failed, %s warnings ==\033[0m\n' "$PASS" "$FAIL" "$WARN"
[[ $FAIL -eq 0 ]] || exit 1