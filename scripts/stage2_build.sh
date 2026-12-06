#!/usr/bin/env bash
# Stage 2: build the image in ACR (the cloud build machine clones GitHub, so what
# is on GitHub is exactly what gets built -- nothing is copied from this host).
#
# ACR refuses a rebuild of the same commit+tag (BUILD_SAME_BUILD_EXIST_ERROR) and
# silently reuses layers for a repeated tag on the node side, so the tag must be
# unique per content change and the digest must be checked afterwards.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REGION="${REGION:-cn-shanghai}"
ACR_INSTANCE="${ACR_INSTANCE:-cri-49hkfmbw85y3jjt4}"
ACR_REPO_ID="${ACR_REPO_ID:-crr-683kadg3sy0lnny8}"
ACR_NAMESPACE="${ACR_NAMESPACE:-test-llm-compressor}"
ACR_REPO_NAME="${ACR_REPO_NAME:-repo-vla-deploy}"
GITHUB_REPO="${GITHUB_REPO:-liutiegen/test_vla_deploy}"
BRANCH="${BRANCH:-main}"
DOCKERFILE="${DOCKERFILE:-src/docker/Dockerfile}"
TAG="${TAG:-vla-$(date +%m%d%H%M)}"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"; MD="$CK/stage2.md"

say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log()  { echo "  $*"; }
die()  { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2
         bash "$NOTIFY" "[vla/stage2] FAILED: $*" >/dev/null 2>&1; exit 1; }
row()  { echo "| $1 | $2 |" >> "$MD"; }

{
  echo "# Checklist - stage2 (image build)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
} > "$MD"

say "1. base image satisfies strategy.pull_base_image (already mirrored)"
# The base came in through the account's artifact-subscription rule
# (docker.m.daocloud.io/vllm/vllm-openai:v0.34.0 -> test-llm-compressor/test:v0.34.0).
# There is no API to "pull an arbitrary image"; asserting the mirror is present is
# the honest form of this step, and the rule id is recorded for traceability.
# Direct lookup by name. Listing the namespace and filtering client-side reads a
# partial page as "repo missing" -- the list API returned 6 of 6 repos on one call
# and an incomplete page on another, which failed this check for a repo that exists.
# Every ACR list call here is retried: these endpoints intermittently answer with
# an empty page, and an empty page read as "repo missing" blocks a build that would
# have worked. Only repeated empties are treated as a real absence.
cr_repo_id() {
  local name="$1" out="" i
  for i in 1 2 3 4 5; do
    out=$(aliyun cr list-repository --instance-id "$ACR_INSTANCE" --repo-name "$name" \
          --repo-namespace-name test-llm-compressor --region "$REGION" 2>/dev/null \
          | jq -r --arg n "$name" '.Repositories[]?|select(.RepoName==$n)|.RepoId' | head -1)
    [[ -n "$out" ]] && { echo "$out"; return 0; }
    log "repo $name: empty read (attempt $i), retrying"
    sleep 6
  done
  return 1
}
BASE_REPO=$(cr_repo_id test) || true
[[ -n "$BASE_REPO" ]] || die "repo test-llm-compressor/test not found"
# The CR list APIs intermittently return a partial page; a single empty read then
# looks like "tag missing" and blocks a build that would have worked. Retry, and
# only conclude absence after several consecutive empty answers.
BASE_DIGEST=""
for i in 1 2 3 4 5; do
  BASE_DIGEST=$(aliyun cr list-repo-tag --instance-id "$ACR_INSTANCE" --repo-id "$BASE_REPO" \
                --region "$REGION" --page-size 100 2>/dev/null \
                | jq -r '.Images[]?|select(.Tag=="v0.34.0")|.Digest' | head -1)
  [[ -n "$BASE_DIGEST" ]] && break
  log "base tag read attempt $i returned empty; retrying"
  sleep 6
done
[[ -n "$BASE_DIGEST" ]] || die "base tag v0.34.0 missing from test-llm-compressor/test (5 reads)"
log "base test-llm-compressor/test:v0.34.0 digest=$BASE_DIGEST"
row "base image" "test-llm-compressor/test:v0.34.0"
row "base digest" "$BASE_DIGEST"

say "2. code is committed and pushed to $GITHUB_REPO:$BRANCH"
cd "$ROOT"
[[ -d .git ]] || die "not a git repository -- ACR builds from GitHub, so the tree must be committed"
LOCAL_HEAD=$(git rev-parse HEAD 2>/dev/null || echo none)
REMOTE_HEAD=$(git ls-remote "https://github.com/$GITHUB_REPO" "refs/heads/$BRANCH" 2>/dev/null | cut -f1)
[[ -n "$REMOTE_HEAD" ]] || die "cannot read refs/heads/$BRANCH from $GITHUB_REPO (empty repo? push first)"
[[ "$LOCAL_HEAD" == "$REMOTE_HEAD" ]] || die "local HEAD $LOCAL_HEAD != remote $REMOTE_HEAD; push before building"
DIRTY=$(git status --porcelain | wc -l)
[[ "$DIRTY" -eq 0 ]] || die "$DIRTY uncommitted file(s): the image would not match this tree"
log "HEAD $LOCAL_HEAD on GitHub, tree clean"
row "git commit" "$LOCAL_HEAD"

say "3. build rule for dockerfile=$DOCKERFILE tag=$TAG"
RULE_OUT=$(aliyun cr create-repo-build-rule \
  --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" \
  --dockerfile-location / --dockerfile-name "$DOCKERFILE" \
  --push-type GIT_BRANCH --push-name "$BRANCH" \
  --image-tag "$TAG" --platforms linux/amd64 \
  --region "$REGION" 2>&1)
echo "$RULE_OUT" > "$ART/build_rule.json"
RULE_ID=$(echo "$RULE_OUT" | jq -r '.BuildRuleId // empty' 2>/dev/null)
[[ -n "$RULE_ID" ]] || die "create-repo-build-rule returned no BuildRuleId: $(echo "$RULE_OUT" | head -c 300)"
log "build rule $RULE_ID"
row "build rule" "$RULE_ID"
row "dockerfile" "$DOCKERFILE"
row "branch" "$BRANCH"
row "tag" "$TAG"

say "4. trigger the build"
REC_ID=""
for attempt in 1 2 3 4 5; do
  REC_OUT=$(aliyun cr create-build-record-by-rule --instance-id "$ACR_INSTANCE" \
              --repo-id "$ACR_REPO_ID" --build-rule-id "$RULE_ID" --region "$REGION" 2>&1)
  echo "$REC_OUT" > "$ART/build_record.json"
  REC_ID=$(echo "$REC_OUT" | jq -r '.BuildRecordId // empty' 2>/dev/null)
  [[ -n "$REC_ID" ]] && break
  if echo "$REC_OUT" | grep -q 'SAME_BUILD_EXIST'; then
    die "a build for this commit+tag exists; bump TAG (current $TAG)"
  fi
  log "attempt $attempt: $(echo "$REC_OUT" | head -c 160)"
  sleep 8
done
[[ -n "$REC_ID" ]] || die "no BuildRecordId after 5 attempts"
log "build record $REC_ID"
row "build record" "$REC_ID"

say "5. poll until terminal"
bash "$ROOT/scripts/wait_build.sh" --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" \
  --build-record-id "$REC_ID" --region "$REGION" --poll-interval 30 --max-time 7200
RC=$?

if [[ $RC -ne 0 ]]; then
  say "6. build failed - log length first, then the tail"
  OFFSET=$(bash "$ROOT/scripts/lib/FindLastValidOffset.sh" \
             --InstanceId "$ACR_INSTANCE" --RepoId "$ACR_REPO_ID" \
             --BuildRecordId "$REC_ID" --Region "$REGION" 2>/dev/null \
           | grep 'Last valid offset' | grep -oE '[0-9]+$')
  log "last valid log offset: ${OFFSET:-unknown}"
  if [[ -n "${OFFSET:-}" ]]; then
    aliyun cr list-repo-build-record-log --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" \
      --build-record-id "$REC_ID" --offset "$OFFSET" --region "$REGION" \
      > "$ART/build_log_tail.json" 2>&1
    jq -r '.Logs[]?.Content // empty' "$ART/build_log_tail.json" 2>/dev/null \
      | tail -80 | tee "$ART/build_log_tail.txt"
  fi
  die "image build $REC_ID failed; see artifacts/build_log_tail.txt"
fi

say "7. verify the produced image and its digest"
IMG=$(aliyun cr list-repo-tag --instance-id "$ACR_INSTANCE" --repo-id "$ACR_REPO_ID" \
      --region "$REGION" 2>/dev/null | jq -c --arg t "$TAG" '.Images[]?|select(.Tag==$t)')
[[ -n "$IMG" ]] || die "tag $TAG absent from the repo after a successful build"
DIGEST=$(echo "$IMG" | jq -r '.Digest')
SIZE=$(echo "$IMG" | jq -r '.ImageSize')
log "tag=$TAG size=$SIZE digest=$DIGEST"
row "image (vpc)" "test-acr-business-registry-vpc.$REGION.cr.aliyuncs.com/$ACR_NAMESPACE/$ACR_REPO_NAME:$TAG"
row "image (public)" "test-acr-business-registry.$REGION.cr.aliyuncs.com/$ACR_NAMESPACE/$ACR_REPO_NAME:$TAG"
row "image digest" "$DIGEST"
row "image size (B)" "$SIZE"

echo "$TAG" > "$ART/image_tag.txt"
echo "$DIGEST" > "$ART/image_digest.txt"
{
  echo
  echo "## Summary"
  echo
  echo "**STAGE2 PASSED** - tag \`$TAG\` pushed, digest \`$DIGEST\`"
} >> "$MD"
bash "$NOTIFY" "[vla/stage2] image $TAG built (digest ${DIGEST:0:16})" >/dev/null 2>&1
say "STAGE2 PASSED - tag $TAG"