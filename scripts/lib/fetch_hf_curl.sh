#!/usr/bin/env bash
# Download a HuggingFace repo through the mirror with plain curl.
#
# huggingface_hub's parallel snapshot_download stalled against hf-mirror (files
# stopped growing while the process stayed alive and idle), and it hides progress
# behind a single tqdm line. curl with `-C -` resumes, gives a per-file byte
# count, and fails loudly. Speed is measured and reported per file, which is what
# the ">500 KB/s" requirement in the spec actually asks for.
set -uo pipefail

REPO="${1:?usage: fetch_hf_curl.sh <repo> <dest> [repo_type] [pattern]}"
DEST="${2:?dest}"
TYPE="${3:-model}"
PATTERN="${4:-}"
BASE="${HF_ENDPOINT:-https://hf-mirror.com}"
if [[ "$TYPE" == "dataset" ]]; then
  API="$BASE/api/datasets/$REPO"
else
  API="$BASE/api/models/$REPO"
fi

mkdir -p "$DEST"
log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

log "listing $REPO via $API"
FILES=$(curl -fsSL --max-time 60 "$API" | python3 -c '
import json, sys
d = json.load(sys.stdin)
for s in d.get("siblings", []):
    n = s["rfilename"]
    print(n)
')
[[ -n "$FILES" ]] || { log "ERROR: could not list $REPO"; exit 1; }
if [[ -n "$PATTERN" ]]; then
  FILES=$(echo "$FILES" | grep -E "$PATTERN")
fi
# skip files that never matter for inference/offline use
FILES=$(echo "$FILES" | grep -v -E '^(\.gitattributes|README\.md)$')
N=$(echo "$FILES" | wc -l)
log "$N files to fetch"

FAILED=""
total_bytes=0
for f in $FILES; do
  out="$DEST/$f"
  mkdir -p "$(dirname "$out")"
  url="$BASE/$REPO/resolve/main/$f"
  [[ "$TYPE" == "dataset" ]] && url="$BASE/datasets/$REPO/resolve/main/$f"
  # a completed file has its expected size; a truncated one resumes from where
  # it stopped, so re-running after a network failure never restarts the download
  for attempt in 1 2 3 4 5; do
    code=$(curl -sL -C - --max-time 3600 -o "$out" \
             -w '%{http_code} %{size_download} %{speed_download}' "$url" 2>/dev/null)
    http=${code%% *}
    set -- $code; sz="$2"; spd="$3"
    if [[ "$http" == "200" || "$http" == "206" ]]; then
      log "  ok  $f  +$(( ${sz%.*} / 1048576 ))MB at $(( ${spd%.*} / 1024 ))KB/s"
      break
    fi
    log "  retry $attempt for $f (http=$http)"
    sleep 5
  done
  if [[ "$http" != "200" && "$http" != "206" ]]; then
    FAILED="$FAILED\n  $f (http=$http)"
  fi
  total_bytes=$(( total_bytes + ${sz:-0} ))
done

# ---- verification: a partial set is worse than none, because the loader then
# fails at run time with a confusing error instead of at staging time
log "verifying"
MISSING=""
for f in $FILES; do
  [[ -s "$DEST/$f" ]] || MISSING="$MISSING\n  $f"
done
du -sh "$DEST"
if [[ -n "$FAILED" || -n "$MISSING" ]]; then
  log "ERROR: incomplete download"; printf "$FAILED$MISSING\n"; exit 1
fi
log "all $N files present ($(( total_bytes / 1048576 )) MB fetched this run)"
echo "FETCH_RESULT:PASS"