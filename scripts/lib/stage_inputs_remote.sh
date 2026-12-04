#!/usr/bin/env bash
# Bootstrap run ON the staging ECS (not on the control host).
#
# Why a separate ECS at all: the model is 15 GB and the control host is forbidden
# from downloading large files, and the ACK cluster has no public egress. So a
# cheap CPU instance in the ACR-linked VPC pulls from the HF mirror over its own
# public IP and pushes to OSS over the VPC endpoint -- both legs are fast, and
# the control host only ever sees text.
#
# Everything is idempotent: re-running picks up where the previous attempt
# stopped rather than re-downloading 15 GB.
set -uo pipefail

OSSUTIL_CFG="${OSSUTIL_CFG:-/root/.ossutilconfig}"
OSS_BUCKET="${OSS_BUCKET:-bucket-vla-deploy}"
REGION="${REGION:-cn-shanghai}"
MODEL_ID="${MODEL_ID:-openvla/openvla-7b-finetuned-libero-object}"
MODEL_SUBDIR="${MODEL_SUBDIR:-openvla-7b-finetuned-libero-object}"
ASSETS_REPO="${ASSETS_REPO:-lerobot/libero-assets}"
ASSETS_SUBDIR="${ASSETS_SUBDIR:-libero-assets}"
STAGE="${STAGE:-/root/stage}"
PY_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple/"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { log "FATAL: $*" >&2; exit 1; }

mkdir -p "$STAGE" /root/logs
log "host: $(uname -r) $(nproc) vCPU $(free -g | awk '/Mem:/{print $2" GiB"}') disk: $(df -h / | awk 'NR==2{print $4" free"}')"

# ---- 1. tooling ------------------------------------------------------------
# ALinux3's default python3 is 3.6, where both huggingface_hub and oss2 are
# unusable (dataclasses missing, no modern tarfile filters). Install 3.11 from
# the distro and use it explicitly; never rely on `python3` here.
PY=python3.11
if ! command -v $PY >/dev/null 2>&1; then
  log "installing python3.11"
  dnf install -y python3.11 python3.11-pip >/dev/null 2>&1 || die "cannot install python3.11"
fi
$PY -V || die "python3.11 not usable"
log "installing huggingface_hub + oss2 into $PY (mirror)"
$PY -m pip install -q -i "$PY_MIRROR" --upgrade pip >/dev/null 2>&1
$PY -m pip install -q -i "$PY_MIRROR" "huggingface_hub>=0.26" oss2 2>&1 | tail -2
$PY -c "import huggingface_hub, oss2; print('hub', huggingface_hub.__version__, 'oss2 ok')" || die "python deps"

# ossutil: static binary, used for the OSS leg (repo contract: `ossutil cp -r`)
if ! command -v ossutil >/dev/null 2>&1; then
  for url in https://gosspublic.alicdn.com/ossutil/1.7.19/ossutil64 \
             https://gosspublic.alicdn.com/ossutil/1.7.18/ossutil64; do
    if curl -fsSL --max-time 120 -o /usr/local/bin/ossutil "$url"; then chmod +x /usr/local/bin/ossutil; break; fi
  done
fi
command -v ossutil >/dev/null && log "ossutil: $(ossutil --version 2>&1 | head -1)" || log "WARN: no ossutil, will fall back to oss2"

# ---- 2. download from the HF mirror ---------------------------------------
# Speed is checked, not assumed: the task requires >500 KB/s and a silent 40
# KB/s crawl over 15 GB is indistinguishable from a hang.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=60
log "HF endpoint: $HF_ENDPOINT"

# curl with `-C -` rather than huggingface_hub: against hf-mirror the hub's
# parallel fetcher stalled (process alive, files frozen) and it hides per-file
# progress. The curl path reports bytes/s per file, which is what the ">500 KB/s"
# requirement actually asks to prove.
export HF_ENDPOINT
log "downloading model $MODEL_ID -> $STAGE/$MODEL_SUBDIR"
bash /root/fetch_hf_curl.sh "$MODEL_ID" "$STAGE/$MODEL_SUBDIR" model || die "model download failed"

log "downloading assets $ASSETS_REPO -> $STAGE/$ASSETS_SUBDIR"
bash /root/fetch_hf_curl.sh "$ASSETS_REPO" "$STAGE/$ASSETS_SUBDIR" dataset || die "assets download failed"

# ---- 3. integrity before spending anything on upload ----------------------
$PY - "$STAGE/$MODEL_SUBDIR" <<'PY' || die "model integrity check failed"
import json, os, sys
d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
shards = sorted(set(idx["weight_map"].values()))
missing = [s for s in shards if not os.path.exists(os.path.join(d, s))]
if missing:
    raise SystemExit(f"missing shards: {missing}")
total = sum(os.path.getsize(os.path.join(d, s)) for s in shards)
nparams = sum(cfg["text_config"].get("hidden_size", 0) and 0 or 0 for _ in [0])
print(f"model_type={cfg['model_type']} shards={len(shards)} size={total/1e9:.2f}GB "
      f"norm_keys={list(cfg['norm_stats'])} vocab={cfg['text_config']['vocab_size']}")
assert total > 14e9, f"model looks truncated ({total/1e9:.2f} GB)"
PY

# ---- 4. upload to OSS -------------------------------------------------------
log "uploading to oss://$OSS_BUCKET (VPC endpoint)"
END=internal
sed -i "s#^endpoint=.*#endpoint=https://oss-$REGION-$END.aliyuncs.com#" "$OSSUTIL_CFG" 2>/dev/null || true
# Note the trailing `/.`: it copies the *contents* of the staging dir. Without it
# ossutil creates model/<subdir>/... while the pod mounts model/ directly, and the
# model then looks absent at run time -- a 15 GB upload that lands one level too
# deep. The layout is asserted in step 5 below.
if command -v ossutil >/dev/null 2>&1; then
  ossutil cp -r -f "$STAGE/$MODEL_SUBDIR/." "oss://$OSS_BUCKET/model/" --config-file "$OSSUTIL_CFG" -j 8 >/root/logs/oss_model.log 2>&1 \
    || die "ossutil upload model failed: $(tail -3 /root/logs/oss_model.log)"
  ossutil cp -r -f "$STAGE/$ASSETS_SUBDIR/." "oss://$OSS_BUCKET/assets/" --config-file "$OSSUTIL_CFG" -j 16 >/root/logs/oss_assets.log 2>&1 \
    || die "ossutil upload assets failed: $(tail -3 /root/logs/oss_assets.log)"
else
  $PY - "$STAGE" "$OSS_BUCKET" "$REGION" "$OSSUTIL_CFG" <<'PY' || die "oss2 upload failed"
import os, sys, configparser
import oss2
stage, bucket, region, cfgp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
c = configparser.ConfigParser(); c.read(cfgp)
sec = c["Credentials"]
auth = oss2.Auth(sec["accessKeyID"], sec["accessKeySecret"])
b = oss2.Bucket(auth, f"https://oss-{region}-internal.aliyuncs.com", bucket)
for sub, prefix in (("openvla-7b-finetuned-libero-object", "model/"),
                    ("libero-assets", "assets/")):
    root = os.path.join(stage, sub)
    for dp, _, fs in os.walk(root):
        for f in fs:
            local = os.path.join(dp, f)
            key = prefix + sub + "/" + os.path.relpath(local, root)
            b.put_object_from_file(key, local)
    print("uploaded", sub)
PY
fi

# ---- 5. verify from the far side -------------------------------------------
ok=1
if command -v ossutil >/dev/null 2>&1; then
  # "Object Number is: N" -> the count is field 4; field 3 is the literal "is:",
  # which is non-empty and therefore reads as a passing check
  N_MODEL=$(ossutil ls "oss://$OSS_BUCKET/model/" -s --config-file "$OSSUTIL_CFG" 2>/dev/null | awk '/Object Number/{print $4}')
  log "oss model objects: ${N_MODEL:-?}"
else
  N_MODEL=$($PY -c "
import configparser, oss2
c=configparser.ConfigParser(); c.read('$OSSUTIL_CFG'); s=c['Credentials']
b=oss2.Bucket(oss2.Auth(s['accessKeyID'],s['accessKeySecret']),'https://oss-$REGION-internal.aliyuncs.com','$OSS_BUCKET')
print(sum(1 for _ in oss2.ObjectIterator(b, prefix='model/')))
")
  log "oss model objects: $N_MODEL"
fi
[ "${N_MODEL:-0}" -ge 6 ] || ok=0

# layout assertions: the pod mounts model/ and assets/ directly, so the files must
# sit at those prefixes rather than one level down
for key in model/config.json model/model.safetensors.index.json \
           assets/articulated_objects scripts_not_used; do
  [[ "$key" == "scripts_not_used" ]] && continue
  if ! ossutil stat "oss://$OSS_BUCKET/$key" --config-file "$OSSUTIL_CFG" >/dev/null 2>&1; then
    log "FATAL: oss://$OSS_BUCKET/$key missing (upload landed at the wrong depth?)"
    ok=0
  fi
done

echo "STAGING_RESULT:$([ $ok -eq 1 ] && echo PASS || echo FAIL)"
[ $ok -eq 1 ] || die "verification failed (model objects=$N_MODEL)"