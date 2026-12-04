# VLA-in-simulation image: vLLM with the first-party OpenVLA implementation +
# the LIBERO/MuJoCo simulator, in one image so the policy and the simulator can
# share a single GPU with zero IPC.
#
# Base is the vLLM 0.34.0 image already synced into this ACR instance by the
# artifact-subscription rule (it carries torch 2.14 + CUDA 13.0). FROM must use
# the -vpc registry host: the ACR build machine sits inside the ACR VPC and the
# public host fails there with "tls: bad certificate".
#
# Layer order is deliberate: the ~2.5 GB of simulator wheels first (rarely
# change), then this repo's code (changes every commit).
FROM test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com/test-llm-compressor/test:v0.34.0

ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple/
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf \
    HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    PATH=/usr/local/bin:/usr/local/sbin:$PATH \
    LIBERO_CONFIG_PATH=/tmp/.libero

# The vLLM base ships `python3` only -- never `python`. Assert, don't assume.
RUN python3 -V && python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
RUN which apt-get >/dev/null && apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends \
        libgl1 libglib2.0-0 libegl1 libosmesa6 libglew2.2 libgles2 \
        libsm6 libxext6 libxrender1 libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# ---- simulator layer -------------------------------------------------------
# timm is pinned to the version vLLM's OpenVLA implementation was verified with
# (it raises an explicit ImportError naming 0.9.10). torchvision supplies the
# `torchvision.ops.misc` import timm's create_norm does at module import time.
# matplotlib is a top-level import of libero/envs/env_wrapper; h5py is pulled in
# by robosuite's camera_utils; imageio-ffmpeg is what makes MP4 writing work
# without a system ffmpeg binary.
RUN pip3 install --no-cache-dir -i ${PIP_INDEX} \
        "timm==0.9.16" \
        "torchvision==0.29.0" \
        "robosuite==1.4.0" \
        "bddl==1.0.1" \
        "mujoco==3.3.7" \
        "gymnasium==1.2.1" \
        "easydict" "termcolor" "future" "cloudpickle" \
        "matplotlib" "h5py" "opencv-python-headless" \
        "imageio==2.37.0" "imageio-ffmpeg" \
        "hydra-core==1.3.2" "PyYAML"

# LIBERO itself: the PyPI distribution is the HuggingFace-maintained fork that
# ships bddl_files + init_files inside the wheel (the upstream git repo does
# not), and it works on python 3.12 because it drops the numpy<2 cap.
RUN pip3 install --no-cache-dir -i ${PIP_INDEX} "hf-libero==0.1.5"

# ---- assertions: fail the build, not a GPU-hour ----------------------------
# LIBERO's package __init__ calls input() when ~/.libero/config.yaml is absent,
# which inside a build container is an immediate EOFError. Write the config
# first, locating the package with find_spec (which does NOT execute it), so the
# import below is a pure filesystem operation.
RUN python3 - <<'PY'
import importlib.util, os, yaml
spec = importlib.util.find_spec("libero")
root = os.path.join(os.path.dirname(spec.origin), "libero")
cfg_dir = os.environ.get("LIBERO_CONFIG_PATH", "/tmp/.libero")
os.makedirs(cfg_dir, exist_ok=True)
paths = {
    "benchmark_root": root,
    "bddl_files": os.path.join(root, "bddl_files"),
    "init_states": os.path.join(root, "init_files"),
    "datasets": os.path.join(root, "..", "datasets"),
    "assets": os.path.join(root, "assets"),
}
with open(os.path.join(cfg_dir, "config.yaml"), "w") as f:
    yaml.dump(paths, f)
print("libero config written:", cfg_dir, {k: os.path.exists(v) for k, v in paths.items()})
assert os.path.isdir(paths["bddl_files"]), "bddl_files missing from the wheel"
PY

# A build that merely "installs" can still be unusable: MuJoCo needs a GL
# backend that actually initialises, and vLLM's OpenVLA wrapper needs the exact
# timm model ids. Both are asserted here with the real code path.
RUN python3 - <<'PY'
import importlib
import importlib.metadata as m

for mod, attr in [("vllm", "LLM"),
                  ("vllm.model_executor.models.openvla", "OpenVLAForActionPrediction"),
                  ("vllm.model_executor.models.openvla", "OpenVLAMultiModalProcessor"),
                  ("vllm.transformers_utils.configs.openvla", "OpenVLAConfig"),
                  ("robosuite", "__version__"),
                  ("mujoco", "__version__"),
                  ("libero.libero.benchmark", "get_benchmark_dict"),
                  ("timm", "create_model"),
                  ("imageio.v2", "get_writer")]:
    mod_obj = importlib.import_module(mod)
    if attr:
        getattr(mod_obj, attr)
    print("import ok:", mod, attr or "")

want = {"vllm": "0.34", "torch": "2.14", "timm": "0.9", "robosuite": "1.4.0",
        "mujoco": "3.3", "transformers": "5."}
bad = []
for pkg, prefix in want.items():
    try:
        got = m.version(pkg)
    except m.PackageNotFoundError:
        bad.append(f"{pkg}: missing")
        continue
    print(f"{pkg}=={got}")
    if not got.startswith(prefix):
        bad.append(f"{pkg}: expected {prefix}x got {got}")
if bad:
    raise SystemExit("dependency assertion failed: " + "; ".join(bad))
PY

# The vision towers must build from config alone (pretrained=False), otherwise
# the first rollout would try to fetch weights from the Hub at run time.
RUN python3 - <<'PY'
import timm
for mid in ("vit_large_patch14_reg4_dinov2.lvd142m", "vit_so400m_patch14_siglip_224"):
    m = timm.create_model(mid, pretrained=False, num_classes=0, img_size=224)
    n = sum(p.numel() for p in m.parameters())
    assert hasattr(m, "blocks"), mid
    print(f"timm ok: {mid} {n/1e6:.0f}M params")
    del m
PY

# bddl files + init states ship inside the wheel; prove they are there
RUN python3 - <<'PY'
import os
from libero.libero import get_default_path_dict
d = get_default_path_dict()
n_bddl = sum(1 for _, _, fs in os.walk(d["bddl_files"]) for f in fs if f.endswith(".bddl"))
n_init = sum(1 for _, _, fs in os.walk(d["init_states"]) for f in fs if f.endswith(".pruned_init"))
print(f"bddl files: {n_bddl}, init-state files: {n_init}")
assert n_bddl >= 100 and n_init >= 100, "libero wheel is missing task definitions"
PY

# Headless offscreen rendering must initialise. EGL is what the GPU nodes use;
# this build machine has no GPU, so OSMesa is the backend that can be proven
# here. Both are installed; the run time selects EGL.
RUN MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python3 - <<'PY'
import mujoco, numpy as np
m = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody><light pos="0 0 3"/><body pos="0 0 1">
<geom type="sphere" size="0.2" rgba="1 0 0 1"/></body></worldbody></mujoco>""")
d = mujoco.MjData(m)
r = mujoco.Renderer(m, height=64, width=64)
r.update_scene(d)
img = r.render()
print("mujoco offscreen render ok", img.shape, img.dtype, "mean", float(np.mean(img)))
assert img.shape == (64, 64, 3)
PY

COPY src/ /workspace/src/
WORKDIR /workspace
RUN mkdir -p /data /output /tmp/model

ENV PYTHONPATH=/workspace/src
ENTRYPOINT ["python3", "/workspace/src/entrypoint.py"]
CMD []