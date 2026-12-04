# Single source of truth for every constant used by the pipeline.
#
# Everything that has to agree between the Dockerfile, the k8s manifests and the
# python entrypoint lives here so it can be rendered (scripts/gen_manifests.py)
# instead of hand-copied. A tag that drifts from the built image is the most
# common silent failure in this kind of pipeline.
from __future__ import annotations

import os

# ---- registry / image -------------------------------------------------------
ACR_REGION = "cn-shanghai"
ACR_INSTANCE = "cri-49hkfmbw85y3jjt4"
ACR_NAMESPACE = "test-llm-compressor"
ACR_REPO = "repo-vla-deploy"          # crr-683kadg3sy0lnny8
ACR_REPO_ID = "crr-683kadg3sy0lnny8"
# public / vpc hosts of the same instance
ACR_REGISTRY = f"test-acr-business-registry.{ACR_REGION}.cr.aliyuncs.com"
ACR_REGISTRY_VPC = f"test-acr-business-registry-vpc.{ACR_REGION}.cr.aliyuncs.com"
# base image, synced into ACR by the account's artifact-subscription rule
BASE_IMAGE_TAG = "v0.34.0"
IMAGE_TAG = os.environ.get("IMAGE_TAG", "vla-v1")

# ---- cloud resources -------------------------------------------------------
REGION = os.environ.get("REGION", "cn-shanghai")
ZONE = os.environ.get("ZONE", "cn-shanghai-n")
RESOURCE_GROUP_ID = os.environ.get("RESOURCE_GROUP_ID", "rg-aek545ssz77373q")
OSS_BUCKET = os.environ.get("OSS_BUCKET", "bucket-vla-deploy")
# the VPC the ACR instance is already linked to (a second link is refused with
# INSTANCE_ACCESS_VPC_LIMIT_EXCEED), so the cluster must live in this one
VPC_ID = os.environ.get("VPC_ID", "vpc-uf60rmh8tz5wdtl4kwrdx")

# ---- k8s -------------------------------------------------------------------
K8S_NAMESPACE = "vla"
SERVICE_ACCOUNT = "vla-sa"
ACR_PULL_SECRET = "acr-cred"
OSS_SECRET = "oss-ak"

# ---- model / dataset -------------------------------------------------------
MODEL_ID = "openvla/openvla-7b-finetuned-libero-object"
# OSS layout: the upload puts the shards directly under model/ and the asset tree
# directly under assets/, so the pod mounts those two prefixes as they are. The
# value only names the HF subdir on the staging node.
MODEL_SUBDIR = "openvla-7b-finetuned-libero-object"
ASSETS_REPO = "lerobot/libero-assets"
ASSETS_SUBDIR = "libero-assets"
TASK_SUITE = os.environ.get("TASK_SUITE", "libero_object")

# ---- compute ---------------------------------------------------------------
# 24 GiB cards only: the 7.4 B checkpoint in bf16 is ~15.4 GiB, and anything
# smaller cannot hold it plus a KV cache. gn7i = A10 (24G), gn7t = RTX 3090 (24G).
GPU_INSTANCE_TYPES = [
    "ecs.gn7i-c8g1.2xlarge",
    "ecs.gn7t-c16g1.4xlarge",
]
CPU_INSTANCE_TYPES = ["ecs.g7.xlarge", "ecs.c7.xlarge", "ecs.c7.2xlarge"]

# ---- run knobs -------------------------------------------------------------
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
             "libero_10": 520, "libero_90": 400}
NUM_STEPS_WAIT = 10          # let the objects settle before the policy acts
NUM_TRIALS_PER_TASK = int(os.environ.get("NUM_TRIALS_PER_TASK", "10"))
IMAGE_RESIZE = 224           # OpenVLA is fixed at 224x224 / 16x16 patch grid


def image_uri(tag: str | None = None) -> str:
    """Image reference used by k8s manifests (VPC host: cluster is in-region)."""
    return f"{ACR_REGISTRY_VPC}/{ACR_NAMESPACE}/{ACR_REPO}:{tag or IMAGE_TAG}"