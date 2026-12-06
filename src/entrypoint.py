"""Container entrypoint. One image, several modes:

  MODE=preflight   cheap assertions before the GPU pool is scaled out
  MODE=probe       one real action prediction + a 1-task simulator rollout
  MODE=rollout     the deliverable: N tasks x M rollouts, MP4 per rollout
  MODE=upload      push results from the output volume to OSS (runs in-pod)

Every mode writes ``status.json`` under OUT_DIR on both success and failure, so
the driving script can distinguish "failed" from "never started".
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import config
from common.io_utils import Status, log, write_json


def _dirs() -> tuple[str, str]:
    out_dir = os.environ.get("OUT_DIR", "/output")
    data_dir = os.environ.get("DATA_DIR", "/data")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir, data_dir


def mode_preflight() -> int:
    """Static + filesystem assertions. No GPU, no simulator rendering."""
    import importlib

    out_dir, data_dir = _dirs()
    # must exist before any libero import; the k8s manifests point it at /tmp
    os.environ.setdefault("LIBERO_CONFIG_PATH", "/tmp/vlasim/libero")
    os.makedirs(os.environ["LIBERO_CONFIG_PATH"], exist_ok=True)
    checks: list[dict] = []

    def chk(name: str, fn):
        try:
            detail = fn()
            checks.append({"check": name, "ok": True, "detail": detail})
            log(f"PASS {name}: {detail}")
        except Exception as exc:
            checks.append({"check": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"})
            log(f"FAIL {name}: {exc}")

    # deep symbols, not just top-level packages: `import vllm` succeeding while
    # the OpenVLA model class is unregistered is exactly the gap that otherwise
    # surfaces after a GPU node is billing
    def _vllm():
        import vllm
        from vllm.model_executor.models.openvla import (  # noqa: F401
            OpenVLAForActionPrediction, OpenVLAMultiModalProcessor)
        from vllm.transformers_utils.configs.openvla import OpenVLAConfig  # noqa: F401
        from vllm import LLM, SamplingParams  # noqa: F401
        return f"vllm {vllm.__version__}, OpenVLAForActionPrediction registered"

    def _sim():
        # config first: `import libero.libero` calls input() when it is missing
        from sim.libero_runner import _write_libero_config
        _write_libero_config(os.environ.get("ASSETS_DIR", "/data/assets"),
                             os.environ["LIBERO_CONFIG_PATH"])
        import mujoco
        import robosuite
        from libero.libero.envs import OffScreenRenderEnv  # noqa: F401
        from libero.libero import benchmark
        n = {k: v().n_tasks for k, v in benchmark.get_benchmark_dict().items()
             if k in ("libero_object", "libero_spatial", "libero_goal", "libero_10")}
        return f"mujoco {mujoco.__version__}, robosuite {robosuite.__version__}, suites {n}"

    def _timm():
        import timm
        m = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=False,
                              num_classes=0, img_size=224)
        n = sum(p.numel() for p in m.parameters())
        del m
        return f"timm {timm.__version__}, dinov2 params={n/1e6:.0f}M"

    def _video():
        import imageio.v2 as imageio
        p = os.path.join(out_dir, "_probe_video.mp4")
        with imageio.get_writer(p, fps=10) as w:
            import numpy as np
            for _ in range(5):
                w.append_data(np.zeros((64, 64, 3), dtype=np.uint8))
        sz = os.path.getsize(p)
        os.remove(p)
        return f"imageio mp4 writer ok ({sz} bytes smoke file)"

    def _model():
        d = os.path.join(data_dir, "model")
        meta = json.load(open(os.path.join(d, "config.json")))
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
        shards = sorted({v for v in idx["weight_map"].values()})
        missing = [s for s in shards if not os.path.exists(os.path.join(d, s))]
        if missing:
            raise FileNotFoundError(f"missing shards: {missing}")
        total = sum(os.path.getsize(os.path.join(d, s)) for s in shards)
        return (f"{meta['model_type']} vocab={meta['text_config']['vocab_size']} "
                f"{len(shards)} shards {total/1e9:.1f}GB norm_keys={list(meta['norm_stats'])}")

    def _assets():
        a = os.path.join(data_dir, "assets")
        need = ["articulated_objects", "stable_scanned_objects",
                "turbosquid_objects", "stable_hope_objects"]
        miss = [x for x in need if not os.path.isdir(os.path.join(a, x))]
        if miss:
            raise FileNotFoundError(f"assets missing subdirs {miss} under {a}")
        n = sum(len(f) for _, _, f in os.walk(a))
        return f"{n} asset files under {a}"

    def _writable():
        p = os.path.join(out_dir, "_write_test")
        with open(p, "w") as f:
            f.write("ok")
        os.remove(p)
        return out_dir

    chk("python", lambda: f"{sys.version.split()[0]}")
    chk("torch", lambda: __import__("torch").__version__)
    chk("vllm_openvla", _vllm)
    chk("simulator", _sim)
    chk("timm", _timm)
    chk("video_writer", _video)
    chk("model_files", _model)
    chk("libero_assets", _assets)
    chk("output_writable", _writable)

    # bddl + init states shipped inside the libero wheel; the config must be
    # written before the import, because the module body calls input()
    def _bddl():
        from libero.libero import get_libero_path
        cfgdir = os.environ["LIBERO_CONFIG_PATH"]
        R._write_libero_config(os.environ.get("ASSETS_DIR", "/data/assets"), cfgdir)
        p = get_libero_path("bddl_files")
        n_bddl = sum(1 for _, _, fs in os.walk(p) for f in fs if f.endswith(".bddl"))
        n_init = sum(1 for _, _, fs in os.walk(get_libero_path("init_states"))
                     for f in fs if f.endswith(".pruned_init"))
        if n_bddl < 100:
            raise FileNotFoundError(f"only {n_bddl} bddl files under {p}")
        if n_init < 100:
            raise FileNotFoundError(f"only {n_init} init-state files")
        return f"{n_bddl} bddl files, {n_init} init-state files"

    from sim import libero_runner as R
    chk("bddl_files", _bddl)

    gpu = {}
    try:
        import torch
        if torch.cuda.is_available():
            gpu = {"device": torch.cuda.get_device_name(0),
                   "capability": torch.cuda.get_device_capability(0),
                   "total_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)}
    except Exception as exc:  # preflight on a CPU node: report, do not fail
        gpu = {"error": str(exc)}
    checks.append({"check": "cuda", "ok": True, "detail": gpu})

    failed = [c for c in checks if not c["ok"]]
    write_json(os.path.join(out_dir, "preflight.json"),
               {"checks": checks, "failed": len(failed), "gpu": gpu})
    log(f"preflight: {len(checks)-len(failed)}/{len(checks)} passed, gpu={gpu}")
    print("PROBE_RESULT:" + ("PASS" if not failed else "FAIL"), flush=True)
    return 0 if not failed else 1


def _build_policy(model_dir: str, unnorm_key: str, kind: str,
                  enforce_eager: bool):
    from policy.vllm_openvla import build_policy
    return build_policy(kind, model_dir, unnorm_key, enforce_eager=enforce_eager)


def mode_probe() -> int:
    """One real action + a single rollout of one task. Costs minutes, not hours."""
    out_dir, data_dir = _dirs()
    model_dir = os.environ.get("MODEL_DIR", os.path.join(data_dir, config.MODEL_SUBDIR))
    assets_dir = os.environ.get("ASSETS_DIR", os.path.join(data_dir, config.ASSETS_SUBDIR))
    suite = os.environ.get("TASK_SUITE", config.TASK_SUITE)
    st = Status(out_dir, "probe")
    try:
        policy = _build_policy(model_dir, suite, os.environ.get("POLICY", "vllm"),
                               enforce_eager=os.environ.get("ENFORCE_EAGER", "0") == "1")
        st.update(state="policy_loaded")

        # real image from the simulator, not a dummy: a grey square would let a
        # broken processor path pass
        from sim import libero_runner as R
        R._configure_libero_paths(assets_dir, os.path.join(out_dir, ".libero"))
        from libero.libero import benchmark
        ts = benchmark.get_benchmark_dict()[suite]()
        task = ts.get_task(0)
        env = R.build_env(task)
        obs = env.reset()
        for _ in range(config.NUM_STEPS_WAIT):
            obs, *_ = env.step([0, 0, 0, 0, 0, 0, -1])
        img = R.preprocess_image(obs["agentview_image"])
        info = policy.probe(img, task.language)
        env.close()
        log(f"probe prediction: {info}")

        # one short rollout (3 steps) to prove env.step(action) is accepted
        summary = R.run_suite(policy, task_suite_name=suite, num_trials=1,
                              max_steps=3, num_steps_wait=0, out_dir=out_dir,
                              assets_dir=assets_dir,
                              center_crop=os.environ.get("CENTER_CROP", "1") == "1")
        write_json(os.path.join(out_dir, "probe.json"),
                   {"prediction": info, "rollout": {k: summary[k] for k in
                    ("episodes", "successes", "wall_s", "videos")}})
        st.ok(prediction=info, probe_rollout_ok=summary["episodes"] == 1)
        print("PROBE_RESULT:PASS", flush=True)
        return 0
    except Exception as exc:
        st.fail(exc)
        print("PROBE_RESULT:FAIL", flush=True)
        return 1


def mode_rollout() -> int:
    """The deliverable: every task of the suite, N rollouts each, MP4 + logs."""
    out_dir, data_dir = _dirs()
    model_dir = os.environ.get("MODEL_DIR", os.path.join(data_dir, config.MODEL_SUBDIR))
    assets_dir = os.environ.get("ASSETS_DIR", os.path.join(data_dir, config.ASSETS_SUBDIR))
    suite = os.environ.get("TASK_SUITE", config.TASK_SUITE)
    trials = int(os.environ.get("NUM_TRIALS_PER_TASK", config.NUM_TRIALS_PER_TASK))
    max_steps = int(os.environ.get("MAX_STEPS", config.MAX_STEPS.get(suite, 280)))
    st = Status(out_dir, "rollout")
    try:
        policy = _build_policy(model_dir, suite, os.environ.get("POLICY", "vllm"),
                               enforce_eager=os.environ.get("ENFORCE_EAGER", "0") == "1")
        st.update(state="policy_loaded")

        from sim import libero_runner as R
        progress_path = os.path.join(out_dir, "progress.json")
        seen = {"n": 0}

        def _on_episode(ep) -> None:
            seen["n"] += 1
            write_json(progress_path, {"episodes_done": seen["n"],
                                       "last_success": ep.success,
                                       "last_task": ep.task_id,
                                       "last_video": ep.video})

        summary = R.run_suite(
            policy, task_suite_name=suite, num_trials=trials, max_steps=max_steps,
            num_steps_wait=config.NUM_STEPS_WAIT, out_dir=out_dir,
            assets_dir=assets_dir, on_episode=_on_episode,
            center_crop=os.environ.get("CENTER_CROP", "1") == "1",
        )
        write_json(os.path.join(out_dir, "summary.json"), summary)
        st.ok(success_rate=summary["success_rate"], episodes=summary["episodes"],
              successes=summary["successes"], videos=len(summary["videos"]))
        log(f"rollout done: {summary['successes']}/{summary['episodes']} "
            f"= {summary['success_rate']*100:.1f}% in {summary['wall_s']}s")
        policy.close()
        return 0
    except Exception as exc:
        st.fail(exc)
        return 1


def mode_upload() -> int:
    """Upload results to OSS from inside the pod (VPC endpoint, fast)."""
    import subprocess

    out_dir, _ = _dirs()
    dest = os.environ.get("OSS_DEST", f"oss://{config.OSS_BUCKET}/results")
    key_id = os.environ.get("OSS_ACCESS_KEY_ID", "")
    key_sec = os.environ.get("OSS_ACCESS_KEY_SECRET", "")
    if not (key_id and key_sec):
        log("upload: no credentials in env; skipping")
        return 1
    cfg = "/tmp/.ossutilconfig"
    with open(cfg, "w") as f:
        f.write("[Credentials]\nlanguage=EN\n"
                f"accessKeyID={key_id}\naccessKeySecret={key_sec}\n"
                f"endpoint=https://oss-{config.REGION}-internal.aliyuncs.com\n")
    r = subprocess.run(["ossutil", "cp", "-r", "-f", out_dir + "/", dest + "/",
                        "--config-file", cfg], capture_output=True, text=True)
    log(r.stdout[-3000:] + r.stderr[-2000:])
    write_json(os.path.join(out_dir, "upload.json"),
               {"dest": dest, "rc": r.returncode, "stdout": r.stdout[-4000:]})
    return 0 if r.returncode == 0 else 1


MODES = {"preflight": mode_preflight, "probe": mode_probe,
         "rollout": mode_rollout, "upload": mode_upload}


def main() -> int:
    mode = os.environ.get("MODE", "preflight")
    if mode not in MODES:
        print(f"unknown MODE {mode!r}; choose from {sorted(MODES)}", file=sys.stderr)
        return 2
    log(f"entrypoint MODE={mode} OUT_DIR={os.environ.get('OUT_DIR', '/output')}")
    return MODES[mode]()


if __name__ == "__main__":
    raise SystemExit(main())