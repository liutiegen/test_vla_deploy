"""Drive a LIBERO task suite in MuJoCo and record every rollout as MP4.

Why this file exists instead of importing openvla's
``experiments/robot/libero/run_libero_eval.py``: that script hardwires a
HuggingFace ``AutoModelForVision2Seq`` policy, ``transformers==4.40.1`` remote
code, tensorflow-based image resizing and wandb. Here the policy is whatever
object implements ``act(image_rgb: np.ndarray, instruction: str) -> np.ndarray``
(7-dim), so the vLLM-backed client and the HF reference backend are
interchangeable and the rollout loop is written once.

Everything that touches the simulator stays in this module:
  * ``OffScreenRenderEnv`` renders offscreen with the EGL/OSMesa driver, so no
    X display is required inside the container;
  * the agent-view image is flipped 180 deg (``img[::-1, ::-1]``) because that
    is what OpenVLA saw during fine-tuning;
  * ``osmesa`` is exported *before* ``robosuite`` is imported -- MuJoCo reads the
    backend once at import time and silently falls back otherwise.
"""
from __future__ import annotations

import os

# MuJoCo picks its GL backend at import time of mujoco/robosuite; setting these
# afterwards has no effect. EGL first (GPU, fast), OSMesa as the fallback that
# works on CPU-only nodes.
os.environ.setdefault("MUJOCO_GL", os.environ.get("MUJOCO_GL", "egl"))
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from common.io_utils import log


class Policy(Protocol):
    name: str

    def act(self, image_rgb: np.ndarray, instruction: str) -> np.ndarray: ...

    def close(self) -> None: ...


@dataclass
class EpisodeResult:
    task_id: int
    episode_idx: int
    instruction: str
    success: bool
    steps: int
    wall_s: float
    video: str | None
    actions: list[list[float]] = field(default_factory=list)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "episode_idx": self.episode_idx,
            "instruction": self.instruction,
            "success": self.success,
            "steps": self.steps,
            "wall_s": round(self.wall_s, 2),
            "video": self.video,
            "actions": self.actions,
            "error": self.error,
        }


def _write_libero_config(assets_dir: str, config_dir: str) -> str:
    """Write LIBERO's config.yaml WITHOUT importing libero.

    ``libero.libero``'s module body calls ``input()`` when the config file is
    missing, so the config must exist before the first import -- otherwise the
    import raises EOFError inside a container. ``find_spec`` locates the package
    without executing it, which is the only way to learn the paths that early.

    An explicit ``assets`` entry also stops LIBERO from reaching for the Hub,
    which the cluster has no egress for.
    """
    import importlib.util

    import yaml

    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.origin:
        raise ImportError("libero is not installed")
    root = os.path.join(os.path.dirname(spec.origin), "libero")
    os.makedirs(config_dir, exist_ok=True)
    paths = {
        "benchmark_root": root,
        "bddl_files": os.path.join(root, "bddl_files"),
        "init_states": os.path.join(root, "init_files"),
        "datasets": os.path.join(root, "..", "datasets"),
        "assets": assets_dir,
    }
    cfg_path = os.path.join(config_dir, "config.yaml")
    with open(cfg_path, "w") as f:
        yaml.dump(paths, f)
    os.environ["LIBERO_CONFIG_PATH"] = config_dir

    # The "assets" key above is only read by get_libero_path(); the asset lookup
    # used at env-construction time is get_assets_path(), which ignores the config
    # entirely: it checks <pkg>/libero/assets, and if that is missing it tries to
    # download from the Hub (impossible in this offline cluster) and finally
    # returns the local path anyway -- so the env fails later with a
    # FileNotFoundError on .../site-packages/libero/libero/assets/scenes/*.xml.
    # Point the package's own assets directory at the staged tree.
    pkg_assets = os.path.join(root, "assets")
    if os.path.abspath(pkg_assets) != os.path.abspath(assets_dir) and os.path.isdir(assets_dir):
        if not os.path.exists(pkg_assets):
            try:
                os.symlink(assets_dir, pkg_assets, target_is_directory=True)
                log(f"linked {pkg_assets} -> {assets_dir}")
            except OSError as exc:
                log(f"could not link package assets dir: {exc}")
        elif os.path.islink(pkg_assets):
            log(f"package assets already linked -> {os.readlink(pkg_assets)}")
    if not os.path.isdir(os.path.join(pkg_assets, "scenes")):
        raise FileNotFoundError(
            f"{pkg_assets}/scenes is missing; LIBERO asset lookup will fail "
            f"(staged assets at {assets_dir})")
    log(f"libero config -> {cfg_path} (assets={assets_dir}, "
        f"bddl_exists={os.path.isdir(paths['bddl_files'])})")
    if not os.path.isdir(paths["bddl_files"]):
        raise FileNotFoundError(f"bddl_files not found under {root}")
    return cfg_path


# kept for callers that used the old name
def _configure_libero_paths(assets_dir: str, config_dir: str) -> None:
    _write_libero_config(assets_dir, config_dir)


def build_env(task, resolution: int = 256):
    """OffScreenRenderEnv for one LIBERO task."""
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    if not os.path.exists(bddl):
        raise FileNotFoundError(f"bddl file missing: {bddl}")
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution,
                             camera_widths=resolution)
    env.seed(0)  # same as the reference eval: seed affects object placement
    return env


def normalize_gripper_action(action: np.ndarray, binarize: bool = True) -> np.ndarray:
    """Gripper from [0,1] to [-1,+1], then binarize.

    The dataset wrapper standardises the gripper channel to [0,1] while every other
    dimension is already in [-1,1]; LIBERO expects the robot convention. Skipping
    this leaves the jaw permanently at one extreme -- the rollout looks like it is
    moving (the arm is) but it can never close on an object, which reads as a 0%
    success rate rather than as an error.
    """
    low, high = 0.0, 1.0
    action = np.array(action, dtype=np.float64, copy=True)
    action[..., 6] = 2 * (action[..., 6] - low) / (high - low) - 1
    if binarize:
        action[..., 6] = np.sign(action[..., 6])
    return action


def invert_gripper_action(action: np.ndarray) -> np.ndarray:
    """LIBERO is -1 = open, +1 = close; the RLDS loader aligns to 0 = close."""
    action = np.array(action, dtype=np.float64, copy=True)
    action[..., 6] = action[..., 6] * -1.0
    return action


def preprocess_image(img: np.ndarray, size: int = 224, center_crop: bool = True) -> np.ndarray:
    """Agent-view -> model input, matching OpenVLA's training distribution.

    Three transformations, each of which is load-bearing:

    1. 180 degree flip. LIBERO's agentview frame is upside down relative to what
       the policy saw during fine-tuning; without the flip the scene is rotated
       and every rollout fails.
    2. Center crop to 90% area, then resize. The LIBERO checkpoints were trained
       with a random 90%-area crop as augmentation, so at test time the centre 90%
       crop is what keeps the input in distribution. The reference eval script
       passes `--center_crop True` for every LIBERO suite and calls it important
       (README: "Setting --center_crop True is important"). Note that the crop is
       by *area*, so each side shrinks by sqrt(0.9), not 0.9.
    3. JPEG round-trip + Lanczos resize, which imitates the RLDS dataset builder.
       Done with PIL instead of tensorflow to keep the image dependency small.
    """
    import io

    from PIL import Image

    flip = img[::-1, ::-1]
    pil = Image.fromarray(flip)
    if center_crop:
        w, h = pil.size
        scale = float(np.sqrt(0.9))
        cw, ch = int(round(w * scale)), int(round(h * scale))
        left, top = (w - cw) // 2, (h - ch) // 2
        pil = pil.crop((left, top, left + cw, top + ch))
    pil = pil.resize((size, size), Image.LANCZOS)
    # JPEG round-trip: the policy was trained on JPEG-decoded frames
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def run_suite(policy: Policy, *, task_suite_name: str, num_trials: int,
              max_steps: int, num_steps_wait: int, out_dir: str,
              assets_dir: str, video_fps: int = 20, center_crop: bool = True,
              on_episode=None) -> dict[str, Any]:
    """Run ``num_trials`` rollouts per task and write per-episode MP4s.

    Returns the summary dict that is also written to ``out_dir/summary.json``.
    Videos are written per episode (not per task) because a 50-episode suite
    video is useless for inspection: the interesting artifact is one short clip
    per rollout, named with its outcome.
    """
    _configure_libero_paths(assets_dir, os.path.join(out_dir, ".libero"))

    from libero.libero import benchmark

    import imageio.v2 as imageio

    suites = benchmark.get_benchmark_dict()
    if task_suite_name not in suites:
        raise KeyError(f"unknown task suite {task_suite_name}; have {sorted(suites)}")
    task_suite = suites[task_suite_name]()
    n_tasks = task_suite.n_tasks
    log(f"suite {task_suite_name}: {n_tasks} tasks x {num_trials} rollouts, max_steps={max_steps}")

    video_dir = os.path.join(out_dir, "videos")
    os.makedirs(video_dir, exist_ok=True)

    episodes: list[EpisodeResult] = []
    t_suite = time.time()

    for task_id in range(n_tasks):
        task = task_suite.get_task(task_id)
        instruction = task.language
        init_states = task_suite.get_task_init_states(task_id)
        env = build_env(task)
        log(f"task {task_id}/{n_tasks - 1}: {instruction!r} "
            f"({len(init_states)} init states)")

        for ep in range(num_trials):
            global_idx = len(episodes)
            init_state = init_states[ep % len(init_states)]
            env.reset()
            obs = env.set_init_state(init_state)

            frames: list[np.ndarray] = []
            acts: list[list[float]] = []
            success = False
            err: str | None = None
            t0 = time.time()
            step = 0
            try:
                while step < max_steps + num_steps_wait:
                    if step < num_steps_wait:
                        # the simulator drops the objects on the first frames;
                        # acting before they settle is the classic way to
                        # produce a rollout that looks broken but is not
                        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                        step += 1
                        continue

                    img = preprocess_image(obs["agentview_image"], center_crop=center_crop)
                    frames.append(img)
                    action = np.asarray(policy.act(img, instruction), dtype=np.float64)
                    if action.shape != (7,):
                        raise ValueError(f"policy returned action {action.shape}, expected (7,)")
                    # both are part of the action contract, not cosmetic: without the
                    # binarise+invert the jaw never flips and nothing can be grasped
                    action = normalize_gripper_action(action, binarize=True)
                    action = invert_gripper_action(action)
                    acts.append([round(float(x), 5) for x in action])

                    obs, _reward, done, _info = env.step(action.tolist())
                    if done:
                        success = True
                        break
                    step += 1
            except Exception as exc:  # keep going: one bad rollout is not a dead run
                err = f"{type(exc).__name__}: {exc}"
                log(f"  episode {ep} raised: {err}")

            wall = time.time() - t0
            video_path = None
            if frames:
                name = (f"{task_suite_name}-task{task_id:02d}-ep{ep:03d}"
                        f"-{'ok' if success else 'fail'}.mp4")
                video_path = os.path.join(video_dir, name)
                try:
                    with imageio.get_writer(video_path, fps=video_fps,
                                            macro_block_size=1) as w:
                        for fr in frames:
                            w.append_data(fr)
                except Exception as exc:  # a missing codec must not lose the result
                    log(f"  video write failed: {exc}")
                    video_path = None

            res = EpisodeResult(task_id, ep, instruction, success, len(acts), wall,
                                video_path, acts, err)
            episodes.append(res)
            log(f"  ep {ep}: success={success} steps={len(acts)} {wall:.1f}s "
                f"({sum(e.success for e in episodes)}/{global_idx + 1} so far)")
            if on_episode:
                on_episode(res)

        env.close()

    # ---- aggregate ---------------------------------------------------------
    per_task = {}
    for tid in range(n_tasks):
        rows = [e for e in episodes if e.task_id == tid]
        per_task[str(tid)] = {
            "instruction": rows[0].instruction if rows else "",
            "episodes": len(rows),
            "successes": sum(e.success for e in rows),
            "success_rate": round(sum(e.success for e in rows) / max(1, len(rows)), 4),
        }
    total = len(episodes)
    ok = sum(e.success for e in episodes)
    summary = {
        "task_suite": task_suite_name,
        "policy": getattr(policy, "name", type(policy).__name__),
        "num_tasks": n_tasks,
        "num_trials_per_task": num_trials,
        "max_steps": max_steps,
        "num_steps_wait": num_steps_wait,
        "center_crop": center_crop,
        "episodes": total,
        "successes": ok,
        "success_rate": round(ok / max(1, total), 4),
        "wall_s": round(time.time() - t_suite, 1),
        "per_task": per_task,
        "episode_results": [e.as_dict() for e in episodes],
        "videos": sorted([e.video for e in episodes if e.video]),
    }
    return summary