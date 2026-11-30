"""Official LIBERO environments/metrics with per-environment decision-memory reset."""

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import time
from typing import Any

from gr00t.eval._horizon_contract import PolicyHorizonSpec
from gr00t.eval.rollout_policy import (
    MultiStepConfig,
    VideoConfig,
    WrapperConfigs,
    _collect_rollout_episodes,
    _RobustAsyncVectorEnv,
    create_eval_env,
)
from gr00t.policy.gr00t_policy import Gr00tSimPolicyWrapper
from gr00t.policy.policy import BasePolicy
from gr00t.policy.server_client import PolicyClient
from gr00t.utils.determinism import seed_everything
import gymnasium as gym
import numpy as np
import tyro

from .client import MemoryClientPolicy, MemoryEnvProxy
from .policy import Flow2ActPolicy


def run_rollout_gymnasium_policy(
    env_name: str,
    policy: BasePolicy,
    wrapper_configs: WrapperConfigs,
    n_episodes: int = 10,
    n_envs: int = 1,
    seed: int | None = None,
    robocasa_split: str = "",
) -> Any:
    """Run policy rollouts in parallel environments.

    Args:
        env_name: Name of the gymnasium environment to use
        policy: Policy instance
        n_episodes: Number of episodes to run
        n_envs: Number of parallel environments
        wrapper_configs: Configuration for environment wrappers
        seed: If set, forwards per-env seeds (``seed+i``) to the first
            ``env.reset`` so each sub-env is reproducible. Should be paired
            with :func:`gr00t.utils.determinism.seed_everything` upstream to
            also constrain policy-side RNGs.
    Returns:
        ``(env_name, episode_successes, episode_infos)``. ``episode_lengths``
        in ``episode_infos`` is in **env-steps** (inner ``super().step()``
        calls), the same unit as ``MultiStepWrapper.max_episode_steps``.
    """
    start_time = time.time()
    n_episodes = max(n_episodes, n_envs)
    print(f"Running collecting {n_episodes} episodes for {env_name} with {n_envs} vec envs")

    env_fns = [
        partial(
            create_eval_env,
            env_idx=idx,
            env_name=env_name,
            total_n_envs=n_envs,
            wrapper_configs=wrapper_configs,
            robocasa_split=robocasa_split,
        )
        for idx in range(n_envs)
    ]

    autoreset = (
        {"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}
        if hasattr(gym.vector, "AutoresetMode")
        else {}
    )
    if n_envs == 1:
        env = gym.vector.SyncVectorEnv(env_fns, **autoreset)
    else:
        env = _RobustAsyncVectorEnv(
            env_fns,
            shared_memory=False,
            context="spawn",
            **autoreset,
        )

    env = MemoryEnvProxy(env, policy)

    # Reap the vector env (and the ffmpeg / async-worker children it owns) on
    # every exit path; a leaked child blocks the next eval shard's ports/GPUs.
    try:
        episode_successes, episode_lengths, episode_rewards, episode_infos = (
            _collect_rollout_episodes(env, policy, n_episodes, n_envs, seed)
        )
    finally:
        # Don't let a teardown error mask an in-flight rollout exception.
        try:
            env.close()
        except Exception as close_err:
            print(f"env.close() during teardown failed: {close_err}")
    print(f"Collecting {n_episodes} episodes took {time.time() - start_time} seconds")

    assert len(episode_successes) >= n_episodes, (
        f"Expected at least {n_episodes} episodes, got {len(episode_successes)}"
    )

    # Every captured episode ran >= 1 env-step, so episode_length >= 1.
    assert all(length >= 1 for length in episode_lengths), (
        f"Internal invariant violated: rollout produced zero-length episode(s) "
        f"in {episode_lengths!r}."
    )

    # Surface the per-episode length and reward that were tracked locally so
    # downstream metrics (SimplerEnv / LIBERO / Robocasa / Wholebody) can
    # read them off episode_infos instead of silently falling back to 0.
    # Planted BEFORE the "valid" filter so they get filtered in lockstep
    # with the other episode_infos fields.
    episode_infos["episode_lengths"] = episode_lengths
    episode_infos["episode_rewards"] = episode_rewards

    episode_infos = dict(episode_infos)  # Convert defaultdict to dict
    for key, value in episode_infos.items():
        assert len(value) == len(episode_successes), (
            f"Length of {key} is not equal to the number of episodes"
        )

    # process valid results
    if "valid" in episode_infos:
        valids = episode_infos["valid"]
        valid_idxs = np.where(valids)[0]
        episode_successes = [episode_successes[i] for i in valid_idxs]
        episode_infos = {k: [v[i] for i in valid_idxs] for k, v in episode_infos.items()}

    return env_name, episode_successes, episode_infos


@dataclass
class Options:
    output_dir: str
    env_name: str = "libero_sim/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it"
    model_path: str = ""
    host: str = ""
    port: int = 5555
    device: str = "cuda:0"
    n_episodes: int = 1
    n_envs: int = 1
    execution_horizon: int = 10
    max_episode_steps: int = 720
    seed: int = 42


def main():
    options = tyro.cli(Options)
    import os
    import subprocess
    import sys

    from .launch_finetune import validate_output

    if bool(options.model_path) == bool(options.host):
        raise ValueError("Provide exactly one of --model-path or --host")
    validate_output(options.output_dir)
    seed_everything(options.seed)
    remote = None
    if options.host:
        remote = PolicyClient(host=options.host, port=options.port)
        metadata = remote.call_endpoint("get_policy_metadata", requires_input=False)
        policy = remote
    else:
        native = Flow2ActPolicy(options.model_path, device=options.device)
        metadata = native.metadata()
        policy = Gr00tSimPolicyWrapper(native)
    if options.execution_horizon != metadata["execute_horizon"]:
        raise ValueError("Execution horizon must match the trained memory cadence")
    policy = MemoryClientPolicy(policy, metadata)
    contract = PolicyHorizonSpec.from_policy(policy, n_action_steps=options.execution_horizon)
    output = Path(options.output_dir)
    os.umask(0)
    output.mkdir(parents=True, exist_ok=True)
    output.chmod(0o777)
    try:
        wrappers = WrapperConfigs(
            multistep=MultiStepConfig(
                contract=contract,
                max_episode_steps=options.max_episode_steps,
                terminate_on_success=True,
            ),
            video=VideoConfig(
                video_dir=str(output / "videos"), max_episode_steps=options.max_episode_steps
            ),
        )
        result = run_rollout_gymnasium_policy(
            options.env_name, policy, wrappers, options.n_episodes, options.n_envs, options.seed
        )
        path = output / "results.json"
        path.write_text(
            json.dumps(result, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
        )
        path.chmod(0o777)
    finally:
        failed = sys.exc_info()[0] is not None
        if remote is not None:
            remote.close()
        result = subprocess.run(
            [
                "find",
                "-P",
                str(output),
                "-xdev",
                "(",
                "-type",
                "d",
                "-o",
                "-type",
                "f",
                ")",
                "-exec",
                "chmod",
                "0777",
                "--",
                "{}",
                "+",
            ]
        )
        if result.returncode and not failed:
            raise RuntimeError("Failed to finalize rollout permissions")


if __name__ == "__main__":
    main()
