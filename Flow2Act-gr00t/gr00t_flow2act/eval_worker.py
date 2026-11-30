"""Full LIBERO-family protocol with native GR00T decision memory and RPC."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr
from contextlib import redirect_stdout
import io
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
import msgpack
import msgpack_numpy
import zmq

from gr00t_flow2act.memory import DecisionMemory

from gr00t_flow2act.libero_plus_env_recovery import create_initialized_plus_environment


class NativeTransport:
    """The GR00T msgpack/ZeroMQ wire protocol without model-runtime imports."""

    def __init__(self, port):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, 300000)
        self.socket.setsockopt(zmq.SNDTIMEO, 300000)
        self.socket.connect(f"tcp://127.0.0.1:{port}")

    def call(self, endpoint, data=None):
        request = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        self.socket.send(msgpack.packb(request, default=msgpack_numpy.encode))
        result = msgpack.unpackb(self.socket.recv(), object_hook=msgpack_numpy.decode, raw=False)
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(result["error"])
        return result

    def close(self):
        self.socket.close(linger=0)
        self.context.term()


ROOT = Path(__file__).resolve().parents[1]
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
MAX_STEPS = {"libero_10": 520, "libero_goal": 300, "libero_object": 280, "libero_spatial": 220}


def model_observation(observation, prompt):
    quat = np.array(observation["robot0_eef_quat"], np.float64, copy=True)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - quat[3] ** 2)
    rotation = np.zeros(3) if math.isclose(denominator, 0.0) else quat[:3] * (2 * math.acos(quat[3]) / denominator)
    state = np.concatenate((observation["robot0_eef_pos"], rotation)).astype(np.float32)
    result = {
        "video.image": np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])[None, None],
        "video.wrist_image": np.ascontiguousarray(observation["robot0_eye_in_hand_image"][::-1, ::-1])[None, None],
        "state.gripper": np.asarray(observation["robot0_gripper_qpos"], dtype=np.float32)[None, None],
        # Preserve the one-frame language axis in each unbatched history record.
        "annotation.human.action.task_description": np.asarray([[str(prompt)]]),
    }
    for index, key in enumerate(("x", "y", "z", "roll", "pitch", "yaw")):
        result[f"state.{key}"] = state[index:index + 1][None, None]
    return result


def rollout(args, transport, metadata, environment, observation, prompt, suite_index, task_id, episode):
    horizon = metadata["execute_horizon"]
    memory = DecisionMemory(metadata["memory_length"])
    episode_id = f"{args.family}:{SUITES[suite_index]}:{task_id}:{episode}:seed{args.seed}"
    seed = int(np.random.SeedSequence([args.seed, suite_index, task_id, episode]).generate_state(1)[0])
    transport.call("set_eval_seed", {"seed": seed})
    for _ in range(5 if args.family == "libero_plus" else 10):
        settling = np.zeros(7) if args.family == "libero_plus" else np.array([0.0] * 6 + [-1.0])
        observation, _, _, _ = environment.step(settling)
    success = bool(environment.check_success()) if args.family == "libero_plus" else False
    maximum = 720 if args.family == "libero_plus" else MAX_STEPS[SUITES[suite_index]]
    if args.smoke_steps:
        maximum = min(maximum, args.smoke_steps)
    steps = 0
    actions = None
    while not success and steps < maximum:
        if steps % horizon == 0:
            request = model_observation(observation, prompt)
            history = memory.history(0, episode_id, steps, metadata["memory_length"])
            for record in history:
                record.update(env_id=0, episode_id=episode_id)
            decisions = [{"env_id": 0, "episode_id": episode_id, "decision_step": steps, "history": history}]
            result, _ = transport.call("get_action", {"observation": request, "options": {"decisions": decisions}})
            actions = np.concatenate([result[f"action.{key}"][0] for key in ("x", "y", "z", "roll", "pitch", "yaw", "gripper")], axis=-1)
            if actions.ndim != 2 or actions.shape[1] != 7 or actions.shape[0] < horizon or not np.isfinite(actions).all():
                raise ValueError(f"Invalid native action chunk: {actions.shape}")
            memory.commit(0, episode_id, steps, {key: value[0] for key, value in request.items()})
        action = np.array(actions[steps % horizon], copy=True)
        action[6] = -1.0 if action[6] > 0.5 else 1.0
        observation, _, done, _ = environment.step(action.tolist())
        steps += 1
        success = bool(done or (args.family == "libero_plus" and environment.check_success()))
    return bool(success), steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("libero", "libero_plus"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--episode-limit", type=int, default=0)
    parser.add_argument("--classification", type=Path, default=ROOT / "external_dependencies/LIBERO-plus/libero/libero/benchmark/task_classification.json")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard")
    from libero.libero import benchmark
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    np.random.seed(args.seed)
    transport = NativeTransport(args.port)
    import atexit
    atexit.register(transport.close)
    metadata = transport.call("get_policy_metadata")
    if (
        metadata.get("stage") != "motion3d"
        or type(metadata.get("memory_length")) is not int
        or metadata["memory_length"] < 1
        or metadata.get("execute_horizon") != 10
    ):
        raise ValueError(f"Unexpected policy metadata: {metadata}")
    logging.info("POLICY_METADATA %s", json.dumps(metadata))
    classification = {}
    if args.family == "libero_plus":
        source = args.classification
        classification = json.loads(source.read_text())
    ordinal = completed = 0
    for suite_index, name in enumerate(SUITES):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            suite = benchmark.get_benchmark_dict()[name](task_order_index=0)
        directory = args.output_dir / args.family / f"shard-{args.shard_index}" / name
        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o777)
        records = directory / "episodes.jsonl"
        if records.exists():
            raise FileExistsError(records)
        categories = {r["name"]: r["category"] for r in classification.get(name, [])}
        with records.open("x", buffering=1) as stream:
            records.chmod(0o777)
            for task_id in range(suite.n_tasks):
                trials = range(1 if args.family == "libero_plus" else 50)
                assigned = []
                for episode in trials:
                    if ordinal % args.num_shards == args.shard_index:
                        assigned.append(episode)
                    ordinal += 1
                if not assigned:
                    continue
                task = suite.get_task(task_id)
                states = suite.get_task_init_states(task_id)
                bddl = str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
                environment = None
                try:
                    if args.family == "libero":
                        environment = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
                        environment.seed(args.seed)
                    for episode in assigned:
                        started = time.monotonic()
                        row = {
                            "benchmark": args.family,
                            "suite": name,
                            "task_id": task_id,
                            "task_name": str(task.name),
                            "episode_idx": episode,
                            "perturbation": categories[task.name] if args.family == "libero_plus" else "clean",
                            "seed": args.seed,
                            "shard_index": args.shard_index,
                            "status": "completed",
                            "smoke_only": bool(args.smoke_steps),
                        }
                        try:
                            if args.family == "libero_plus":
                                environment, observation = create_initialized_plus_environment(
                                    bddl_path=bddl,
                                    init_state=np.asarray(states[0]),
                                    seed=args.seed,
                                    task_id=task_id,
                                    env_resolution=256,
                                )
                            else:
                                environment.reset()
                                observation = environment.set_init_state(states[episode])
                            success, steps = rollout(
                                args,
                                transport,
                                metadata,
                                environment,
                                observation,
                                task.language,
                                suite_index,
                                task_id,
                                episode,
                            )
                            row.update(success=success, control_steps=steps)
                        except Exception as error:
                            row.update(status="error", success=None, error=f"{type(error).__name__}: {error}")
                            logging.exception("Technical rollout error")
                            raise
                        finally:
                            row["elapsed_seconds"] = round(time.monotonic() - started, 3)
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                            stream.flush()
                            if args.family == "libero_plus" and environment is not None:
                                environment.close()
                                environment = None
                        logging.info("EPISODE %s", json.dumps(row, ensure_ascii=False))
                        completed += 1
                        if args.episode_limit and completed >= args.episode_limit:
                            return
                finally:
                    if environment is not None:
                        environment.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
