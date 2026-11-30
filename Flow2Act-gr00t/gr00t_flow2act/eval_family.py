"""Native GR00T servers and full LIBERO-family rollouts with live summary logs."""

import argparse
from collections import Counter
import contextlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import msgpack
import zmq

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
CLASSIFICATION = ROOT / "external_dependencies/LIBERO-plus/libero/libero/benchmark/task_classification.json"


def log(message):
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}", flush=True)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.chmod(0o777)
    temporary.replace(path)
    path.chmod(0o777)


def progress(output, catalog):
    totals = {"libero": dict.fromkeys(SUITES, 500), "libero_plus": {name: len(catalog[name]) for name in SUITES}}
    records = {family: [] for family in totals}
    identities = set()
    for family, family_records in records.items():
        for path in (output / family).glob("shard-*/*/episodes.jsonl"):
            for line in path.read_bytes().splitlines(keepends=True):
                if not line.endswith(b"\n"):
                    continue
                row = json.loads(line)
                if row.get("smoke_only"):
                    continue
                identity = (family, row["suite"], row["task_id"], row["episode_idx"])
                if identity in identities:
                    raise ValueError(f"Duplicate evaluation episode: {identity}")
                identities.add(identity)
                family_records.append(row)

    def metric(rows, expected):
        completed = [r for r in rows if r["status"] == "completed"]
        successes = sum(r["success"] for r in completed)
        return {
            "completed": len(completed),
            "expected": expected,
            "successes": successes,
            "technical_errors": sum(r["status"] == "error" for r in rows),
            "success_rate": successes / len(completed) if completed else None,
        }

    snapshot = {"seed": 7, "updated_at": datetime.now(timezone.utc).isoformat(), "benchmarks": {}}
    lines = []
    for family, rows in records.items():
        result = metric(rows, sum(totals[family].values()))
        result["suites"] = {
            suite: metric([r for r in rows if r["suite"] == suite], total) for suite, total in totals[family].items()
        }
        if family == "libero_plus":
            categories = Counter(r["category"] for suite in SUITES for r in catalog[suite])
            result["perturbations"] = {
                name: metric([r for r in rows if r["perturbation"] == name], total)
                for name, total in sorted(categories.items())
            }
        snapshot["benchmarks"][family] = result
        rate = "—" if result["success_rate"] is None else f"{100 * result['success_rate']:.2f}%"
        lines.append(
            f"{family.upper()}  completed {result['completed']}/{result['expected']}  success {rate}  technical_errors={result['technical_errors']}"
        )
        for name, row in {**result["suites"], **result.get("perturbations", {})}.items():
            rate = "—" if row["success_rate"] is None else f"{100 * row['success_rate']:.2f}%"
            lines.append(
                f"  {name:25s} {row['completed']:5d}/{row['expected']:<5d} success {rate:>8s} ({row['successes']} successes) errors={row['technical_errors']}"
            )
    snapshot["complete"] = all(
        r["completed"] == r["expected"] and r["technical_errors"] == 0 for r in snapshot["benchmarks"].values()
    )
    write_json(output / "summary.json", snapshot)
    text = f"Updated {snapshot['updated_at']} | seed=7 | complete={snapshot['complete']}\n" + "\n".join(lines)
    (output / "progress.txt").write_text(text + "\n")
    (output / "progress.txt").chmod(0o777)
    print(text + "\n", flush=True)
    return snapshot


def run(args):
    gpus = args.gpu_ids
    if not gpus or len(set(gpus)) != len(gpus) or any(gpu < 0 for gpu in gpus):
        raise ValueError("GPU IDs must be distinct nonnegative physical device indices")
    server_gpus = args.server_gpu_ids if args.server_gpu_ids is not None else gpus
    if len(server_gpus) != len(gpus) or any(gpu < 0 for gpu in server_gpus):
        raise ValueError("Provide one nonnegative server GPU ID per worker GPU; server GPU IDs may repeat")
    server_devices = dict(zip(gpus, server_gpus, strict=True))
    slots = {gpu: index for index, gpu in enumerate(gpus)}
    ports = {gpu: args.base_port + slots[gpu] for gpu in gpus}
    libero_shards = min(4, len(gpus))
    output = args.output_dir.resolve()
    if output.exists() and any(p.name != "log.log" for p in output.iterdir()):
        raise FileExistsError(f"Refusing nonempty evaluation directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    output.chmod(0o777)
    logs = output / "logs"
    logs.mkdir()
    logs.chmod(0o777)
    catalog = json.loads(args.classification.read_text())
    checkpoint = args.checkpoint.resolve()
    config = json.loads((checkpoint / "config.json").read_text())
    for filename in ("model.safetensors.index.json", "processor_config.json", "statistics.json"):
        if not (checkpoint / filename).is_file():
            raise FileNotFoundError(checkpoint / filename)
    if sum(len(catalog[name]) for name in SUITES) != 10030:
        raise ValueError("Unexpected LIBERO-Plus catalog")
    for gpu in gpus:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", ports[gpu]))
    configuration = {
        "checkpoint": str(checkpoint),
        "checkpoint_global_step": int(checkpoint.name.split("-")[1]),
        "policy": "GR00T N1.7 Flow2Act",
        "weights": "checkpoint",
        "seed": 7,
        "gpu_ids": gpus,
        "server_gpu_ids": server_gpus,
        "gpu_ports": ports,
        "num_shards": {"libero": libero_shards, "libero_plus": len(gpus)},
        "generation_steps": config["num_inference_timesteps"],
        "action_horizon": config["supervised_action_horizon"],
        "model_action_capacity": config["action_horizon"],
        "execute_horizon": config["execute_horizon"],
        "future_horizon": config["future_horizon"],
        "memory_length": config["memory_length"],
        "suites": SUITES,
        "vanilla_episodes": 2000,
        "plus_episodes": 10030,
        "vanilla_trials_per_task": 50,
        "vanilla_settle_steps": 10,
        "vanilla_max_steps": {"libero_10": 520, "libero_goal": 300, "libero_object": 280, "libero_spatial": 220},
        "plus_initial_state": 0,
        "plus_zero_action_settle_steps": 5,
        "plus_max_steps": 720,
        "seed_protocol": "NumPy SeedSequence(seed,suite_index,task_id,episode) -> native torch RNG reset per episode; checkpoint denoising unchanged",
        "render_backend": "EGL",
        "mujoco_versions": {
            family: subprocess.check_output(
                [str(executable), "-c", "from importlib.metadata import version; print(version('mujoco'))"],
                text=True,
            ).strip()
            for family, executable in (("libero", args.libero_python), ("libero_plus", args.plus_python))
        },
        "save_videos": False,
        "image_protocol": "full 256x256 FOV; fixed simulator-to-dataset 180-degree camera convention",
        "action_protocol": "native delta; LeRobot binary gripper >0.5 -> -1 else +1",
    }
    write_json(output / "evaluation_config.json", configuration)
    base = dict(os.environ)
    base.update(
        {
            "PYTHONUNBUFFERED": "1",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "WANDB_MODE": "disabled",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "NO_PROXY": "127.0.0.1,localhost,::1",
        }
    )
    cpus = sorted(os.sched_getaffinity(0))
    handles, servers, workers, processes = [], {}, {}, []

    def spawn(command, environment, logfile, gpu):
        stream = logfile.open("x")
        logfile.chmod(0o777)
        handles.append(stream)
        slot = slots[gpu]
        affinity = cpus[slot * 8 : (slot + 1) * 8] or cpus[:8]
        command = ["taskset", "-c", ",".join(map(str, affinity)), *command]
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        processes.append(process)
        return process

    def start_worker(family, gpu, *, smoke=False):
        executable = args.plus_python if family == "libero_plus" else args.libero_python
        environment = dict(base)
        simulator = (args.plus_root if family == "libero_plus" else args.libero_root).resolve()
        benchmark_root = simulator / "libero/libero"
        config_directory = output / "benchmark_configs" / family
        config_directory.mkdir(parents=True, exist_ok=True)
        paths = {"benchmark_root": str(benchmark_root)}
        paths.update({key: str(benchmark_root / key) for key in ("assets", "bddl_files")})
        paths["init_states"] = str(benchmark_root / "init_files")
        paths["datasets"] = str(simulator / "datasets")
        (config_directory / "config.yaml").write_text(json.dumps(paths, indent=2) + "\n")
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": str(gpu),
                "MUJOCO_GL": "egl",
                "PYOPENGL_PLATFORM": "egl",
                "MUJOCO_EGL_DEVICE_ID": str(gpu),
                "LIBERO_PLUS_SUPPRESS_GYM_WARNINGS": "1",
                "LIBERO_CONFIG_PATH": str(config_directory),
                "PYTHONPATH": os.pathsep.join(
                    map(str, (ROOT, simulator))
                ),
                "LD_LIBRARY_PATH": str(executable.parent.parent / "lib") + os.pathsep + base.get("LD_LIBRARY_PATH", ""),
            }
        )
        environment.pop("DISPLAY", None)
        environment.pop("XAUTHORITY", None)
        destination = output / "smoke" if smoke else output
        command = [
            str(executable),
            str(ROOT / "gr00t_flow2act/eval_worker.py"),
            "--family",
            family,
            "--port",
            str(ports[gpu]),
            "--output-dir",
            str(destination),
            "--num-shards",
            str(1 if smoke else libero_shards if family == "libero" else len(gpus)),
            "--shard-index",
            str(0 if smoke else slots[gpu]),
            "--classification",
            str(args.classification),
            "--seed",
            "7",
        ]
        if smoke:
            command += ["--smoke-steps", "30", "--episode-limit", "1"]
        logfile = logs / f"{'smoke-' if smoke else ''}{family}-gpu{gpu}.log"
        process = spawn(command, environment, logfile, gpu)
        log(
            f"WORKER_START family={family} GPU={gpu} shard={0 if smoke else slots[gpu]} "
            f"smoke={smoke} pid={process.pid} log={logfile}"
        )
        return process

    try:
        log(
            f"EVALUATION_START checkpoint={checkpoint} worker_GPUs={gpus} model_GPUs={server_gpus} "
            "LIBERO=2000 LIBERO_PLUS=10030"
        )
        for gpu in gpus:
            environment = dict(base)
            environment.update(
                {
                    "CUDA_VISIBLE_DEVICES": str(server_devices[gpu]),
                    "PYTHONPATH": str(ROOT),
                }
            )
            command = [
                sys.executable,
                "-m",
                "gr00t_flow2act.serve",
                "--model-path",
                str(checkpoint),
                "--port",
                str(ports[gpu]),
                "--seed",
                "7",
            ]
            servers[gpu] = spawn(command, environment, logs / f"server-gpu{gpu}.log", gpu)
            log(
                f"SERVER_START worker_GPU={gpu} model_GPU={server_devices[gpu]} "
                f"port={ports[gpu]} pid={servers[gpu].pid}"
            )
        pending = set(gpus)
        deadline = time.monotonic() + 1200
        while pending:
            for gpu in list(pending):
                if servers[gpu].poll() is not None:
                    raise RuntimeError(
                        f"GR00T server for worker GPU {gpu} (model GPU {server_devices[gpu]}) "
                        f"exited {servers[gpu].returncode}; inspect server-gpu{gpu}.log"
                    )
                try:
                    with zmq.Context() as context:
                        with context.socket(zmq.REQ) as request:
                            request.setsockopt(zmq.LINGER, 0)
                            request.setsockopt(zmq.RCVTIMEO, 500)
                            request.setsockopt(zmq.SNDTIMEO, 500)
                            request.connect(f"tcp://127.0.0.1:{ports[gpu]}")
                            request.send(msgpack.packb({"endpoint": "ping"}))
                            response = msgpack.unpackb(request.recv(), raw=False)
                            if response.get("status") == "ok":
                                pending.remove(gpu)
                                log(f"SERVER_READY worker_GPU={gpu} model_GPU={server_devices[gpu]}")
                except zmq.Again:
                    pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"GR00T server warmup timeout: {sorted(pending)}")
            time.sleep(2)
        for family in ("libero", "libero_plus"):
            smoke_gpu = gpus[0]
            process = start_worker(family, smoke_gpu, smoke=True)
            if process.wait(timeout=1200):
                raise RuntimeError(f"{family} real rollout smoke failed; inspect smoke-{family}-gpu{smoke_gpu}.log")
            log(
                f"REAL_ROLLOUT_SMOKE_OK family={family} GPU={smoke_gpu} steps_cap=30 excluded_from_full_results"
            )
        for gpu in gpus:
            family = "libero" if slots[gpu] < libero_shards else "libero_plus"
            workers[gpu] = (family, start_worker(family, gpu))
        last_summary = 0
        failed = []
        while workers:
            for gpu, (family, process) in list(workers.items()):
                if servers[gpu].poll() is not None:
                    raise RuntimeError(f"GR00T server GPU {gpu} exited")
                if process.poll() is None:
                    continue
                log(f"WORKER_EXIT family={family} GPU={gpu} returncode={process.returncode}")
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, process.args)
                if family == "libero":
                    workers[gpu] = ("libero_plus", start_worker("libero_plus", gpu))
                else:
                    del workers[gpu]
            if time.monotonic() - last_summary >= 30:
                progress(output, catalog)
                last_summary = time.monotonic()
            time.sleep(2)
        snapshot = progress(output, catalog)
        if failed or not snapshot["complete"]:
            raise RuntimeError(f"Evaluation incomplete; failed workers={failed}; see summary.json and worker logs")
        log("EVALUATION_COMPLETE: LIBERO=2000/2000 LIBERO_PLUS=10030/10030; summary.json saved")
    finally:
        error_in_flight = sys.exc_info()[0] is not None
        for process in reversed(processes):
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for stream in handles:
            stream.close()
        result = subprocess.run(["find", "-P", str(output), "-xdev", "(", "-type", "d", "-o", "-type", "f", ")", "-exec", "chmod", "0777", "--", "{}", "+"])
        if result.returncode and not error_in_flight:
            raise RuntimeError("Failed to finalize evaluation output permissions")


if __name__ == "__main__":
    os.umask(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-port", type=int, default=27940)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument(
        "--server-gpu-ids",
        type=int,
        nargs="+",
        help="Physical GPU for each worker's model server, in --gpu-ids order; defaults to the worker GPU IDs",
    )
    parser.add_argument("--libero-python", type=Path, required=True)
    parser.add_argument("--plus-python", type=Path, required=True)
    parser.add_argument("--libero-root", type=Path, default=ROOT / "external_dependencies/LIBERO")
    parser.add_argument("--plus-root", type=Path, default=ROOT / "external_dependencies/LIBERO-plus")
    parser.add_argument("--classification", type=Path, default=CLASSIFICATION)
    run(parser.parse_args())
