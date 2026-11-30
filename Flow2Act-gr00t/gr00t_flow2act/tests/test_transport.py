import socket
from threading import Thread

from gr00t.policy.server_client import PolicyClient, PolicyServer
from gr00t_flow2act.client import MemoryClientPolicy
from gr00t_flow2act.tests.test_data_memory import RecordingPolicy
import numpy as np


def test_native_rpc_transports_client_history_without_teacher():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    policy = RecordingPolicy()
    metadata = {"stage": "motion3d", "memory_length": 3, "execute_horizon": 10}
    with PolicyServer(policy, host="127.0.0.1", port=port) as server:
        server.register_endpoint("get_policy_metadata", lambda: metadata, requires_input=False)
        thread = Thread(target=server.run, daemon=True)
        thread.start()
        with PolicyClient(host="127.0.0.1", port=port) as remote:
            client = MemoryClientPolicy(
                remote, remote.call_endpoint("get_policy_metadata", requires_input=False)
            )
            obs = {"video.image": np.zeros((2, 1, 2, 2, 3), np.uint8)}
            client.get_action(obs)
            client.advance([False, False], [False, False], {"n_env_steps": [10, 10]})
            client.get_action(obs)
            assert len(policy.requests[-1]["decisions"][0]["history"]) == 1
            assert (
                policy.requests[-1]["decisions"][0]["history"][0]["observation"][
                    "video.image"
                ].dtype
                == np.uint8
            )
            remote.kill_server()
        thread.join(timeout=5)
        assert not thread.is_alive()
