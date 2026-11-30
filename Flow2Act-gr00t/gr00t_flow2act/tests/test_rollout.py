from functools import partial

from gr00t.eval.rollout_policy import _collect_rollout_episodes
from gr00t_flow2act.client import MemoryClientPolicy, MemoryEnvProxy
from gr00t_flow2act.tests.test_data_memory import RecordingPolicy
import gymnasium as gym
import numpy as np


class DecisionEnv(gym.Env):
    """Ten control steps per action chunk, with staggered episode endings."""

    observation_space = gym.spaces.Dict(
        {"video.image": gym.spaces.Box(0, 255, (1, 2, 2, 3), dtype=np.uint8)}
    )
    action_space = gym.spaces.Dict({"action": gym.spaces.Box(-1, 1, (16, 7), dtype=np.float32)})

    def __init__(self, terminal_decisions):
        self.terminal_decisions = terminal_decisions
        self.decisions = 0

    def observation(self):
        return {"video.image": np.full((1, 2, 2, 3), self.decisions, dtype=np.uint8)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.decisions = 0
        return self.observation(), {"success": np.array([False])}

    def step(self, action):
        self.decisions += 1
        terminal = self.decisions == self.terminal_decisions
        return (
            self.observation(),
            1.0,
            terminal,
            False,
            {"n_env_steps": 10, "success": np.array([terminal])},
        )


def test_native_rollout_collector_resets_only_finished_environment():
    remote = RecordingPolicy()
    policy = MemoryClientPolicy(remote, {"memory_length": 3, "execute_horizon": 10})
    kwargs = (
        {"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}
        if hasattr(gym.vector, "AutoresetMode")
        else {}
    )
    env = MemoryEnvProxy(
        gym.vector.SyncVectorEnv([partial(DecisionEnv, 2), partial(DecisionEnv, 3)], **kwargs),
        policy,
    )
    try:
        successes, lengths, rewards, _ = _collect_rollout_episodes(env, policy, 3, 2, seed=42)
    finally:
        env.close()
    assert successes == [True, True, True]
    assert lengths == [20, 30, 20]
    assert rewards == [2.0, 3.0, 2.0]
    # Environment zero reset after its second decision; environment one kept t=20 history.
    decisions = remote.requests[2]["decisions"]
    assert decisions[0]["decision_step"] == 0
    assert decisions[0]["history"] == []
    assert decisions[1]["decision_step"] == 20
    assert [r["decision_step"] for r in decisions[1]["history"]] == [10, 0]
