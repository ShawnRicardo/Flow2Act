"""Per-environment FIFO updated only at actual receding-horizon decisions."""

from copy import deepcopy

from gr00t.policy.policy import PolicyWrapper

from .memory import DecisionMemory


class MemoryClientPolicy(PolicyWrapper):
    def __init__(self, policy, metadata):
        super().__init__(policy, strict=False)
        self.metadata = metadata
        self.memory = DecisionMemory(max_length=metadata["memory_length"])
        self.steps = {}
        self.episodes = {}

    def check_observation(self, observation):
        pass

    def check_action(self, action):
        pass

    def get_modality_config(self):
        return self.policy.get_modality_config()

    def reset(self, options=None):
        env_ids = (options or {}).get("env_ids", list(self.steps))
        for env_id in env_ids:
            self.memory.reset(env_id)
            self.steps[env_id] = 0
            self.episodes[env_id] = self.episodes.get(env_id, -1) + 1
        return {}

    def _get_action(self, observation, options=None):
        count = len(next(iter(observation.values())))
        decisions, single = [], []
        length = self.metadata["memory_length"]
        for i in range(count):
            self.steps.setdefault(i, 0)
            self.episodes.setdefault(i, 0)
            obs = {key: value[i] for key, value in observation.items()}
            single.append(obs)
            history = self.memory.history(i, self.episodes[i], self.steps[i], length)
            for record in history:
                record.update(env_id=i, episode_id=self.episodes[i])
            decisions.append(
                {
                    "env_id": i,
                    "episode_id": self.episodes[i],
                    "decision_step": self.steps[i],
                    "history": history,
                }
            )
        result = self.policy.get_action(observation, {**(options or {}), "decisions": decisions})
        for i, obs in enumerate(single):
            self.memory.commit(i, self.episodes[i], self.steps[i], deepcopy(obs))
        return result

    def advance(self, terminations, truncations, env_infos):
        from gr00t.eval.rollout_policy import _macro_step_env_steps

        for i, (terminated, truncated) in enumerate(zip(terminations, truncations, strict=True)):
            if terminated or truncated:
                self.reset({"env_ids": [i]})
            else:
                executed = _macro_step_env_steps(env_infos, i)
                if executed != self.metadata["execute_horizon"]:
                    raise ValueError("Executed steps differ from checkpoint memory cadence")
                self.steps[i] += executed


class MemoryEnvProxy:
    def __init__(self, env, policy):
        self.env, self.policy = env, policy

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, actions):
        result = list(self.env.step(actions))
        # Gymnasium >=1 nests same-step terminal info as batched dictionaries;
        # the official GR00T collector consumes a per-environment info sequence.
        info = result[4]
        if isinstance(info.get("final_info"), dict):

            def unbatch(value, index):
                if isinstance(value, dict):
                    return {k: unbatch(v, index) for k, v in value.items() if not k.startswith("_")}
                return value[index]

            final = info["final_info"]
            mask = info.get("_final_info", result[2] | result[3])
            info["final_info"] = [unbatch(final, i) if mask[i] else None for i in range(len(mask))]
        self.policy.advance(result[2], result[3], result[4])
        return tuple(result)
