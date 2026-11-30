"""Serve a trained experiment through the native GR00T RPC transport."""

from dataclasses import dataclass

from gr00t.policy.gr00t_policy import Gr00tSimPolicyWrapper
from gr00t.policy.server_client import PolicyServer
from gr00t.utils.determinism import seed_everything
import tyro

from .policy import Flow2ActPolicy


@dataclass
class Options:
    model_path: str
    device: str = "cuda:0"
    host: str = "127.0.0.1"
    port: int = 5555
    seed: int | None = None


def main():
    options = tyro.cli(Options)
    seed_everything(options.seed)
    native = Flow2ActPolicy(options.model_path, device=options.device)
    with PolicyServer(
        Gr00tSimPolicyWrapper(native), host=options.host, port=options.port
    ) as server:
        server.register_endpoint("get_policy_metadata", native.metadata, requires_input=False)
        server.register_endpoint("set_eval_seed", lambda seed: {"seed": seed_everything(seed)})
        server.run()


if __name__ == "__main__":
    main()
