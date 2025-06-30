from typing import Dict

from diffusion_policy.env_runner.base_lowdim_runner import BaseLowdimRunner
from diffusion_policy.policy.base_lowdim_policy import BaseLowdimPolicy


class DummyLowdimRunner(BaseLowdimRunner):
    """A no-op runner used for offline training where no environment evaluation
    is required. It simply returns an empty log dict so that the training
    workspace can proceed without an environment.
    """

    def __init__(self, output_dir: str = None, **kwargs):
        # Accept arbitrary kwargs to stay compatible with Hydra configs.
        super().__init__(output_dir)

    def run(self, policy: BaseLowdimPolicy) -> Dict:
        # Nothing to evaluate; return an empty dictionary.
        return {} 