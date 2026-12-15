# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Startup checks that do not require importing Megatron-Core."""

import logging

import torch.distributed as dist

logger = logging.getLogger(__name__)


def warn_if_gradient_checkpointing_ignored(model_config, engine_config, transformer_config) -> None:
    """Check the resolved transformer configuration, including any provider defaults."""
    if (
        model_config.enable_gradient_checkpointing
        and not engine_config.forward_only
        and transformer_config.recompute_granularity is None
        and dist.get_rank() == 0
    ):
        logger.warning(
            "Megatron ignores model.enable_gradient_checkpointing=True and activation recomputation is off. "
            "To enable it, set override_transformer_config.recompute_granularity "
            "(e.g. 'full' with recompute_method='uniform' and recompute_num_layers=1)."
        )
