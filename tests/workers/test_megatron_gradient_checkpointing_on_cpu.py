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

from types import SimpleNamespace

import pytest

from verl.workers.engine.megatron.utils import config_checks


@pytest.mark.parametrize(
    "enabled, forward_only, granularity, rank, should_warn",
    [
        (True, False, None, 0, True),
        (True, False, None, 1, False),
        (True, True, None, 0, False),
        (False, False, None, 0, False),
        (True, False, "full", 0, False),
        (True, False, "selective", 0, False),
    ],
)
def test_megatron_gradient_checkpointing_warning(
    enabled, forward_only, granularity, rank, should_warn, monkeypatch, caplog
):
    monkeypatch.setattr(config_checks.dist, "get_rank", lambda: rank)
    config_checks.warn_if_gradient_checkpointing_ignored(
        SimpleNamespace(enable_gradient_checkpointing=enabled),
        SimpleNamespace(forward_only=forward_only),
        SimpleNamespace(recompute_granularity=granularity),
    )

    warnings = [r.getMessage() for r in caplog.records if r.name == config_checks.__name__]
    if should_warn:
        assert len(warnings) == 1
        assert "model.enable_gradient_checkpointing" in warnings[0]
        assert "override_transformer_config.recompute_granularity" in warnings[0]
    else:
        assert not warnings
