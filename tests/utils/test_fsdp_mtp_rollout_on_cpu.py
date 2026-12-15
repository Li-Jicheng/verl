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
from omegaconf import OmegaConf

from verl.trainer.utils import config as config_mod


@pytest.mark.parametrize(
    "strategy, rollout_override, should_warn",
    [
        ("fsdp", {}, True),
        ("fsdp2", {"load_format": "dummy"}, True),
        ("megatron", {}, False),
        ("fsdp", {"name": "sglang"}, False),
        ("fsdp", {"mtp": None}, False),
        ("fsdp", {"mtp": {"enable": False, "enable_rollout": True}}, False),
        ("fsdp", {"mtp": {"enable": True, "enable_rollout": False}}, False),
        ("fsdp", {"load_format": "auto"}, False),
        ("fsdp", {"engine_kwargs": {"vllm": {"load_format": "auto"}}}, False),
        ("fsdp", {"engine_kwargs": {"vllm": {"load-format": "auto"}}}, False),
        ("fsdp", {"engine_kwargs": {"vllm": {"load-format": "auto", "load_format": "dummy"}}}, False),
        ("fsdp", {"engine_kwargs": {"vllm": {"load_format": None}}}, True),
        ("fsdp", {"load_format": "auto", "engine_kwargs": {"vllm": {"load_format": "dummy"}}}, True),
        ("fsdp", {"engine_kwargs": {"vllm": {"speculative_config": {"method": "ngram"}}}}, False),
        ("fsdp", {"engine_kwargs": {"vllm": {"speculative_config": '{"method": "ngram"}'}}}, False),
        ("fsdp", {"engine_kwargs": {"vllm": {"speculative_config": {"method": "qwen3_5_mtp"}}}}, True),
        # The server appends its own --speculative_config after the dashed argument when MTP is enabled.
        ("fsdp", {"engine_kwargs": {"vllm": {"speculative-config": {"draft_load_config": {}}}}}, True),
        ("fsdp", {"mtp": None, "engine_kwargs": {"vllm": {"speculative-config": {"method": "mtp"}}}}, True),
        ("fsdp", {"engine_kwargs": {"vllm": {"speculative_config": {"draft_load_config": {}}}}}, False),
        (
            "fsdp",
            {"engine_kwargs": {"vllm": {"speculative_config": {"draft_load_config": {"load_format": "auto"}}}}},
            False,
        ),
        (
            "fsdp",
            {
                "load_format": "auto",
                "engine_kwargs": {"vllm": {"speculative_config": '{"draft_load_config": {"load_format": "dummy"}}'}},
            },
            True,
        ),
        ("fsdp", {"mtp": None, "engine_kwargs": {"vllm": {"speculative_config": {"method": "mtp"}}}}, True),
        ("fsdp", {"disaggregation": {"enabled": True, "decode_engine_kwargs": {"load_format": "auto"}}}, False),
        (
            "fsdp",
            {
                "engine_kwargs": {"vllm": {"load_format": "auto"}},
                "disaggregation": {"enabled": True, "decode_engine_kwargs": {"load_format": "dummy"}},
            },
            True,
        ),
    ],
)
def test_fsdp_mtp_dummy_loader_warning(strategy, rollout_override, should_warn, monkeypatch, recwarn):
    monkeypatch.setattr(config_mod, "omega_conf_to_dataclass", lambda cfg: SimpleNamespace(validate=lambda *args: None))
    cfg = OmegaConf.create(
        {
            "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
            "data": {"train_batch_size": 1},
            "algorithm": {},
            "actor_rollout_ref": {
                "actor": {"strategy": strategy, "use_dynamic_bsz": True, "policy_loss": {}},
                "model": {"mtp": {"enable": True, "enable_rollout": True, "method": "mtp"}},
                "rollout": {
                    "name": "vllm",
                    "mtp": "${oc.select:actor_rollout_ref.model.mtp, null}",
                    "val_kwargs": {"do_sample": False},
                    **rollout_override,
                },
            },
        }
    )
    OmegaConf.set_readonly(cfg, True)
    config_mod.validate_config(cfg, use_reference_policy=False, use_critic=False)

    warnings = [str(w.message) for w in recwarn if "MTP drafter" in str(w.message)]
    assert len(warnings) == int(should_warn)
    if should_warn:
        assert "load_format=auto" in warnings[0]
