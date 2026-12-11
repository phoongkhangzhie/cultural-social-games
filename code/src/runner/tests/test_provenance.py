"""Hermetic tests for `runner.provenance` -- no GPU/nvidia-smi/the batch scheduler needed
(monkeypatches the capture helpers), asserting the manifest always carries the
fields required for sweep reproducibility (tp, GPU node+type, max_model_len,
vLLM version, resolved run_config policy)."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from runner.provenance import capture_hardware_provenance, HardwareProvenance


def test_hardware_provenance_captures_all_required_fields(monkeypatch):
    monkeypatch.setattr("runner.provenance.capture_gpu_node", lambda: "sphinx9")
    monkeypatch.setattr("runner.provenance.capture_gpu_type", lambda: "NVIDIA H200")
    monkeypatch.setattr("runner.provenance.capture_vllm_version", lambda: "0.19.0")

    hw = capture_hardware_provenance("qwen3-1.7b", tensor_parallel_size=1, max_model_len=32768)

    d = hw.to_dict()
    assert d["tensor_parallel_size"] == 1
    assert d["gpu_node"] == "sphinx9"
    assert d["gpu_type"] == "NVIDIA H200"
    assert d["max_model_len"] == 32768
    assert d["vllm_version"] == "0.19.0"
    # resolved run_config policy -- qwen3_base family: thinking_off=True, system_fold=False
    assert d["run_config_policy"]["family"] == "qwen3_base"
    assert d["run_config_policy"]["thinking_off"] is True
    assert d["run_config_policy"]["system_fold"] is False
    assert hw.unavailable_fields() == []


def test_hardware_provenance_surfaces_unavailable_fields_not_silently(monkeypatch):
    # Simulate a non-the batch scheduler / non-GPU host where nvidia-smi/hostname both fail --
    # the manifest must record None + surface it, never fabricate a value.
    monkeypatch.setattr("runner.provenance.capture_gpu_node", lambda: None)
    monkeypatch.setattr("runner.provenance.capture_gpu_type", lambda: None)
    monkeypatch.setattr("runner.provenance.capture_vllm_version", lambda: None)

    hw = capture_hardware_provenance("gemma-3-4b-it", tensor_parallel_size=1, max_model_len=None)
    assert set(hw.unavailable_fields()) == {"gpu_node", "gpu_type", "max_model_len", "vllm_version"}


def test_unmapped_model_fails_loud():
    import pytest
    with pytest.raises(ValueError):
        capture_hardware_provenance("not-a-real-model", tensor_parallel_size=1, max_model_len=None)
