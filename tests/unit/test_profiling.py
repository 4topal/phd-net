from __future__ import annotations

import json

import pytest
import torch
import torch.nn as nn

from phdnet.config.load import load_config
from phdnet.config.schema import validate_config
from phdnet.profiling.complexity import count_complexity, count_parameters, counted_flops
from phdnet.profiling.run import ProfileConfig, load_target, main
from phdnet.profiling.timing import measure, precision_context, resolve_device, summarize_ms


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.spatial_backbone = nn.Conv2d(3, 8, 3, padding=1)
        self.classifier = nn.Linear(8, 2)

    def forward(self, x):
        return self.classifier(self.spatial_backbone(x).mean(dim=(2, 3)))


def test_counter_on_a_hand_computable_model():
    model = _Tiny().eval()
    # conv: 8x8 outputs, 8 filters of 3x3x3; linear: 8 x 2. FLOPs = 2 x MACs.
    assert counted_flops(lambda: model(torch.zeros(1, 3, 8, 8))) == 2 * (8 * 8 * 8 * 27 + 16)
    parameters = count_parameters(model)
    assert parameters["total"] == (3 * 9 * 8 + 8) + (8 * 2 + 2)
    assert parameters["groups"]["spatial_backbone"] == 224
    model.stray = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="stray"):
        count_parameters(model)


@pytest.mark.parametrize(("name", "total"), [("full", 1_505_559), ("baseline", 1_054_289)])
def test_parameter_totals_and_complexity(name, total):
    model, _ = load_target(f"configs/model/{name}.yaml")
    parameters = count_parameters(model)
    assert parameters["total"] == total and len(parameters["groups"]) == 6
    result = count_complexity(model)
    detection, with_mask = result["detection"], result["with_mask"]
    for entry in (detection, with_mask):
        assert entry["total"]["flops"] == entry["learned"]["flops"] + entry["signal_processing"]["flops"]
        assert entry["total"]["flops"] == 2 * entry["total"]["macs"]
    print(name, {k: {p: v["flops"] / 1e9 for p, v in result[k].items()} for k in ("detection", "with_mask")})
    signal = result["signal_processing"]
    if name == "full":
        assert with_mask["learned"]["flops"] > detection["learned"]["flops"]
        # 3 forward and 3x4x6 inverse FFTs of 224x224 points, plus 72 real filters on complex spectra.
        n = 224 * 224
        expected = 75 * 5 * n * torch.log2(torch.tensor(float(n))).item() + 2 * 72 * n
        assert signal["analytical_fft"]["phase_map"]["flops"] == pytest.approx(expected, rel=1e-6)
        assert signal["counted"]["block_dct"]["flops"] > 0
    else:
        assert with_mask == detection and signal["total"]["flops"] == 0


def test_classical_descriptors_are_signal_processing():
    model, _ = load_target("configs/model/classical_freq.yaml")
    result = count_complexity(model)
    assert set(result["signal_processing"]["analytical_fft"]) == {"phase_map", "classical_descriptors"}
    assert result["signal_processing"]["counted"]["classical_descriptors"]["flops"] > 0
    assert result["detection"]["learned"]["flops"] > 0


def test_timing_statistics_and_errors(monkeypatch):
    stats = summarize_ms([float(v) for v in range(1, 101)])
    assert stats["mean_ms"] == 50.5 and stats["p50_ms"] == 50.5 and stats["p99_ms"] == pytest.approx(99.01)
    calls = []
    out = measure(lambda: calls.append(1), torch.device("cpu"), "fp32", warmup=1, iters=2)
    assert len(calls) == 3 and out["peak_vram_mib"] is None
    with pytest.raises(ValueError, match="unsupported precision"):
        precision_context(torch.device("cpu"), "fp16")
    with pytest.raises(ValueError, match="unsupported device"):
        resolve_device("mps")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="not available"):
        resolve_device("cuda")


def test_profile_command_writes_latency_and_stages(tmp_path, capsys):
    config = tmp_path / "p.yaml"
    config.write_text(
        f"output: {tmp_path.as_posix()}/out\n"
        "latency: [{device: cpu, precision: fp32, warmup: 0, iters: 2}]\n"
        "stages: [{device: cpu, precision: bf16, warmup: 0, iters: 1}]\n",
        encoding="utf-8",
    )
    assert main(["--config", str(config), "configs/model/full.yaml"]) == 0
    data = json.loads((tmp_path / "out" / "profile.json").read_text(encoding="utf-8"))
    assert [(e["mode"], e["batch_size"]) for e in data["latency"]] == [("detection", 1), ("with_mask", 1)]
    assert data["latency"][0]["fps"] > 0 and data["latency"][0]["peak_vram_mib"] is None
    stages = data["stages"][0]["stages_mean_ms"]
    assert set(stages) >= {"phase_map", "block_dct", "spatial_backbone", "phase_gate", "freq_branch",
                           "dfsc_fusion", "cls_ccm_heads", "localization_head", "unattributed"}
    assert all(v > 0 for k, v in stages.items() if k != "unattributed")
    assert isinstance(data["warnings"], list)

    assert main(["--config", str(config), "latency=[{device: cpu, precision: fp16}]"]) == 1
    assert "unsupported precision" in capsys.readouterr().err


def test_default_config_is_valid():
    config = validate_config(ProfileConfig, load_config("configs/profile/default.yaml"))
    assert {m.precision for m in config.latency} == {"fp32", "bf16"}
