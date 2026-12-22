from __future__ import annotations

import json

import matplotlib
import numpy as np
import pytest

from phdnet.config.load import load_config
from phdnet.config.schema import validate_config
from phdnet.eval.calibrate import calibrate
from phdnet.eval.evaluate import MetricsConfig, evaluate
from phdnet.eval.jsonio import write_json
from phdnet.eval.predictions import save_predictions
from phdnet.plots.run import PlotConfig, main, parse_figures
from phdnet.plots.style import RC, FigureError, Styles
from tests.metrics_fixtures import make_predictions, meta

MODELS = ("PHD-Net", "Baseline")
NAMES = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def _predictions(separation, sha, *, catalog="ffpp_c23", perturbation=None, split="test", seed=0, reals_only=False):
    rng = np.random.default_rng(seed)
    n_videos, frames = 40, 3
    video = np.repeat([f"{i:03d}" for i in range(n_videos)], frames)
    label = np.repeat(np.zeros(n_videos, int) if reals_only else np.arange(n_videos) % 2, frames)
    manipulation = np.where(label == 1, np.repeat([NAMES[(i // 2) % 4] for i in range(n_videos)], frames), "youtube")
    logit = separation * (2 * label - 1) + rng.normal(0, 1.5, label.size)
    centres = rng.normal(0, 3, (5, 8))
    group = np.array([0 if m == "youtube" else 1 + NAMES.index(m) for m in manipulation])
    info = meta(catalog, sha=sha, perturbation=perturbation, split=split)
    if catalog == "real_on_real":
        info["config"]["real_on_real"] = {}
    return make_predictions(logit, label, video, manipulation=manipulation, info=info,
                            embedding=centres[group] + rng.normal(0, 1, (label.size, 8)))


def _metrics(predictions, folder):
    write_json(folder / "metrics.json", evaluate(predictions, None, MetricsConfig()))


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("plots")
    for model, separation, sha in zip(MODELS, (2.0, 0.8), ("a" * 64, "b" * 64)):
        base = root / model
        clean = _predictions(separation, sha)
        save_predictions(clean, base / "pred")
        _metrics(clean, base / "eval")
        _metrics(clean, base / "sweep" / "clean")
        perturbations = [{"kind": "jpeg", "quality": q} for q in (20, 80, 50)]
        perturbations += [{"kind": "saturation", "factor": f} for f in (0.4, 0.0)]
        for i, p in enumerate(perturbations):
            weaker = separation * (0.3 + 0.1 * i)
            _metrics(_predictions(weaker, sha, perturbation=p), base / "sweep" / str(i))
        history = {
            "stage1": [
                {"train_loss": 1.0 / (e + 1), "val": {"video": {"auc": 0.6 + 0.05 * e}},
                 "telemetry": {"phase_gate_alpha": 1.0 + 0.01 * e} if model == "PHD-Net" else {"phase_gate_alpha": None}}
                for e in range(4)
            ],
            "stage2": [{"train_loss": 0.2, "val": {"video": {"auc": 0.8}}, "telemetry": {}}] * 2,
        }
        (base / "train_history.json").write_text(json.dumps(history), encoding="utf-8")
        flops = 2e9 if model == "PHD-Net" else 8e8
        write_json(base / "profile.json", {"complexity": {"detection": {"total": {"flops": flops}}}})
    sha = "a" * 64
    val = _predictions(2.0, sha, catalog="ffpp_c23_val", split="val", seed=3)
    save_predictions(val, root / "val")
    write_json(root / "calibration.json", calibrate(root / "val"))
    save_predictions(_predictions(2.0, sha, catalog="real_on_real", reals_only=True, seed=4), root / "ror")
    return root


def _config(root, output):
    def per_model(sub):
        return {m: (root / m / sub).as_posix() for m in MODELS}

    return {
        "output": output.as_posix(),
        "models": list(MODELS),
        "figures": [
            {"kind": "roc", "name": "roc", "runs": per_model("eval")},
            {"kind": "robustness", "name": "robustness", "runs": per_model("sweep")},
            {"kind": "training", "name": "training",
             "runs": {m: [(root / m / "train_history.json").as_posix()] for m in MODELS}},
            {"kind": "tsne", "name": "tsne", "runs": per_model("pred")},
            {"kind": "pareto", "name": "pareto", "runs": {
                m: {"metrics": (root / m / "eval").as_posix(), "profile": (root / m).as_posix()} for m in MODELS}},
            {"kind": "calibration", "name": "calibration", "model": "PHD-Net",
             "predictions": (root / "PHD-Net" / "pred").as_posix(),
             "calibration": (root / "calibration.json").as_posix(), "real_on_real": (root / "ror").as_posix()},
        ],
    }


def test_all_six_figures_have_the_expected_content(inputs, tmp_path):
    config = validate_config(PlotConfig, _config(inputs, tmp_path))
    styles = Styles(config.models)
    with matplotlib.rc_context(RC):
        figures = {s.name: s.draw(styles) for s in parse_figures(config)}

    roc_axes = figures["roc"].axes[0]
    assert roc_axes.get_xlabel() == "False positive rate"
    assert len(roc_axes.lines) == 3  # two models and chance
    assert len(roc_axes.child_axes[0].lines) == 2
    assert [line.get_color() for line in roc_axes.lines[:2]] == ["#0072B2", "#D55E00"]

    panels = {a.get_title(): a for a in figures["robustness"].axes if a.get_title()}
    assert list(panels) == ["Saturation (CS)", "JPEG quality"]
    assert [t.get_text() for t in panels["JPEG quality"].get_xticklabels()] == ["clean", "80", "50", "20"]
    assert [t.get_text() for t in panels["Saturation (CS)"].get_xticklabels()] == ["clean", "0.4", "0"]

    titles = [a.get_title() for a in figures["training"].axes if a.get_title()]
    assert titles == ["Training loss", "Val. video AUC", r"Phase gate $\alpha$"]
    gate = next(a for a in figures["training"].axes if "alpha" in a.get_title())
    assert len(gate.lines) == 2  # the full model's gate and the stage boundary; the baseline has none

    assert [a.get_title() for a in figures["tsne"].axes] == list(MODELS)
    assert sum(len(c.get_offsets()) for c in figures["tsne"].axes[0].collections) == 120

    pareto = figures["pareto"].axes[0]
    assert pareto.get_xscale() == "log" and [line.get_xdata()[0] for line in pareto.lines] == [2.0, 0.8]

    top, bottom = figures["calibration"].axes
    assert len(top.lines) == 3 and top.get_ylabel() == "Fraction of fakes"
    assert {t.get_text() for t in bottom.get_legend().get_texts()} == {"real", "fake", "real-on-real"}


def test_plot_command_writes_pdf_and_png(inputs, tmp_path):
    path = tmp_path / "plots.yaml"
    path.write_text(json.dumps(_config(inputs, tmp_path / "out")), encoding="utf-8")
    assert main(["--config", str(path)]) == 0
    for name in ("roc", "robustness", "training", "tsne", "pareto", "calibration"):
        for suffix in ("pdf", "png"):
            assert (tmp_path / "out" / f"{name}.{suffix}").stat().st_size > 2000


@pytest.mark.parametrize(("figure", "change", "message"), [
    (0, {"runs": {"PHD-Net": "nowhere"}}, "missing input"),
    (0, {"runs": {"Other": "PHD-Net/eval"}}, "not in the config's 'models'"),
    (3, {"runs": {"PHD-Net": "nowhere"}}, "predictions"),
    (5, {"real_on_real": "PHD-Net/pred"}, "not a real-on-real"),
])
def test_missing_inputs_raise_and_write_nothing(inputs, tmp_path, figure, change, message, capsys):
    data = _config(inputs, tmp_path / "out")
    for key, value in change.items():
        if key == "runs":
            value = {m: (inputs / v).as_posix() for m, v in value.items()}
        else:
            value = (inputs / value).as_posix()
        data["figures"][figure][key] = value
    data["figures"] = [data["figures"][figure]]
    path = tmp_path / "plots.yaml"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert main(["--config", str(path)]) == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_shipped_configs_parse():
    for name in ("training", "paper"):
        config = validate_config(PlotConfig, load_config(f"configs/plots/{name}.yaml"))
        assert parse_figures(config)
    assert len(parse_figures(validate_config(PlotConfig, load_config("configs/plots/paper.yaml")))) == 6
    with pytest.raises(FigureError):
        Styles(("A",)).of("B")
