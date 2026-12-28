"""Compare the demo chain with the stored measurement on a few FF++ c23 test videos.

    run.ps1 -Offline -Gpu src/phdnet/demo/parity.py
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from phdnet.demo.analyze import Analyzer
from phdnet.demo.config import DEFAULT_CONFIG, Example, example_video, load_demo_config, load_examples
from phdnet.eval.predictions import Predictions, load_predictions
from phdnet.paths import ProjectPaths

REFERENCE = "outputs_v3/measurements/test/00_full_seed42"
EXTRA = (  # besides the examples of the page: low, borderline and wrong scores
    ("youtube", "507"),
    ("Deepfakes", "158_379"),
    ("Face2Face", "227_169"),
    ("FaceSwap", "380_358"),
)


def reference_frames(reference: Predictions, manipulation: str, video_id: str) -> dict[int, float]:
    rows = (reference.manipulation == manipulation) & (reference.video_id == video_id)
    return dict(zip(reference.frame_index[rows].tolist(), reference.prob[rows].tolist()))


def _benchmark(example: Example) -> str:
    return "celebdf_v2" if example.dataset == "celebdf" else f"ffpp_{example.compression}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--reference", default=REFERENCE)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args(argv)
    paths = ProjectPaths.from_env()
    config = load_demo_config(args.config, args.overrides, paths)
    analyzer = Analyzer.from_config(config, paths)
    extra = [Example(id="extra", manipulation=manipulation, video_id=video_id) for manipulation, video_id in EXTRA]
    videos = [*load_examples(config, paths).examples, *extra]
    benchmarks = {name: load_predictions(paths.project / args.reference / name) for name in sorted({_benchmark(e) for e in videos})}
    worst_frame = worst_video = 0.0
    flips = mismatched = 0
    print("class            video           frames ref/demo  ref score  demo score  |video diff|  max|frame diff|")
    for example in videos:
        manipulation, video_id = example.manipulation, example.video_id
        path = example_video(example, paths)
        expected = reference_frames(benchmarks[_benchmark(example)], manipulation, video_id)
        if path is None or not expected:
            print(f"{manipulation:16s} {video_id:15s} not available")
            mismatched += 1
            continue
        with tempfile.TemporaryDirectory() as out:
            result = analyzer.analyze(path, Path(out))
        got = {f["index"]: f["score"] for f in result["frames"] if f["score"] is not None}
        common = sorted(set(got) & set(expected))
        frame_diff = max(abs(got[i] - expected[i]) for i in common)
        ref_score = float(np.mean(list(expected.values())))
        video_diff = abs(result["score"] - ref_score)
        mismatched += int(set(got) != set(expected))
        flips += int((ref_score >= result["threshold"]) != (result["decision"] == "fake"))
        worst_frame, worst_video = max(worst_frame, frame_diff), max(worst_video, video_diff)
        print(
            f"{manipulation:16s} {video_id:15s} {len(expected):3d}/{len(got):<3d}           "
            f"{ref_score:.6f}   {result['score']:.6f}    {video_diff:.2e}      {frame_diff:.2e}"
        )
    print(
        f"{len(videos)} videos: max |video diff| {worst_video:.2e}, max |frame diff| {worst_frame:.2e}, "
        f"videos with another frame set {mismatched}, changed decisions {flips}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
