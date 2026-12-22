from __future__ import annotations

import cv2
import numpy as np

from phdnet.extract.video import read_first_frames, read_frames_at, read_mask_frames, sample_video, uniform_frame_indices


class FakeCap:
    def __init__(self, count: int, fail_retrieve: set[int] = frozenset()) -> None:
        self.count = count
        self.pos = -1
        self.fail_retrieve = set(fail_retrieve)

    def grab(self) -> bool:
        if self.pos + 1 >= self.count:
            return False
        self.pos += 1
        return True

    def retrieve(self):
        if self.pos in self.fail_retrieve:
            return False, None
        return True, np.full((2, 2, 3), self.pos, dtype=np.uint8)

    def read(self):
        if not self.grab():
            return False, None
        return self.retrieve()


def test_uniform_indices():
    idx = uniform_frame_indices(1000, 32)
    assert len(idx) == 32 and idx[0] == 0 and idx[-1] == 999 and idx == sorted(set(idx))
    assert uniform_frame_indices(10, 32) == list(range(10))
    assert uniform_frame_indices(0, 32) == []
    assert uniform_frame_indices(10, 0) == []
    assert uniform_frame_indices(33, 32) == sorted(set(uniform_frame_indices(33, 32)))


def test_read_frames_at_dedups_and_orders():
    frames = read_frames_at(FakeCap(10), [7, 2, 2, 5])
    assert sorted(frames) == [2, 5, 7]
    assert int(frames[5][0, 0, 0]) == 5


def test_read_frames_at_stops_when_video_ends():
    frames = read_frames_at(FakeCap(4), [1, 3, 8, 9])
    assert sorted(frames) == [1, 3]


def test_read_frames_at_skips_undecodable_frame():
    frames = read_frames_at(FakeCap(6, fail_retrieve={3}), [1, 3, 4])
    assert sorted(frames) == [1, 4]


def test_read_first_frames():
    assert sorted(read_first_frames(FakeCap(10), 3)) == [0, 1, 2]
    assert sorted(read_first_frames(FakeCap(2), 5)) == [0, 1]


def _write_avi(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (frames[0].shape[1], frames[0].shape[0]))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_sample_video_real_file(tmp_path):
    video = tmp_path / "v.avi"
    _write_avi(video, [np.full((32, 32, 3), 10 * i, dtype=np.uint8) for i in range(12)])
    sampled = sample_video(video, 4)
    assert sampled.readable
    assert sorted(sampled.frames) == uniform_frame_indices(12, 4)
    mask = read_mask_frames(video, [0, 5])
    assert mask is not None and sorted(mask) == [0, 5]


def test_sample_video_unreadable(tmp_path):
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"not a video")
    sampled = sample_video(bad, 4)
    assert not sampled.frames
    assert read_mask_frames(tmp_path / "missing.avi", [0]) is None
