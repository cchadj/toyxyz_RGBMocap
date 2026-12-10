"""Face row channel band data: the sample mapping shared with the labels, regions and column extents; numpy only."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mocap import face_timeline as timeline
from mocap.face_data import CHANNELS, FaceArchive
from test_face_emotion import project


def labels_before(labels, held, indices, present=None):
    """frame_labels as it was before the samples were split out of it (b556052)."""
    indices = np.asarray(indices, np.int64)
    present = np.ones(len(indices), bool) if present is None else np.asarray(present, bool)
    inside = present & (indices >= 0) & (indices < len(held))
    sample = np.full(len(indices), -1, np.int64)
    sample[inside] = np.asarray(held)[indices[inside]]
    result = np.full(len(indices), -1, np.int8)
    known = sample >= 0
    result[known] = np.asarray(labels)[sample[known]]
    return result, known & (sample != indices)


def take(start, frames, fps=30.):
    return SimpleNamespace(start=start, frames=frames, fps=fps)


class SampleTests(unittest.TestCase):
    def test_samples_held_gaps_and_present(self):
        # Capture frames 0-1 undetected, 2-3 detected, 4-5 held from 3, 6 detected.
        valid = np.array([0, 0, 1, 1, 0, 0, 1], bool)
        held = np.maximum.accumulate(np.where(valid, np.arange(7), -1))
        samples, is_held = timeline.frame_samples(held, np.array([-3, 0, 1, 2, 3, 4, 5, 6, 7, 99]))
        self.assertEqual(samples.dtype, np.int64)
        self.assertEqual(samples.tolist(), [-1, -1, -1, 2, 3, 3, 3, 6, -1, -1])
        self.assertEqual(is_held.tolist(), [False, False, False, False, False, True, True, False, False, False])
        samples, is_held = timeline.frame_samples(held, np.array([3, 4]), present=np.array([True, False]))
        self.assertEqual((samples.tolist(), is_held.tolist()), ([3, -1], [False, False]))
        self.assertEqual(timeline.sample_labels(np.array([5, 6, 7, 8], np.int8), [-1, 3, 0]).tolist(), [-1, 8, 5])

    def test_labels_are_unchanged(self):
        generator = np.random.default_rng(7)
        for _ in range(50):
            frames = int(generator.integers(1, 40))
            valid = generator.random(frames) < .6
            held = np.maximum.accumulate(np.where(valid, np.arange(frames), -1))
            labels = generator.integers(-1, 6, frames).astype(np.int8)
            indices = generator.integers(-5, frames + 5, 30)
            present = generator.random(30) < .8
            for mask in (None, present):
                expected = labels_before(labels, held, indices, mask)
                result = timeline.frame_labels(labels, held, indices, mask)
                self.assertEqual(result[0].dtype, expected[0].dtype)
                np.testing.assert_array_equal(result[0], expected[0])
                np.testing.assert_array_equal(result[1], expected[1])

    def test_single_video_samples_match_the_archive_resolution(self):
        with tempfile.TemporaryDirectory() as folder:
            root = project(Path(folder).resolve()/'p')
            archive = FaceArchive(root)
            state = json.loads((root/'project.json').read_text(encoding='utf-8'))
            for start in (state['start'], state['start'] + 2/30, state['start'] - 1/30):
                shifted = dict(state, start=start)
                samples, is_held = timeline.single_video_samples(archive.held[0], 15, shifted, archive.info)
                for frame in range(15):
                    slot, sample, index = archive.resolve(root, frame, person=1, state=shifted)
                    expected = -1 if slot < 0 else sample
                    self.assertEqual((samples[frame], is_held[frame]), (expected, expected >= 0 and sample != index),
                                     (start, frame))
                track = SimpleNamespace(labels=np.arange(12, dtype=np.int8) % 6)
                labels, held = timeline.single_video_labels(track, archive.held[0], 15, shifted, archive.info)
                np.testing.assert_array_equal(labels, timeline.sample_labels(track.labels, samples))
                np.testing.assert_array_equal(held, is_held)

    def test_scene_samples_drive_the_scene_labels(self):
        valid = np.ones(40, bool)
        valid[[0, 7, 8, 20]] = False
        held = np.maximum.accumulate(np.where(valid, np.arange(40), -1))
        info = dict(start=0., fps=30.)
        first, second, overlap = take(0., 10), take(12/30, 8), take(15/30, 6)
        spans = [(0., 10/30, first), (12/30, 15/30, second), (15/30, 21/30, overlap)]
        track = SimpleNamespace(labels=(np.arange(40) % 6).astype(np.int8))
        for preferred in (None, second):
            samples, is_held = timeline.scene_samples(held, 30, -2/30, 30., spans, info, preferred)
            owner, frames, takes = timeline.scene_take_frames(-2/30 + np.arange(30)/30, spans, preferred)
            indices = np.full(30, -1, np.int64)
            for number, known in enumerate(takes):
                indices[owner == number] = timeline.capture_indices(known.start, known.fps, frames[owner == number], info)
            expected = labels_before(track.labels, held, indices, owner >= 0)
            labels, labels_held = timeline.scene_labels(track, held, 30, -2/30, 30., spans, info, preferred)
            np.testing.assert_array_equal(labels, expected[0])
            np.testing.assert_array_equal(labels_held, expected[1])
            np.testing.assert_array_equal(is_held, expected[1])
            np.testing.assert_array_equal(labels, timeline.sample_labels(track.labels, samples))
            self.assertEqual(samples[0], -1)  # Before the first take.
            self.assertTrue((samples[(owner < 0)] == -1).all())


class ChannelHelperTests(unittest.TestCase):
    def test_regions_group_the_channels(self):
        regions = [timeline.channel_region(name) for name in CHANNELS]
        self.assertEqual(list(dict.fromkeys(regions)), ['brow', 'cheek', 'eye', 'jaw', 'mouth', 'nose', 'tongue'])
        self.assertEqual(sorted(regions), regions)  # Each region is one contiguous group.
        self.assertEqual(timeline.channel_region('jawOpen'), 'jaw')

    def test_column_extents(self):
        columns = np.array([0, 0, 0, 2, 2, 5])
        values = np.array([[.1, 1.], [.5, 0.], [.3, .2], [.7, .7], [.6, .9], [0., .4]])
        held = np.array([True, False, True, True, True, False])
        column, low, high, all_held = timeline.column_extents(columns, values, held)
        self.assertEqual(column.tolist(), [0, 2, 5])
        np.testing.assert_allclose(low, [[.1, 0.], [.6, .7], [0., .4]])
        np.testing.assert_allclose(high, [[.5, 1.], [.7, .9], [0., .4]])
        self.assertEqual(all_held.tolist(), [False, True, False])
        column, low, high, all_held = timeline.column_extents(np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool))
        self.assertEqual((len(column), len(low), len(high), len(all_held)), (0, 0, 0, 0))


if __name__ == '__main__':
    unittest.main()
