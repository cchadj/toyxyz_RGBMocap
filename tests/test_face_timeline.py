"""Face timeline row data: frames to expression labels and runs; numpy only, no Qt."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mocap import face_timeline as timeline
from mocap.face_emotion import LABELS, MODEL_LABELS, expression_track
from mocap.face_data import CHANNELS, FaceArchive
from test_face_emotion import project, vector


def track(labels):
    return SimpleNamespace(labels=np.asarray(labels, np.int8))


class StyleTests(unittest.TestCase):
    def test_one_table_in_label_order(self):
        # One row per label: the rule's labels in LABELS order, then the Expression Model's other labels in its order.
        names = tuple(style[0] for style in timeline.EXPRESSION_STYLES)
        self.assertEqual(names, LABELS + tuple(label for label in MODEL_LABELS if label not in LABELS))
        self.assertEqual(names[len(LABELS):], ('contemptuous', 'fearful'))
        self.assertTrue(set(MODEL_LABELS) <= set(names))
        styles = {label: (dark, light, hatched) for label, dark, light, hatched in timeline.EXPRESSION_STYLES}
        self.assertEqual(styles['angry'][:2], styles['disgusted'][:2])          # one red for both
        self.assertEqual((styles['angry'][2], styles['disgusted'][2]), (False, True))  # solid vs hatched
        fills = [(dark, light) for label, (dark, light, _) in styles.items() if label not in ('neutral', 'disgusted')]
        self.assertEqual(len(set(fills)), 4)
        self.assertEqual(styles['happy'][:2], ('#d28e05', '#f2a600'))
        self.assertEqual(styles['surprised'][:2], ('#00a888', '#00b894'))
        self.assertEqual(styles['sad'][:2], ('#338ced', '#257de0'))
        self.assertEqual(styles['angry'][:2], ('#e5484d', '#ec4647'))
        self.assertEqual(styles['neutral'][:2], ('#888888', '#888888'))
        # The model's extra labels reuse a hue as its hatched twin; still no fifth hue and no second solid per hue.
        self.assertEqual(styles['contemptuous'], (*styles['happy'][:2], True))
        self.assertEqual(styles['fearful'], (*styles['surprised'][:2], True))
        solid = [(dark, light) for label, (dark, light, hatched) in styles.items() if label != 'neutral' and not hatched]
        self.assertEqual(len(solid), len(set(solid)))
        self.assertEqual(len({(dark, light) for label, (dark, light, _) in styles.items() if label != 'neutral'}), 4)


class MappingTests(unittest.TestCase):
    def test_runs_gaps_and_held(self):
        labels = np.array([-1, -1, 1, 1, 1, 1, 0, 0, -1, 3, 3], np.int8)
        held = np.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1], bool)
        self.assertEqual(timeline.segments(labels, held, LABELS),
                         ((2, 4, 'happy', False), (4, 6, 'happy', True), (6, 8, 'neutral', False),
                          (9, 10, 'sad', False), (10, 11, 'sad', True)))
        self.assertEqual(timeline.segments(np.full(4, -1, np.int8), np.zeros(4, bool), LABELS), ())
        self.assertEqual(timeline.segments(np.zeros(0, np.int8), np.zeros(0, bool), LABELS), ())
        # The same indices name the model's labels when the track is the Expression Model's.
        self.assertEqual(timeline.segments(labels, held, MODEL_LABELS)[0], (2, 4, 'contemptuous', False))

    def test_held_samples_out_of_range_and_before_the_first_detection(self):
        # Capture frames 0-1 undetected, 2-3 detected, 4-5 held from 3, 6 detected.
        valid = np.array([0, 0, 1, 1, 0, 0, 1], bool)
        held = np.maximum.accumulate(np.where(valid, np.arange(7), -1))
        labels = track([-1, -1, 2, 1, -1, -1, 4])
        result, is_held = timeline.frame_labels(labels.labels, held, np.array([-3, 0, 1, 2, 3, 4, 5, 6, 7, 99]))
        self.assertEqual(result.tolist(), [-1, -1, -1, 2, 1, 1, 1, 4, -1, -1])
        self.assertEqual(is_held.tolist(), [False, False, False, False, False, True, True, False, False, False])
        absent, _ = timeline.frame_labels(labels.labels, held, np.array([2, 3]), present=np.array([True, False]))
        self.assertEqual(absent.tolist(), [2, -1])

    def test_single_video_matches_the_archive_resolution(self):
        with tempfile.TemporaryDirectory() as folder:
            root = project(Path(folder).resolve()/'p')
            archive = FaceArchive(root)
            values = archive.values[0].astype(float)
            values[6:] = vector(browInnerUp=.8, browOuterUp=.8, eyeWide=.8, jawOpen=.5)
            expressions = expression_track(values, archive.valid[0], CHANNELS, 30.)
            state = json.loads((root/'project.json').read_text(encoding='utf-8'))
            for start in (state['start'], state['start'] + 2/30, state['start'] - 1/30):
                shifted = dict(state, start=start)
                count = 15
                labels, held = timeline.single_video_labels(expressions, archive.held[0], count, shifted, archive.info)
                for frame in range(count):
                    slot, sample, index = archive.resolve(root, frame, person=1, state=shifted)
                    expected = -1 if slot < 0 or sample < 0 else expressions.labels[sample]
                    self.assertEqual((labels[frame], held[frame]), (expected, expected >= 0 and sample != index),
                                     (start, frame))
            runs = timeline.segments(*timeline.single_video_labels(expressions, archive.held[0], 12, state, archive.info),
                                     expressions.names)
            self.assertEqual([(a, b, held) for a, b, _, held in runs][:2], [(1, 5, False), (5, 6, True)])
            self.assertEqual(runs[0][2], 'happy')
            self.assertEqual(runs[-1][2], 'surprised')


if __name__ == '__main__':
    unittest.main()
