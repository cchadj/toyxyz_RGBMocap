"""Rule-of-thumb expression labels, the readout helpers, TXT emotion columns and the CLI flag."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from mocap import face_emotion as emotion
from mocap.face_data import CHANNELS, POINTS, FaceArchive, capture_inputs, fingerprint, write

FPS = 30.


def vector(**channels):
    """One 52-channel frame; keys without Left/Right set both sides."""
    values = np.zeros(len(CHANNELS))
    for name, value in channels.items():
        for full in (name, name + 'Left', name + 'Right'):
            if full in CHANNELS:
                values[CHANNELS.index(full)] = value
    return values


def sequence(*segments):
    """Concatenate (frames, vector) segments; a None vector marks missing frames."""
    rows = [np.full(len(CHANNELS), np.nan) if values is None else values for count, values in segments
            for _ in range(count)]
    return np.array(rows)


def label_names(labels):
    return [None if index < 0 else emotion.LABELS[index] for index in labels]


class ScoreTests(unittest.TestCase):
    def test_formulas(self):
        values = vector(mouthSmile=.4, cheekSquint=.8, browInnerUp=.6, browOuterUp=.5, eyeWide=.2, jawOpen=.4,
                        mouthFrown=.3, browDown=.2, noseSneer=.1, mouthPress=.4, eyeSquint=.6, mouthUpperUp=.2)
        happy, surprised, sad, angry, disgusted = emotion.emotion_scores(values, CHANNELS)
        self.assertAlmostEqual(happy, .75*.4 + .25*.8)
        self.assertAlmostEqual(surprised, .35*.6 + .25*.5 + .25*.2 + .15*.4)
        self.assertAlmostEqual(sad, .6*.3 + .4*.6*(1 - .5))
        self.assertAlmostEqual(angry, .5*.2 + .2*.1 + .15*.4 + .15*.6)
        self.assertAlmostEqual(disgusted, .5*.1 + .35*.2 + .15*.2)
        # Left and right channels are averaged.
        one_sided = np.zeros(len(CHANNELS))
        one_sided[CHANNELS.index('mouthSmileLeft')] = .8
        self.assertAlmostEqual(emotion.emotion_scores(one_sided, CHANNELS)[0], .75*.4)

    def test_each_label(self):
        cases = dict(happy=vector(mouthSmile=.6, cheekSquint=.4),
                     surprised=vector(browInnerUp=.8, browOuterUp=.8, eyeWide=.8, jawOpen=.5),
                     sad=vector(mouthFrown=.8, browInnerUp=.6),
                     angry=vector(browDown=.8, noseSneer=.3, mouthPress=.5, eyeSquint=.5),
                     disgusted=vector(noseSneer=.8, mouthUpperUp=.8, browDown=.2),
                     neutral=vector(jawOpen=.3, mouthPucker=.9))
        for name, values in cases.items():
            with self.subTest(label=name):
                labels, scores = emotion.sequence_labels(sequence((20, values)), CHANNELS, FPS)
                self.assertEqual(set(label_names(labels)), {name})
                if name == 'neutral':
                    self.assertAlmostEqual(float(scores[10]), 1 - emotion.emotion_scores(values, CHANNELS).max(), places=6)
                else:
                    self.assertGreaterEqual(float(scores[10]), emotion.ON)

    def test_no_fear_label(self):
        self.assertEqual(emotion.LABELS, ('neutral', 'happy', 'surprised', 'sad', 'angry', 'disgusted'))
        self.assertEqual(emotion.NAME, 'rule_of_thumb_v1')


class SequenceTests(unittest.TestCase):
    def smiles(self, scores):
        """Frames whose happy score equals each value (mouthSmile only)."""
        return np.array([vector(mouthSmile=score/.75) for score in scores])

    def test_score_hovering_near_the_threshold_does_not_flicker(self):
        rng = np.random.default_rng(2)
        scores = np.r_[np.linspace(0, .5, 20), .32 + rng.uniform(-.06, .06, 80), np.zeros(20)]
        labels, _ = emotion.sequence_labels(self.smiles(scores), CHANNELS, FPS)
        names = label_names(labels)
        changes = sum(a != b for a, b in zip(names, names[1:]))
        self.assertEqual(changes, 2)  # neutral -> happy -> neutral, once each.
        self.assertTrue(all(name == 'happy' for name in names[25:95]))
        self.assertEqual(names[-1], 'neutral')
        # A plain threshold on the same scores would switch many times.
        self.assertGreater(int(np.count_nonzero(np.diff((scores[20:100] >= emotion.ON).astype(int)))), 2)

    def test_hysteresis_and_margin(self):
        happy = vector(mouthSmile=.6)  # 0.45
        close = vector(mouthSmile=.6, browInnerUp=.55, browOuterUp=.55, eyeWide=.55, jawOpen=.2)
        ahead = vector(mouthSmile=.6, browInnerUp=.7, browOuterUp=.7, eyeWide=.7, jawOpen=.4)
        scores = emotion.emotion_scores(np.array([close, ahead]), CHANNELS)
        self.assertLess(scores[0, 1] - scores[0, 0], emotion.MARGIN)       # surprised beats happy by less than MARGIN
        self.assertGreaterEqual(scores[1, 1] - scores[1, 0], emotion.MARGIN)
        labels, _ = emotion.sequence_labels(sequence((30, happy), (30, close), (30, ahead)), CHANNELS, FPS)
        names = label_names(labels)
        # The close segment (30-59) keeps happy; the window lets the next segment lead by a few frames.
        self.assertEqual(set(names[:55]), {'happy'})
        self.assertEqual(set(names[60:]), {'surprised'})
        # Below ON from neutral stays neutral; once on, a label holds down to OFF.
        weak = self.smiles([.3]*30)
        self.assertEqual(set(label_names(emotion.sequence_labels(weak, CHANNELS, FPS)[0])), {'neutral'})
        held = self.smiles([.4]*30 + [.3]*30 + [.2]*30)
        names = label_names(emotion.sequence_labels(held, CHANNELS, FPS)[0])
        self.assertEqual(set(names[:55]), {'happy'})
        self.assertEqual(set(names[70:]), {'neutral'})

    def test_missing_frames_have_no_label_and_do_not_drag_scores(self):
        happy = vector(mouthSmile=.6)
        values = sequence((10, happy), (5, None), (10, happy))
        labels, scores = emotion.sequence_labels(values, CHANNELS, FPS)
        self.assertEqual(labels[10:15].tolist(), [-1]*5)
        self.assertTrue(np.isnan(scores[10:15]).all())
        self.assertEqual(set(label_names(labels[:10])) | set(label_names(labels[15:])), {'happy'})
        np.testing.assert_allclose(scores[np.r_[0:10, 15:25]], .45, atol=1e-6)
        empty_labels, empty_scores = emotion.sequence_labels(sequence((4, None)), CHANNELS, FPS)
        self.assertEqual(empty_labels.tolist(), [-1]*4)

    def test_strongest_channels(self):
        values = vector(jawOpen=.7, mouthPucker=.5, browInnerUp=.2, cheekPuff=.1, tongueOut=.9)
        values[CHANNELS.index('eyeLookInLeft')] = .95
        values[CHANNELS.index('mouthSmileLeft')] = .6
        self.assertEqual(emotion.strongest(values, CHANNELS),
                         [('jawOpen', .7), ('mouthSmileLeft', .6), ('mouthPucker', .5)])
        self.assertEqual(emotion.strongest(vector(browInnerUp=.1), CHANNELS), [])

    def test_expression_track_and_readout(self):
        values = np.zeros((40, len(CHANNELS)))
        values[1:20] = vector(browInnerUp=.72, browOuterUp=.6, eyeWide=.7, jawOpen=.4)
        values[20:30] = vector(jawOpen=.2)
        valid = np.ones(40, bool)
        valid[0] = False
        track = emotion.expression_track(values, valid, CHANNELS, FPS)
        self.assertEqual(track.labels[0], -1)
        self.assertEqual(track.top_index.shape, (40, emotion.TOP))
        self.assertEqual(emotion.readout(track, 10, CHANNELS),
                         'surprised · browInnerUp 0.72 · eyeWideLeft 0.70 · eyeWideRight 0.70')
        self.assertEqual(emotion.readout(track, 25, CHANNELS), 'neutral · jawOpen 0.20')
        self.assertEqual(emotion.readout(track, 35, CHANNELS), 'neutral')


# TXT --------------------------------------------------------------------------

def project(root, views=None, weights=None):
    root.mkdir(parents=True, exist_ok=True)
    (root/'input.mp4').write_bytes(b'video')
    frames = 12
    (root/'project.json').write_text(json.dumps(dict(start=0., end=frames/FPS, fps=30, frames=frames, width=64,
                                                     height=48, source=dict(path='C:/v/clip.mp4'),
                                                     pipeline=dict(model='gvhmr'))), encoding='utf-8')
    valid = np.ones((1, frames), bool)
    valid[0, [0, 5]] = False  # Frame 0 has no detection yet; frame 5 is held from frame 4.
    values = np.zeros((1, frames, 52), np.float32)
    values[0, :, CHANNELS.index('mouthSmileLeft')] = values[0, :, CHANNELS.index('mouthSmileRight')] = .7
    arrays = dict(identity=np.asarray(fingerprint(root, *capture_inputs(root))), ids=np.asarray([1], np.int32),
                  channels=np.asarray(CHANNELS), valid=valid, values=values,
                  offsets=np.zeros((1, frames, len(POINTS), 2), np.float32),
                  indices=np.zeros((len(POINTS), 3), np.int32), weights=np.zeros((len(POINTS), 3), np.float32),
                  binding_type=np.asarray('smplx'))
    if views is not None:
        arrays.update(face_boxes=np.zeros((1, len(views), frames, 4), np.float32), views=np.asarray(views),
                      view_valid=weights > 0, view_weights=weights)
    write(root, **arrays)
    return root


class TxtTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._dir.name).resolve()

    def tearDown(self):
        self._dir.cleanup()

    def text(self, root, **options):
        from mocap.face_export import write_txt
        state = json.loads((root/'project.json').read_text(encoding='utf-8'))
        stream = io.StringIO()
        write_txt(stream, FaceArchive(root), root, state, 1, True, 'Ana', None, **options)
        return stream.getvalue()

    def test_option_off_is_unchanged(self):
        root = project(self.tmp/'p')
        state = json.loads((root/'project.json').read_text(encoding='utf-8'))
        from mocap.face_export import write_txt
        stream = io.StringIO()
        write_txt(stream, FaceArchive(root), root, state, 1, True, 'Ana', None)
        self.assertEqual(self.text(root, emotion=False), stream.getvalue())
        self.assertNotIn('emotion', stream.getvalue())

    def test_single_camera_columns(self):
        root = project(self.tmp/'p')
        plain = self.text(root).split('\n')
        lines = self.text(root, emotion=True).split('\n')
        self.assertEqual(lines[:6], plain[:6])
        self.assertEqual(lines[6], '# emotion=rule_of_thumb_v1; labels=neutral,happy,surprised,sad,angry,disgusted')
        rows = [line.split('\t') for line in lines[7:-1]]
        plain_rows = [line.split('\t') for line in plain[6:-1]]
        self.assertEqual(rows[0], plain_rows[0] + ['emotion', 'emotion_score'])
        for row, before in zip(rows[1:], plain_rows[1:]):
            self.assertEqual(row[:-2], before)
        states = {row[4]: row[-2:] for row in rows[1:]}
        self.assertEqual(states['reference'], ['', ''])
        self.assertEqual(states['missing'], ['', ''])
        self.assertEqual(states['held'], ['happy', '0.5250'])
        self.assertEqual({tuple(row[-2:]) for row in rows[1:] if row[4] == 'tracked'}, {('happy', '0.5250')})

    def test_multi_camera_column_order(self):
        weights = np.zeros((1, 2, 12), np.float32)
        weights[0, 0] = 1.
        root = project(self.tmp/'m', ['A001', 'C001'], weights)
        lines = self.text(root, emotion=True).split('\n')
        self.assertTrue(lines[6].startswith('# cameras='))
        self.assertTrue(lines[7].startswith('# emotion='))
        header = lines[8].split('\t')
        self.assertEqual(header[-4:], ['cameras', 'camera_weights', 'emotion', 'emotion_score'])
        tracked = next(line.split('\t') for line in lines[9:] if '\ttracked\t' in line)
        self.assertEqual(tracked[-4:], ['A001', '1.0000', 'happy', '0.5250'])

    def test_rows_publish_and_plan_carry_the_option(self):
        from mocap.face_export import plan, publish
        from mocap.workflow_jobs import export_row
        root = project(self.tmp/'p')
        target = self.tmp/'Motion.bvh'
        target.write_text('bvh', encoding='utf-8')
        row = export_row(root, 'initial', root, target, 'Ana', dict(format='bvh', export_face=True, face_format='txt',
                                                                    face_emotion=True))
        self.assertIs(row['face_emotion'], True)
        self.assertNotIn('face_emotion', export_row(root, 'initial', root, target, 'Ana', dict(format='bvh')))
        request = self.tmp/'request.json'
        request.write_text(json.dumps([row, dict(row, target=str(self.tmp/'Other.bvh'), face_format='livelink_csv')]),
                           encoding='utf-8')
        (self.tmp/'Other.bvh').write_text('bvh', encoding='utf-8')
        rows = plan(request, 'save_fbx')
        events = []
        publish(rows, lambda kind, **values: events.append(values))
        outputs = [Path(event['face_output']) for event in events if 'face_output' in event]
        self.assertEqual([path.name for path in outputs], ['Motion_face.txt', 'Other_face.csv'])
        self.assertIn('# emotion=', outputs[0].read_text(encoding='utf-8'))
        self.assertNotIn('emotion', outputs[1].read_text(encoding='utf-8'))

    def test_scene_request_carries_the_option(self):
        from mocap.face_export import plan
        from test_face_multiview import build_scene
        group = build_scene(self.tmp, videos=False)
        spec = dict(root=str(group), people=[1], takes=['actors/person_0001/take_000'], target='scene.blend',
                    export_face=True, face_format='txt', smooth_face=True)
        for extra, expected in (({}, None), ({'face_emotion': True}, True)):
            request = self.tmp/'scene.json'
            request.write_text(json.dumps(dict(spec, **extra)), encoding='utf-8')
            (row, _, _), = plan(request, 'save_blend_scene')
            self.assertEqual(row.get('face_emotion'), expected)


class CliTests(unittest.TestCase):
    def test_parser_and_csv_refusal(self):
        from mocap.cli import parser
        from mocap.cli_workflows import export
        base = ['export', 'project', '--output', 'motion.fbx']
        self.assertFalse(parser().parse_args(base).face_emotion)
        self.assertTrue(parser().parse_args(base + ['--face', 'txt', '--face-emotion']).face_emotion)
        for extra in (['--face', 'livelink_csv', '--face-emotion'], ['--face-emotion']):
            with self.subTest(extra=extra), \
                    mock.patch('mocap.cli_workflows.select_takes', side_effect=AssertionError('not reached')):
                with self.assertRaisesRegex(ValueError, 'use it with --face txt'):
                    export(parser().parse_args(base + extra), lambda line: None)

    def test_export_request_carries_the_option(self):
        from mocap import cli_workflows
        from mocap.cli import parser
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            take = root/'take'
            requests = []

            def worker(stage, arguments, env, report):
                requests.append(json.loads(Path(arguments[arguments.index('--output') + 1]).read_text(encoding='utf-8')))
                return [dict(type='info', face_output=str(root/'out/Motion_face.txt'))]
            for flags, expected in ((['--face', 'txt'], None), (['--face', 'txt', '--face-emotion'], True)):
                args = parser().parse_args(['export', str(take), '--output', str(root/'out'/'Motion.fbx'), *flags])
                with mock.patch.object(cli_workflows, 'select_takes', return_value=(root, None, [('take', take, dict(id=1, name='Ana'))])), \
                        mock.patch.object(cli_workflows, 'root_for', return_value=root), \
                        mock.patch('mocap.face_data.FaceArchive', return_value=SimpleNamespace(index={1: 0})), \
                        mock.patch.object(cli_workflows, 'selected_kind', return_value='initial'), \
                        mock.patch.object(cli_workflows, 'selected_export', return_value=take/'initial.fbx'), \
                        mock.patch.object(cli_workflows, 'environment', return_value={}), \
                        mock.patch.object(cli_workflows, 'run_worker', side_effect=worker):
                    result = cli_workflows.export(args, lambda line: None)
                self.assertEqual(requests[-1][0].get('face_emotion'), expected)
                self.assertNotIn('failed', result)


if __name__ == '__main__':
    unittest.main()
