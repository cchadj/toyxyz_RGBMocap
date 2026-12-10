"""Track Face Expression Model: option, crop, preprocessing, download, archive, fusion, labels and export.

No network, model file or GPU: the classifier is a fake callable, OpenCV DNN a
fake net, the download a patched opener into temporary folders, and MediaPipe
the deterministic stub of test_face_multiview with tiny cv2-written videos.
"""
import hashlib
import http.client
import io
import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from mocap import face_emotion as emotion
from mocap import face_expression_model as model
from mocap import face_runtime
from mocap.face_data import (CHANNELS, EXPRESSION_MEMBERS, FILE, FaceArchive, capture_inputs, expression_arrays,
                             face_options, fingerprint, save_options, write)
from mocap.result_artifacts import file_stat
from test_face_emotion import project
from test_face_multiview import (FRAMES, FakeLandmarker, build_scene, canonical, injected_mediapipe,
                                 mediapipe_stub, write_video)


class Temporary(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name).resolve()


def probabilities_for(frames, label, strength=.7):
    """(frames, 8) probabilities with ``strength`` on one MODEL_LABELS entry and the rest spread evenly."""
    rows = np.full((frames, len(model.CLASSES)), (1. - strength)/(len(model.CLASSES) - 1))
    rows[:, emotion.MODEL_LABELS.index(label)] = strength
    return rows


def model_project(root, classified=None, probabilities=None, drop=(), views=None, weights=None,
                  identity_options=None, **replace):
    """The test_face_emotion project (12 frames, frames 0 and 5 undetected) captured with the Expression Model.

    Frames 1-6 read happy and 7-11 surprised; frame 9 is detected but not
    classified unless ``classified`` says otherwise. ``replace`` overrides
    archive members and ``drop`` removes them.
    """
    root = project(root, views, weights)
    with np.load(root/FILE, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    valid = arrays['valid']
    if classified is None:
        classified = valid.copy()
        classified[0, 9] = False
    if probabilities is None:
        probabilities = np.concatenate((probabilities_for(7, 'happy'), probabilities_for(5, 'surprised', .8)))[None]
    affect = np.zeros(valid.shape + (2,), np.float32)
    affect[..., 0], affect[..., 1] = .4, -.2
    options = {'expression_model': True} if identity_options is None else identity_options
    arrays['identity'] = np.asarray(fingerprint(root, *capture_inputs(root), options=options))
    arrays['capture_options'] = np.asarray(['expression_model'])
    arrays.update(expression_arrays(probabilities, affect, classified))
    for key in drop:
        arrays.pop(key)
    arrays.update(replace)
    write(root, **arrays)
    return root


# Option and identity -------------------------------------------------------------------

def legacy_fingerprint(root, media, info, tracks, options):
    """``face_data.fingerprint`` at b556052 for single-camera captures (no views)."""
    files = sorted((key, str(path.relative_to(root)), file_stat(path))
                   for key, path in tracks.items() if isinstance(path, Path))
    data = [2, file_stat(media), info['frames'], info['fps'], info['start'], files]
    projected = [(key, [take.identity(root) for take in takes])
                 for key, takes in sorted(tracks.items()) if isinstance(takes, tuple)]
    if projected:
        data.append(projected)
    capture = [key for key in ('sensitive_detection', 'jaw_from_lips') if options.get(key) is True]
    if capture:
        data.append({'options': capture})
    return json.dumps(data)


class OptionTests(Temporary):
    EXISTING = ('sensitive_detection', 'jaw_from_lips', 'steady_blinks')

    def combinations(self):
        for flags in itertools.product((False, True), repeat=len(self.EXISTING)):
            yield dict(zip(self.EXISTING, flags))

    def assert_identities_unchanged(self, root, inputs):
        media, info, tracks = inputs
        for options in self.combinations():
            legacy = legacy_fingerprint(root, media, info, tracks, options)
            for extra in ({}, {'expression_model': False}):
                with self.subTest(options=options, extra=extra):
                    self.assertEqual(fingerprint(root, media, info, tracks, options={**options, **extra}, views=None),
                                     legacy)
                    stored = dict(info, face_options={**options, **extra})
                    self.assertEqual(fingerprint(root, media, stored, tracks, views=None), legacy)
            on = fingerprint(root, media, info, tracks, options=dict(options, expression_model=True), views=None)
            self.assertNotEqual(on, legacy)
            block = json.loads(on)[-1]
            self.assertEqual(block['options'][-1], 'expression_model')
            self.assertEqual(block['options'][:-1], [key for key in ('sensitive_detection', 'jaw_from_lips')
                                                     if options[key]])

    def test_identity_is_unchanged_with_the_option_off(self):
        root = project(self.tmp/'p')
        self.assert_identities_unchanged(root, capture_inputs(root))
        # People scenes with projected tracks (MAMMA) keep theirs as well.
        group = build_scene(self.tmp/'m', videos=False)
        self.assert_identities_unchanged(group, capture_inputs(group))

    def test_saved_archives_stay_current(self):
        root = project(self.tmp/'p')
        before = (root/'project.json').read_bytes()
        archive = FaceArchive(root)
        self.assertFalse(archive.options['expression_model'])
        self.assertIsNone(archive.expression_probabilities)
        self.assertEqual((root/'project.json').read_bytes(), before)

    def test_off_by_default_and_saved_only_when_on(self):
        self.assertIs(face_options()['expression_model'], False)
        self.assertIs(face_options({'expression_model': 'yes'})['expression_model'], False)
        root = self.tmp/'p'
        root.mkdir()
        (root/'project.json').write_text(json.dumps({'fps': 30}), encoding='utf8')
        before = (root/'project.json').read_bytes()
        save_options(root, {'expression_model': False})
        self.assertEqual((root/'project.json').read_bytes(), before)
        save_options(root, {'expression_model': True})
        self.assertEqual(json.loads((root/'project.json').read_text())['face_options'], {'expression_model': True})
        save_options(root, {})
        self.assertNotIn('face_options', json.loads((root/'project.json').read_text()))

    def test_cli_flag(self):
        from mocap.cli import parser
        base = ['face', 'track', 'project']
        self.assertIsNone(parser().parse_args(base).expression_model)
        self.assertTrue(parser().parse_args(base + ['--expression-model']).expression_model)
        self.assertFalse(parser().parse_args(base + ['--no-expression-model']).expression_model)

    def test_cli_track_passes_the_option_to_the_worker(self):
        from mocap import cli_tools
        from mocap.cli import parser
        root = project(self.tmp/'p')
        sent = []

        def track(*flags):
            args = parser().parse_args(['face', 'track', str(root), *flags])
            with mock.patch('mocap.cli_workflows.model_project', return_value=root), \
                    mock.patch.object(cli_tools, 'run_worker', side_effect=lambda stage, arguments, *_: sent.append(
                        json.loads(arguments[arguments.index('--face-options') + 1]))), \
                    mock.patch('mocap.face_data.FaceArchive', return_value=SimpleNamespace(ids=[1])):
                cli_tools.face_command(args, lambda line: None)
            return sent[-1]
        self.assertIs(track()['expression_model'], False)
        self.assertIs(track('--expression-model')['expression_model'], True)
        self.assertIs(track('--expression-model', '--jaw-from-lips')['jaw_from_lips'], True)


# Crop, preprocessing and outputs ----------------------------------------------------------

class CropTests(unittest.TestCase):
    def test_tight_box_clipped_and_truncated(self):
        points = np.array([[10.7, 20.], [50.2, -3.], [30., 70.9], [12., 40.]])
        self.assertEqual(model.crop_box(points, 64, 60), (10, 0, 50, 60))      # not squared: 40 x 60
        points[1, 0] = 80.5
        self.assertEqual(model.crop_box(points, 64, 60)[2], 64)
        # z and further columns are ignored; every landmark counts, iris points included.
        face = np.zeros((478, 3))
        face[:, :2] = (30., 30.)
        face[0, :2], face[1, :2] = (10.2, 10.9), (40., 41.)
        face[477, :2] = (45.6, 20.)
        face[:, 2] = 999.
        self.assertEqual(model.crop_box(face, 100, 100), (10, 10, 45, 41))

    def test_small_and_non_finite_crops_are_skipped(self):
        self.assertEqual(model.MIN_CROP_PX, 24)
        box = lambda right: model.crop_box(np.array([[10., 10.], [right, 50.]]), 100, 100)
        self.assertIsNone(box(33.9))           # 23 px wide after truncation
        self.assertEqual(box(34.), (10, 10, 34, 50))
        self.assertIsNone(model.crop_box(np.array([[10., 10.], [50., 33.]]), 100, 100))
        self.assertIsNone(model.crop_box(np.array([[10., 10.], [np.nan, 50.]]), 100, 100))
        self.assertIsNone(model.crop_box(np.array([[-40., 10.], [-5., 50.]]), 100, 100))  # outside the image
        self.assertIsNone(model.crop_box(np.zeros((0, 2)), 100, 100))

    def test_uniform_crop_matches_hand_computed_values(self):
        import cv2
        patch = np.zeros((50, 100, 3), np.uint8)
        patch[:] = (0, 128, 255)  # BGR
        blob = model.preprocess(patch, cv2)
        self.assertEqual((blob.shape, blob.dtype), ((1, 3, 224, 224), np.float32))
        self.assertTrue(blob.flags['C_CONTIGUOUS'])
        expected = ((255/255 - .485)/.229, (128/255 - .456)/.224, (0/255 - .406)/.225)   # R, G, B planes
        self.assertAlmostEqual(expected[0], 2.2489083, places=6)
        self.assertAlmostEqual(expected[1], 0.2051821, places=6)
        self.assertAlmostEqual(expected[2], -1.8044444, places=6)
        for plane, value in enumerate(expected):
            np.testing.assert_allclose(blob[0, plane], value, atol=1e-6)

    def test_rgb_order_and_straight_resize(self):
        import cv2
        patch = np.zeros((40, 80, 3), np.uint8)
        patch[:, :40] = (0, 0, 255)    # red on the left (BGR)
        patch[:, 40:] = (255, 0, 0)    # blue on the right
        blob = model.preprocess(patch, cv2)[0]
        high, low = (1 - .485)/.229, (0 - .485)/.229
        # Stretched to 224 x 224 without padding: every row is the same, top to bottom.
        np.testing.assert_allclose(blob[0, :, :100], high, atol=1e-6)
        np.testing.assert_allclose(blob[0, :, 124:], low, atol=1e-6)
        np.testing.assert_allclose(blob[2, :, :100], (0 - .406)/.225, atol=1e-6)
        np.testing.assert_allclose(blob[2, :, 124:], (1 - .406)/.225, atol=1e-6)
        np.testing.assert_allclose(blob[:, 0], blob[:, 223])
        # The authors' recipe: RGB, default bilinear resize to 224 x 224, /255, ImageNet mean and std, NCHW.
        rng = np.random.default_rng(1)
        noisy = rng.integers(0, 256, (37, 61, 3), np.uint8)
        reference = cv2.resize(noisy[..., ::-1].copy(), (224, 224), interpolation=cv2.INTER_LINEAR)/255.
        reference = ((reference - (.485, .456, .406))/(.229, .224, .225)).transpose(2, 0, 1)[None]
        np.testing.assert_allclose(model.preprocess(noisy, cv2), reference.astype(np.float32), atol=1e-6)

    def test_softmax_and_class_order(self):
        logits = np.zeros(8)
        logits[4] = math.log(4.)
        np.testing.assert_allclose(model.softmax(logits), [1/11]*4 + [4/11] + [1/11]*3)
        np.testing.assert_allclose(model.softmax([1000., 1000.]), [.5, .5])
        self.assertEqual(model.CLASSES, ('Anger', 'Contempt', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness',
                                         'Surprise'))
        self.assertEqual(dict(zip(model.CLASSES, emotion.MODEL_LABELS)),
                         dict(Anger='angry', Contempt='contemptuous', Disgust='disgusted', Fear='fearful',
                              Happiness='happy', Neutral='neutral', Sadness='sad', Surprise='surprised'))
        self.assertEqual((model.NAME, emotion.MODEL_NAME), ('hsemotion_enet_b0_8_va_mtl',) * 2)
        self.assertEqual(model.OUTPUTS, 10)

    def test_classify_face(self):
        import cv2
        image = np.zeros((120, 160, 3), np.uint8)
        image[20:80, 30:90] = (0, 255, 0)  # green face region, black elsewhere
        points = np.array([[30., 20.], [90., 80.]])
        seen = []

        def classifier(blob):
            seen.append(blob)
            return np.r_[0., 0., 0., 0., math.log(4.), 0., 0., 0., .3, -.6][None].astype(np.float32)
        probabilities, affect = model.classify_face(image, points, classifier, cv2)
        np.testing.assert_allclose(probabilities, [1/11]*4 + [4/11] + [1/11]*3, atol=1e-6)
        np.testing.assert_allclose(affect, [.3, -.6], atol=1e-6)
        # Only the crop reaches the model: the green plane is full everywhere.
        np.testing.assert_allclose(seen[0][0, 1], (1 - .456)/.224, atol=1e-6)
        self.assertIsNone(model.classify_face(image, np.array([[30., 20.], [50., 80.]]), classifier, cv2))
        self.assertEqual(len(seen), 1)  # a small crop is never classified
        self.assertIsNone(model.classify_face(image, points, lambda blob: np.r_[np.nan, np.zeros(9)], cv2))
        self.assertIsNone(model.classify_face(image, points, lambda blob: np.r_[np.zeros(9), np.inf], cv2))
        with self.assertRaisesRegex(ValueError, '7 values instead of 10'):
            model.classify_face(image, points, lambda blob: np.zeros(7), cv2)

    def test_recorder(self):
        import cv2
        image = np.zeros((60, 60, 3), np.uint8)
        outputs = iter([np.r_[np.zeros(8), .5, .25], np.r_[np.full(8, np.nan), 0., 0.]])
        recorder = model.ExpressionRecorder(lambda blob: next(outputs), 2, 3, cv2)
        face = np.array([[5., 5.], [50., 50.]])
        recorder.record(1, 2, image, face)
        recorder.record(0, 0, image, face)          # non-finite: skipped
        recorder.record(0, 1, image, np.array([[5., 5.], [50., 10.]]))  # small: skipped, no call
        self.assertEqual(recorder.classified.tolist(), [[False, False, False], [False, False, True]])
        np.testing.assert_allclose(recorder.probabilities[1, 2], 1/8)
        np.testing.assert_allclose(recorder.valence_arousal[1, 2], [.5, .25])
        self.assertFalse(recorder.probabilities[0].any())
        self.assertEqual((recorder.probabilities.dtype, recorder.valence_arousal.dtype), (np.float32, np.float32))


class FakeNet:
    def __init__(self, outputs=10, fail=None):
        self.outputs, self.fail, self.inputs, self.targets = outputs, fail, [], []

    def setInput(self, blob, *args):
        self.inputs.append((blob, args))

    def forward(self):
        return np.arange(self.outputs, dtype=np.float32)[None]

    def setPreferableTarget(self, target):
        self.targets.append(target)

    setPreferableBackend = setPreferableTarget


class LoaderTests(unittest.TestCase):
    def cv2(self, net=None, error=None):
        def read(path):
            if error:
                raise error
            self.paths.append(path)
            return net
        self.paths = []
        return SimpleNamespace(dnn=SimpleNamespace(readNetFromONNX=read))

    def test_loads_with_defaults_and_checks_one_blank_input(self):
        net = FakeNet()
        classifier = model.load_classifier(Path('C:/cache/model.onnx'), self.cv2(net))
        self.assertIsInstance(classifier, model.OpenCvClassifier)
        self.assertEqual(self.paths, [str(Path('C:/cache/model.onnx'))])
        self.assertEqual(net.targets, [])  # OpenCV 5's default backend and target run on the CPU.
        blob, args = net.inputs[0]
        self.assertEqual((blob.shape, blob.dtype, float(np.abs(blob).max()), args), ((1, 3, 224, 224), np.float32, 0., ()))
        output = classifier(np.ones((1, 3, 224, 224), np.float32))
        self.assertEqual(np.asarray(output).shape, (1, 10))
        self.assertEqual(float(net.inputs[-1][0].min()), 1.)

    def test_failures_say_how_to_continue(self):
        with self.assertRaisesRegex(RuntimeError, 'could not run the Expression Model.*Untick Expression Model'):
            model.load_classifier('model.onnx', self.cv2(error=ValueError('parse error')))
        with self.assertRaisesRegex(RuntimeError, 'returned 7 values instead of 10.*Untick Expression Model'):
            model.load_classifier('model.onnx', self.cv2(FakeNet(outputs=7)))


# track_clip --------------------------------------------------------------------------------

class SpyRecorder:
    def __init__(self):
        self.calls = []

    def record(self, slot, frame, image, points):
        self.calls.append((slot, frame, image.shape, points.shape))


class TrackClipTests(Temporary):
    def run_clip(self, expressions=None):
        import cv2
        FakeLandmarker.created = []
        FakeLandmarker.events = []
        mp = mediapipe_stub()
        task = mp.tasks.vision
        count = FRAMES
        own = np.tile([40., 20., 140., 220.], (count, 1))
        other = np.tile([180., 20., 280., 220.], (count, 1))
        other[:6] = own[:6]                 # frames 0-5: both people claim one face, so both are rejected
        seen = np.ones(count, bool)
        missing = seen.copy()
        missing[3] = False                  # except frame 3, where person 2 has no search box
        boxes = {1: (own, seen), 2: (other, missing)}
        from mocap.face_capture import track_clip
        return track_clip(self.video, count, 30., [1, 2], boxes, SimpleNamespace(base_options=None), task, mp, cv2,
                          np, lambda current: None, None, expressions)

    def setUp(self):
        super().setUp()
        self.video = self.tmp/'clip.mp4'
        if not write_video(self.video, FRAMES, 90):
            raise unittest.SkipTest('No video codec is available to cv2.')

    def test_only_accepted_detections_are_classified_and_results_are_unchanged(self):
        plain = self.run_clip()
        spy = SpyRecorder()
        spied = self.run_clip(spy)
        for before, after in zip(plain, spied):
            np.testing.assert_array_equal(before, after)
        valid = plain[2]
        expected_valid = np.zeros((2, FRAMES), bool)
        expected_valid[0, 3] = True
        expected_valid[:, 6:] = True
        np.testing.assert_array_equal(valid, expected_valid)
        self.assertEqual(sorted((slot, frame) for slot, frame, *_ in spy.calls),
                         sorted(zip(*np.nonzero(expected_valid))))
        self.assertEqual({(shape, points) for *_, shape, points in spy.calls}, {((240, 320, 3), (478, 3))})

    def test_recorder_fills_the_accepted_frames(self):
        import cv2
        calls = []

        def classifier(blob):
            calls.append(blob.shape)
            return np.r_[np.arange(8.), .1, .2]
        recorder = model.ExpressionRecorder(classifier, 2, FRAMES, cv2)
        result = self.run_clip(recorder)
        np.testing.assert_array_equal(recorder.classified, result[2])
        self.assertEqual(len(calls), int(result[2].sum()))
        self.assertEqual(set(calls), {(1, 3, 224, 224)})
        np.testing.assert_allclose(recorder.probabilities[result[2]], np.tile(model.softmax(np.arange(8.)),
                                                                            (len(calls), 1)), atol=1e-6)
        self.assertFalse(recorder.probabilities[~result[2]].any())


# Download ------------------------------------------------------------------------------

class Response:
    def __init__(self, data, fail=None):
        self.stream, self.fail, self.requested = io.BytesIO(data), fail, 0

    def read(self, size):
        self.requested += size
        if self.fail is not None and self.stream.tell() >= len(self.stream.getvalue())//2:
            raise self.fail
        return self.stream.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class PinTests(unittest.TestCase):
    def test_pinned_source(self):
        self.assertEqual(face_runtime.EXPRESSION_MODEL_URL,
                         'https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/c018fcf96c79c3bd9184f1c9438fe2095c9f1943'
                         '/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx')
        self.assertEqual(face_runtime.EXPRESSION_MODEL_SIZE, 16_049_834)
        self.assertEqual(face_runtime.EXPRESSION_MODEL_SHA256,
                         'c43e056ad388d4a8dc911832b8291435b2af537f967e5870ebd731574ec7e812')
        self.assertEqual(face_runtime.megabytes(16_049_834), '16 MB')
        # Its own cache folder, outside the lock-hashed MediaPipe runtime folder.
        self.assertEqual(face_runtime.EXPRESSION_MODEL_FOLDER, 'cache/face_expression_model')
        self.assertEqual(model.FILE, 'enet_b0_8_va_mtl.onnx')


class DownloadTests(Temporary):
    PAYLOAD =bytes(range(256))*(10*1024) + b'tail'     # 2.5 MiB and a few bytes: several 1 MiB reads

    def setUp(self):
        super().setUp()
        self.folder = self.tmp/'home/cache/face_expression_model'
        for name, value in (('EXPRESSION_MODEL_SIZE', len(self.PAYLOAD)),
                            ('EXPRESSION_MODEL_SHA256', hashlib.sha256(self.PAYLOAD).hexdigest())):
            patcher = mock.patch.object(face_runtime, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.events, self.requests = [], []

    def opener(self, data, fail=None):
        def open_url(url, timeout):
            self.requests.append((url, timeout))
            self.response = Response(data, fail)
            return self.response
        return open_url

    def fetch(self, data=None, fail=None, **options):
        return face_runtime.expression_model(lambda kind, **values: self.events.append((kind, values)),
                                             options.pop('folder', self.folder),
                                             self.opener(self.PAYLOAD if data is None else data, fail))

    def leftovers(self):
        return [path.name for path in self.folder.iterdir()] if self.folder.exists() else []

    def test_download_verifies_and_writes_once(self):
        path = self.fetch()
        self.assertEqual(path, self.folder/model.FILE)
        self.assertEqual(path.read_bytes(), self.PAYLOAD)
        self.assertEqual(self.requests, [(face_runtime.EXPRESSION_MODEL_URL, 40)])
        self.assertEqual(self.leftovers(), [model.FILE])
        progress = [values for kind, values in self.events if kind == 'progress']
        self.assertEqual(progress[0]['current'], 0)
        self.assertEqual(progress[-1]['current'], len(self.PAYLOAD))
        self.assertEqual({values['total'] for values in progress}, {len(self.PAYLOAD)})
        self.assertEqual({values['message'] for values in progress}, {'Downloading the Expression Model (3 MB)'})
        self.assertGreaterEqual(len(progress), 4)
        # Reused while it verifies: no request and no progress.
        self.events.clear()
        self.assertEqual(self.fetch(data=b'unused'), path)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.events, [])

    def test_default_folder_is_in_the_app_cache(self):
        with mock.patch.object(face_runtime, 'HOME', self.tmp/'home'):
            path = face_runtime.expression_model(lambda *a, **k: None, opener=self.opener(self.PAYLOAD))
        self.assertEqual(path, self.tmp/'home/cache/face_expression_model'/model.FILE)

    def assert_fails(self, data=None, fail=None, pattern='Could not download the Expression Model'):
        with self.assertRaisesRegex(RuntimeError, pattern + '.*Untick Expression Model to track faces without it'):
            self.fetch(data, fail)

    def test_short_long_and_altered_files_are_refused(self):
        self.assert_fails(self.PAYLOAD[:-1], pattern='received 2621443 of 2621444 bytes')
        self.assertEqual(self.leftovers(), [])
        self.assert_fails(self.PAYLOAD + b'x', pattern='more than the expected 2621444 bytes')
        self.assertLessEqual(self.response.requested, len(self.PAYLOAD) + 1 + 1024*1024)
        self.assertEqual(self.leftovers(), [])
        altered = bytearray(self.PAYLOAD)
        altered[1000] ^= 1
        self.assert_fails(bytes(altered), pattern='SHA-256 verification')
        self.assertEqual(self.leftovers(), [])

    def test_network_failures_leave_nothing_behind(self):
        self.assert_fails(fail=http.client.IncompleteRead(b'partial', 100), pattern='IncompleteRead')
        self.assertEqual(self.leftovers(), [])
        self.assert_fails(fail=ConnectionResetError('reset by peer'), pattern='reset by peer')
        self.assertEqual(self.leftovers(), [])

        def refuse(url, timeout):
            from urllib.error import URLError
            raise URLError('no route')
        with self.assertRaisesRegex(RuntimeError, 'no route.*Untick Expression Model'):
            face_runtime.expression_model(lambda *a, **k: None, self.folder, refuse)

    def test_a_damaged_file_is_replaced_only_by_a_verified_one(self):
        self.folder.mkdir(parents=True)
        target = self.folder/model.FILE
        target.write_bytes(b'damaged')
        self.assert_fails(self.PAYLOAD[:10])
        self.assertEqual(target.read_bytes(), b'damaged')   # a failed download replaces nothing
        self.assertEqual(self.fetch(), target)
        self.assertEqual(target.read_bytes(), self.PAYLOAD)
        self.assertEqual(self.leftovers(), [model.FILE])


# Archive -------------------------------------------------------------------------------

class ArchiveTests(Temporary):
    def test_round_trip(self):
        root = model_project(self.tmp/'p')
        archive = FaceArchive(root)
        self.assertTrue(archive.options['expression_model'])
        self.assertEqual(archive.expression_model, model.NAME)
        self.assertEqual(archive.expression_classes, list(model.CLASSES))
        self.assertEqual(archive.expression_probabilities.shape, (1, 12, 8))
        self.assertEqual(archive.expression_probabilities.dtype, np.float32)
        self.assertEqual(archive.expression_valence_arousal.shape, (1, 12, 2))
        self.assertEqual(archive.expression_classified.dtype, bool)
        self.assertEqual(np.flatnonzero(~archive.expression_classified[0]).tolist(), [0, 5, 9])
        np.testing.assert_allclose(archive.expression_probabilities[0, 3, emotion.MODEL_LABELS.index('happy')], .7)
        with np.load(root/FILE, allow_pickle=False) as saved:
            self.assertEqual(list(saved.files)[-5:], list(EXPRESSION_MEMBERS))

    def test_old_archives_load_as_before(self):
        root = project(self.tmp/'p')
        archive = FaceArchive(root)
        for key in EXPRESSION_MEMBERS:
            self.assertIsNone(getattr(archive, key))
        self.assertEqual(emotion.archive_method(archive), emotion.NAME)

    def test_malformed_members_are_refused(self):
        frames = 12
        classified = np.ones((1, frames), bool)
        cases = dict(
            missing_member=dict(drop=('expression_classes',)),
            all_members_missing=dict(drop=EXPRESSION_MEMBERS),
            classes_count=dict(expression_probabilities=np.zeros((1, frames, 7), np.float32)),
            integer_probabilities=dict(expression_probabilities=np.zeros((1, frames, 8), np.int32)),
            frames=dict(expression_valence_arousal=np.zeros((1, frames + 1, 2), np.float32)),
            affect_width=dict(expression_valence_arousal=np.zeros((1, frames, 3), np.float32)),
            mask_dtype=dict(expression_classified=np.ones((1, frames), np.uint8)),
            unknown_model=dict(expression_model=np.asarray('another_model')),
            class_order=dict(expression_classes=np.asarray(model.CLASSES[::-1])),
            non_finite=dict(expression_probabilities=np.full((1, frames, 8), np.nan, np.float32)),
            undetected_but_classified=dict(expression_classified=classified),
        )
        for name, change in cases.items():
            with self.subTest(case=name):
                root = model_project(self.tmp/name, **change)
                with self.assertRaisesRegex(ValueError, '^Invalid face tracking data.$'):
                    FaceArchive(root)
        # Members without the recorded capture option are refused as well (the identity itself is current).
        root = model_project(self.tmp/'no_option', capture_options=np.asarray([], dtype=str), identity_options={})
        with self.assertRaisesRegex(ValueError, '^Invalid face tracking data.$'):
            FaceArchive(root)

    def test_survives_preparation(self):
        from mocap.face_smoothing import prepare_archive
        root = model_project(self.tmp/'p')
        raw = FaceArchive(root)
        prepared = prepare_archive(root)
        for key in EXPRESSION_MEMBERS:
            np.testing.assert_array_equal(np.asarray(getattr(prepared, key)), np.asarray(getattr(raw, key)))
        track = prepared.expressions[0]
        self.assertEqual((track.method, track.names), (emotion.MODEL_NAME, emotion.MODEL_LABELS))
        labels, scores = emotion.archive_model_labels(raw, 0)
        np.testing.assert_array_equal(track.labels, labels)
        np.testing.assert_array_equal(track.scores, scores)
        # The channel list still comes from the prepared values.
        self.assertEqual(emotion.readout(track, 3, prepared.channels).split(' · ')[1:],
                         ['mouthSmileLeft 0.70', 'mouthSmileRight 0.70'])


# Fusion ----------------------------------------------------------------------------------

class FusionTests(unittest.TestCase):
    def test_weights_over_classified_views(self):
        a, b, c = (probabilities_for(4, label) for label in ('happy', 'sad', 'angry'))
        probabilities = np.stack((a, b, c))
        affect = np.stack([np.full((4, 2), value) for value in (.2, -.4, .9)])
        weights = np.array([[.6, .6, .5, .7],
                            [.4, .4, .5, .3],
                            [0., 0., 0., 0.]])
        classified = np.array([[1, 1, 0, 0],
                               [1, 0, 0, 0],
                               [0, 0, 1, 0]], bool)
        fused, fused_affect, mask = model.fuse_views(probabilities, affect, classified, weights)
        self.assertEqual(mask.tolist(), [True, True, False, False])
        np.testing.assert_allclose(fused[0], .6*a[0] + .4*b[0], atol=1e-6)
        np.testing.assert_allclose(fused[1], a[1], atol=1e-6)               # renormalised over the classified view
        np.testing.assert_allclose(fused_affect[:2], [[.6*.2 - .4*.4]*2, [.2, .2]], atol=1e-6)
        # A classified view without weight (here gated out) is not used, and nothing else is: unclassified.
        self.assertFalse(fused[2:].any())
        np.testing.assert_allclose(fused[mask].sum(axis=1), 1., atol=1e-6)
        self.assertEqual((fused.dtype, fused_affect.dtype), (np.float32, np.float32))


class CaptureTests(Temporary):
    def setUp(self):
        super().setUp()
        FakeLandmarker.created = []
        FakeLandmarker.events = []
        self.outputs = []

    def classifier(self, blob):
        # Deterministic, finite and different per camera (the stub videos differ in brightness).
        level = float(blob[0, 0].mean())
        output = np.r_[np.linspace(0., 1., 8)*level, .25, -.5]
        self.outputs.append(output)
        return output[None]

    def run_capture(self, group, options):
        import cv2
        from mocap import face_capture, face_surface
        events = []
        binding = np.zeros((len(model_points()), 3), np.int32), np.full((len(model_points()), 3), 1/3, np.float32)
        with injected_mediapipe(), \
                mock.patch.object(face_runtime, 'setup', return_value=self.tmp/'runtime'), \
                mock.patch.object(face_runtime, 'expression_model', return_value=self.tmp/'model.onnx') as fetch, \
                mock.patch.object(model, 'load_classifier', return_value=self.classifier) as load, \
                mock.patch.object(face_surface, 'read_canonical', return_value=canonical()), \
                mock.patch.object(face_surface, 'surface_binding', return_value=('smplx', *binding)):
            result = face_capture.capture(group, set(), lambda kind, **values: events.append((kind, values)),
                                          options=options)
        if load.called:
            self.assertEqual(load.call_args.args, (self.tmp/'model.onnx', cv2))
        return result, events, fetch.call_count

    def test_single_camera(self):
        from mocap.face_smoothing import prepare_archive
        group = build_scene(self.tmp, people=((1, -.6), (2, .6)))
        (count, cached), events, fetched = self.run_capture(group, {'expression_model': True})
        self.assertEqual((count, cached, fetched), (2, False, 1))
        with np.load(group/FILE, allow_pickle=False) as saved:
            self.assertEqual(list(saved.files), ['identity', 'ids', 'channels', 'valid', 'values', 'offsets',
                                                 'indices', 'weights', 'binding_type', 'capture_options',
                                                 'face_boxes', 'views', *EXPRESSION_MEMBERS])
            self.assertEqual(saved['capture_options'].tolist(), ['expression_model'])
        archive = FaceArchive(group)
        self.assertTrue(archive.options['expression_model'])
        self.assertIn('"expression_model"', archive.identity)
        np.testing.assert_array_equal(archive.expression_classified, archive.valid)
        self.assertEqual(len(self.outputs), int(archive.valid.sum()))
        expected = np.array([model.softmax(output[:8]) for output in self.outputs])
        for row in archive.expression_probabilities[archive.valid]:
            self.assertTrue(np.isclose(expected, row, atol=1e-6).all(axis=1).any())
        np.testing.assert_allclose(archive.expression_valence_arousal[archive.valid], [[.25, -.5]]*len(self.outputs))
        self.assertIn(f'Expression Model Person 1: {FRAMES}/{FRAMES} detected frames classified.',
                      [values.get('message') for kind, values in events if kind == 'info'])
        self.assertEqual(prepare_archive(group).expressions[1].method, emotion.MODEL_NAME)
        # The same options reuse the capture without fetching the model; turning it off tracks again without it.
        (_, cached), _, fetched = self.run_capture(group, {'expression_model': True})
        self.assertEqual((cached, fetched), (True, 0))
        (_, cached), _, fetched = self.run_capture(group, {'expression_model': False})
        self.assertEqual((cached, fetched), (False, 0))
        self.assertIsNone(FaceArchive(group).expression_probabilities)

    def test_all_cameras(self):
        from mocap import face_cameras
        group = build_scene(self.tmp)
        face_cameras.save(group, True)
        fused, original = [], model.fuse_views

        def fuse(*args):
            fused.append((args, original(*args)))
            return fused[-1][1]
        with mock.patch.object(model, 'fuse_views', side_effect=fuse):
            self.run_capture(group, {'expression_model': True})
        archive = FaceArchive(group)
        self.assertEqual(archive.views, ['camA', 'camB', 'camC'])
        # Every accepted detection of every camera is classified; camB's are not used (back of the head).
        self.assertEqual(len(self.outputs), 3*FRAMES)
        (probabilities, affect, classified, weights), result = fused[0]
        np.testing.assert_array_equal(classified, archive.view_valid[0])
        self.assertEqual(classified.sum(axis=1).tolist(), [FRAMES, 0, FRAMES])
        np.testing.assert_allclose(weights, archive.view_weights[0])
        np.testing.assert_array_equal(archive.expression_probabilities[0], result[0])
        np.testing.assert_array_equal(archive.expression_classified[0], archive.valid[0])
        # Each frame is the weighted mean of camA's and camC's probabilities with the channels' weights.
        w = archive.view_weights[0].astype(float)
        expected = (w[0, :, None]*probabilities[0] + w[2, :, None]*probabilities[2])/(w[0] + w[2])[:, None]
        np.testing.assert_allclose(archive.expression_probabilities[0], expected, atol=1e-6)
        self.assertFalse(np.allclose(probabilities[0], probabilities[2]))


def model_points():
    from mocap.face_data import POINTS
    return POINTS


# Labels and readout ------------------------------------------------------------------------

class LabelTests(unittest.TestCase):
    def labels(self, rows, classified=None):
        rows = np.asarray(rows, float)
        classified = np.ones(len(rows), bool) if classified is None else np.asarray(classified, bool)
        labels, scores = emotion.model_labels(rows, classified, 30.)
        return [None if label < 0 else emotion.MODEL_LABELS[label] for label in labels], scores

    def test_highest_smoothed_probability(self):
        names, scores = self.labels(probabilities_for(20, 'fearful', .6))
        self.assertEqual(set(names), {'fearful'})
        np.testing.assert_allclose(scores, .6, atol=1e-6)
        # A low probability is still shown as the label.
        names, scores = self.labels(probabilities_for(10, 'sad', .2))
        self.assertEqual(set(names), {'sad'})
        np.testing.assert_allclose(scores, .2, atol=1e-6)

    def test_margin_switching(self):
        happy, neutral = emotion.MODEL_LABELS.index('happy'), emotion.MODEL_LABELS.index('neutral')

        def rows(count, h, n):
            out = np.full((count, 8), (1. - h - n)/6)
            out[:, happy], out[:, neutral] = h, n
            return out
        close = rows(30, .44, .47)     # neutral leads by less than MARGIN
        names, _ = self.labels(np.concatenate((rows(30, .5, .4), close, rows(30, .3, .6))))
        self.assertLess(.47 - .44, emotion.MARGIN)
        self.assertEqual(set(names[:55]), {'happy'})
        self.assertEqual(set(names[70:]), {'neutral'})
        # Frame-by-frame flicker of the top two never switches the label.
        flicker = np.array([rows(1, .45, .44)[0] if frame % 2 else rows(1, .44, .45)[0] for frame in range(40)])
        names, _ = self.labels(flicker)
        self.assertEqual(len(set(names)), 1)
        self.assertIn(names[0], ('happy', 'neutral'))

    def test_gaps(self):
        rows = probabilities_for(25, 'happy', .6)
        classified = np.ones(25, bool)
        classified[10:15] = False
        rows[10:15] = probabilities_for(5, 'angry', .9)  # not classified: ignored
        names, scores = self.labels(rows, classified)
        self.assertEqual(names[10:15], [None]*5)
        self.assertTrue(np.isnan(scores[10:15]).all())
        self.assertEqual(set(names[:10] + names[15:]), {'happy'})
        np.testing.assert_allclose(scores[classified], .6, atol=1e-6)   # gaps do not drag the smoothing
        # The current label carries across a gap: a close lead afterwards does not switch.
        before, after = probabilities_for(10, 'happy', .45), probabilities_for(10, 'sad', .48)
        after[:, emotion.MODEL_LABELS.index('happy')] = .45
        mask = np.r_[np.ones(10, bool), np.zeros(20, bool), np.ones(10, bool)]
        names, _ = self.labels(np.concatenate((before, np.zeros((20, 8)), after)), mask)
        self.assertEqual(set(name for name in names if name), {'happy'})

    def test_archive_tracks_use_the_model_only_with_its_output(self):
        values = np.zeros((6, len(CHANNELS)))
        values[:, CHANNELS.index('mouthSmileLeft')] = .8
        valid = np.ones(6, bool)
        rule = emotion.expression_track(values, valid, CHANNELS, 30.)
        self.assertEqual((rule.method, rule.names), (emotion.NAME, emotion.LABELS))
        output = (probabilities_for(6, 'contemptuous', .5), valid)
        trained = emotion.expression_track(values, valid, CHANNELS, 30., output)
        self.assertEqual((trained.method, trained.names), (emotion.MODEL_NAME, emotion.MODEL_LABELS))
        self.assertEqual(set(trained.names[label] for label in trained.labels), {'contemptuous'})
        np.testing.assert_array_equal(trained.top_index, rule.top_index)

    def test_readout_text(self):
        smile = CHANNELS.index('mouthSmileLeft')
        track = emotion.ExpressionTrack(np.array([4, -1], np.int8), np.array([.714, np.nan], np.float32),
                                        np.array([[smile, -1, -1]]*2, np.int16),
                                        np.array([[.8, 0., 0.]]*2, np.float32), emotion.MODEL_LABELS,
                                        emotion.MODEL_NAME)
        self.assertEqual(emotion.readout(track, 0, CHANNELS), 'happy 71% · mouthSmileLeft 0.80')
        self.assertEqual(emotion.readout(track, 1, CHANNELS), 'no label · mouthSmileLeft 0.80')
        rule = emotion.ExpressionTrack(np.array([2], np.int8), np.array([.6], np.float32),
                                       np.array([[smile, -1, -1]], np.int16), np.array([[.8, 0., 0.]], np.float32))
        self.assertEqual(emotion.readout(rule, 0, CHANNELS), 'surprised · mouthSmileLeft 0.80')

    def test_notes(self):
        self.assertEqual(emotion.estimate_note(emotion.NAME), emotion.ESTIMATE_NOTE)
        self.assertEqual(emotion.estimate_note(None), emotion.ESTIMATE_NOTE)
        note = emotion.estimate_note(emotion.MODEL_NAME)
        self.assertEqual(note, emotion.MODEL_NOTE)
        for words in ('trained model', 'from the face image', 'two times in three', 'hard benchmark',
                      'not a measurement of what the person feels'):
            self.assertIn(words, note)
        self.assertEqual(emotion.LABELS, ('neutral', 'happy', 'surprised', 'sad', 'angry', 'disgusted'))
        self.assertEqual(emotion.NAME, 'rule_of_thumb_v1')


# Export --------------------------------------------------------------------------------

class ExportTests(Temporary):
    def text(self, root, **options):
        from mocap.face_export import write_txt
        state = json.loads((root/'project.json').read_text(encoding='utf-8'))
        stream = io.StringIO()
        write_txt(stream, FaceArchive(root), root, state, 1, True, 'Ana', None, **options)
        return stream.getvalue()

    def test_model_header_and_columns(self):
        root = model_project(self.tmp/'p')
        plain = self.text(root).split('\n')
        lines = self.text(root, emotion=True).split('\n')
        self.assertEqual(lines[:6], plain[:6])
        self.assertEqual(lines[6], '# emotion=hsemotion_enet_b0_8_va_mtl; '
                                   'labels=angry,contemptuous,disgusted,fearful,happy,neutral,sad,surprised')
        rows = [line.split('\t') for line in lines[7:-1]]
        self.assertEqual(rows[0][-2:], ['emotion', 'emotion_score'])
        for row, before in zip(rows[1:], (line.split('\t') for line in plain[7:-1])):
            self.assertEqual(row[:-2], before)
        archive = FaceArchive(root)
        labels, scores = emotion.archive_model_labels(archive, 0)
        by_source = {int(row[2]): row for row in rows[2:]}
        self.assertEqual(rows[1][4:], ['reference', ''] + ['0.0']*52 + ['', ''])
        for source, row in by_source.items():
            sample = int(row[5]) if row[5] else -1
            with self.subTest(source=source):
                if sample < 0 or labels[sample] < 0:
                    self.assertEqual(row[-2:], ['', ''])
                else:
                    self.assertEqual(row[-2:], [emotion.MODEL_LABELS[labels[sample]], f'{scores[sample]:.4f}'])
        self.assertEqual(by_source[0][4], 'missing')
        self.assertEqual(by_source[9][-2:], ['', ''])                         # detected, not classified
        self.assertEqual((by_source[5][4], by_source[5][-2:]), ('held', by_source[4][-2:]))
        self.assertEqual(by_source[2][-2][:5], 'happy')
        self.assertEqual(by_source[11][-2], 'surprised')

    def test_model_output_does_not_change_other_exports(self):
        plain_root, model_root = project(self.tmp/'plain'), model_project(self.tmp/'model')
        self.assertEqual(self.text(model_root), self.text(plain_root))
        rule = self.text(plain_root, emotion=True)
        self.assertIn('# emotion=rule_of_thumb_v1; labels=neutral,happy,surprised,sad,angry,disgusted\n', rule)
        self.assertNotIn('hsemotion', rule)

    def test_camera_columns_keep_their_place(self):
        weights = np.zeros((1, 2, 12), np.float32)
        weights[0, 0] = 1.
        root = model_project(self.tmp/'m', views=['A001', 'C001'], weights=weights)
        lines = self.text(root, emotion=True).split('\n')
        self.assertTrue(lines[6].startswith('# cameras='))
        self.assertTrue(lines[7].startswith('# emotion=hsemotion_enet_b0_8_va_mtl'))
        self.assertEqual(lines[8].split('\t')[-4:], ['cameras', 'camera_weights', 'emotion', 'emotion_score'])
        tracked = next(line.split('\t') for line in lines[9:] if '\t3\t0.100000000\ttracked\t' in line)
        self.assertEqual(tracked[-4:-1], ['A001', '1.0000', 'happy'])


if __name__ == '__main__':
    unittest.main()
