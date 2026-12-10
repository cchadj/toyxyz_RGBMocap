"""Multi-camera Track Face: scoring, fusion, persistence, export and stubbed capture.

No MediaPipe, models or GPU: MediaPipe is replaced by a deterministic stub and
the synthetic MAMMA-shaped projects use tiny cv2-written videos.
"""
import io
import json
import math
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from mocap import face_multiview as fusion
from mocap import face_cameras
from mocap.face_data import CHANNELS, POINTS, FaceArchive, capture_inputs, fingerprint, write
from mocap.mamma_body import WORLD_ROTATION
from mocap.people_store import media_receipt
from mocap.result_artifacts import file_stat

FRAMES = 12
SIZE = (320, 240)
FOCAL = 400.
HEAD = 1.62
MEDIAPIPE_CHANNELS = [name for name in CHANNELS if name != 'tongueOut']


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def look_at(center, target=(0., HEAD, 0.)):
    """OpenCV world_to_camera (x right, y down, z forward) in the Y-up world."""
    center, target = np.asarray(center, float), np.asarray(target, float)
    z = (target - center)/np.linalg.norm(target - center)
    x = np.cross(z, (0., 1., 0.))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack((x, y, z))
    matrix[:3, 3] = -matrix[:3, :3] @ center
    return matrix


def intrinsics():
    return np.array([[FOCAL, 0., SIZE[0]/2], [0., FOCAL, SIZE[1]/2], [0., 0., 1.]])


def skeleton(x=0., z=0.):
    """Standing SMPL-X-like joints facing +Z; joint 16 (left shoulder) at +X."""
    joints = np.zeros((22, 3))
    joints[:, 0] = x + np.linspace(-.2, .2, 22)
    joints[:, 1] = np.linspace(.1, 1.4, 22)
    joints[:, 2] = z
    joints[0] = (x, 1.0, z)
    joints[12] = (x, 1.5, z)
    joints[15] = (x, HEAD, z)
    joints[16] = (x + .18, 1.45, z)
    joints[17] = (x - .18, 1.45, z)
    return joints


SIDE = math.radians(50.)
CAMERAS = {'camA': (0., HEAD, 3.), 'camB': (0., HEAD, -3.), 'camC': (3*math.sin(SIDE), HEAD, 3*math.cos(SIDE))}


def write_video(path, frames, level):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, SIZE)
    if not writer.isOpened():
        return False
    for _ in range(frames):
        writer.write(np.full((SIZE[1], SIZE[0], 3), level, np.uint8))
    writer.release()
    reader = cv2.VideoCapture(str(path))
    count = 0
    while reader.read()[0]:
        count += 1
    reader.release()
    return count == frames


def build_scene(base, cameras=('camA', 'camB', 'camC'), people=((1, 0.),), videos=True, rotations=True):
    """A MAMMA-shaped workspace; returns the people group (face project root)."""
    from mocap.scene_camera import VERSION, camera_sources, stamp
    ws = base/'workspace'
    work = ws/'mamma/inference/gen'
    group = ws/'mamma/results/gen'
    K = intrinsics()
    calibration, entries = {}, []
    for index, name in enumerate(cameras):
        matrix = look_at(CAMERAS[name])
        calibration[name] = dict(intrinsic_matrix=K.tolist(),
                                 extrinsics_matrix=np.column_stack((matrix[:3, :3] @ WORLD_ROTATION,
                                                                    matrix[:3, 3])).tolist(),
                                 image_size=list(SIZE), distortion_coeffs=[0.]*4)
        entries.append(dict(id=name, path=f'C:/stale/{name}.mp4', size=list(SIZE), original_size=[640, 480]))
        if videos and not write_video(work/'videos'/(name + '.mp4'), FRAMES, 60 + 50*index):
            raise unittest.SkipTest('No video codec is available to cv2.')
    dump(ws/'project.json', dict(workspace_version=2))
    dump(work/'inputs.json', entries)
    dump(work/'camera-world.json', calibration)
    group.mkdir(parents=True)
    if videos:
        shutil.copy2(work/'videos'/(cameras[0] + '.mp4'), group/'input.mp4')
    else:
        (group/'input.mp4').write_bytes(b'video')
    common = dict(version=1, start=0., end=FRAMES/30, fps=30, frames=FRAMES, width=SIZE[0], height=SIZE[1],
                  source=dict(id=cameras[0], path=f'C:/missing/{cameras[0]}.mp4', width=640, height=480, fps=30.),
                  pipeline=dict(model='mamma', result='initial'), mamma_work='../../inference/gen',
                  workspace_root='../../..')
    dump(group/'project.json', common)
    rows = []
    primary = calibration[cameras[0]]
    world = np.eye(4)
    world[:3, :3] = np.asarray(primary['extrinsics_matrix'])[:, :3] @ WORLD_ROTATION.T
    world[:3, 3] = np.asarray(primary['extrinsics_matrix'])[:, 3]
    for ident, x in people:
        relative = f'actors/person_{ident:04}/take_000'
        take = group/relative
        take.mkdir(parents=True)
        body = take/'body.npz'
        np.savez(body, value=np.zeros(1))
        dump(take/'project.json', dict(common, people_root='../../..', person_id=ident, person_frames=[0, FRAMES],
                                       workspace_root='../../../../..',
                                       mamma_body=dict(file='body.npz', stat=file_stat(body))))
        dump(take/'mamma_source.json', dict(version=1, native=dict(
            raw_source=f'mamma/inference/gen/fit/motion/smplx_params_body_id-{ident - 1}.npz', range=[0, FRAMES])))
        joints = np.repeat(skeleton(x)[None], FRAMES, axis=0)
        arrays = dict(joints=joints, fps=np.array(30.))
        if rotations:
            arrays['rotations'] = np.broadcast_to(np.eye(3), (FRAMES, 22, 3, 3)).astype(np.float32)
        np.savez_compressed(take/'initial_joints.npz', **arrays)
        dump(take/'scene_camera.json', dict(version=VERSION, sources=camera_sources(take), model=stamp(body),
                                            world_to_camera=world.tolist(), K=primary['intrinsic_matrix'],
                                            htd_compatible=False, source_model='mamma'))
        rows.append(dict(id=ident, name=f'Person {ident}', color='#b5b5b5', checked=True, preview=relative,
                         takes=[dict(first=0, end=FRAMES, project=relative)]))
    dump(group/'people.json', dict(version=1, input=media_receipt(group), people=rows, active=rows[0]['id']))
    return group


class Workspace(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._dir.name).resolve()

    def tearDown(self):
        self._dir.cleanup()


# Scores ------------------------------------------------------------------------

def head_rotation(yaw_deg):
    """Global head rotation about +Y; yaw 0 faces +Z."""
    a = math.radians(yaw_deg)
    return np.array([[math.cos(a), 0., math.sin(a)], [0., 1., 0.], [-math.sin(a), 0., math.cos(a)]])


class ScoreTests(unittest.TestCase):
    def facing(self, yaw):
        rotations = head_rotation(yaw)[None]
        return fusion.facing_terms(np.zeros((1, 3)), rotations, (0., 0., 3.))

    def test_facing_full_ramp_and_limit(self):
        self.assertEqual(self.facing(0)[0][0], 1.)
        self.assertEqual(self.facing(fusion.FACING_FULL_DEG - 1)[0][0], 1.)
        middle = self.facing(60)[0][0]
        self.assertTrue(0. < middle < 1.)
        self.assertGreater(self.facing(45)[0][0], middle)
        self.assertAlmostEqual(self.facing(fusion.FACING_LIMIT_DEG)[0][0], 0., places=12)
        self.assertEqual(self.facing(fusion.FACING_LIMIT_DEG + 2)[0][0], 0.)
        self.assertEqual(self.facing(-(fusion.FACING_LIMIT_DEG + 2))[0][0], 0.)
        # A camera behind the head.
        self.assertEqual(self.facing(180)[0][0], 0.)
        facing, lateral, known = fusion.facing_terms(np.zeros((1, 3)), np.eye(3)[None], (0., 0., -3.))
        self.assertEqual((facing[0], known[0]), (0., True))

    def test_lateral_sign_follows_subject_left(self):
        # The subject faces +Z with its left at +X; a camera at +X sees the left side.
        _, lateral, _ = fusion.facing_terms(np.zeros((1, 3)), np.eye(3)[None], (3., 0., 0.))
        self.assertAlmostEqual(lateral[0], 1.)
        _, lateral, _ = fusion.facing_terms(np.zeros((1, 3)), np.eye(3)[None], (-3., 0., 3.))
        self.assertAlmostEqual(lateral[0], -math.sqrt(.5))

    def test_missing_rotation_counts_as_frontal(self):
        facing, lateral, known = fusion.facing_terms(np.zeros((2, 3)), np.full((2, 3, 3), np.nan), (0., 0., -3.))
        self.assertEqual(facing.tolist(), [1., 1.])
        self.assertEqual(lateral.tolist(), [0., 0.])
        self.assertEqual(known.tolist(), [False, False])

    def test_size_score(self):
        scores = fusion.size_score([10., fusion.SIZE_MIN_PX, 60., fusion.SIZE_FULL_PX, 300., np.nan])
        self.assertEqual(scores[[0, 1, 3, 4, 5]].tolist(), [0., 0., 1., 1., 0.])
        self.assertAlmostEqual(scores[2], .5)

    def test_agreement_score(self):
        nose = np.array([[100., 100.]]*5)
        expected = np.array([[100., 100.], [100. + .3*80, 100.], [100. + 80., 100.], [100. + 2*80, 100.],
                             [np.nan, np.nan]])
        scores = fusion.agreement_score(nose, expected, np.full(5, 80.))
        self.assertEqual(scores[[0, 1, 3, 4]].tolist(), [1., 1., 0., 0.])
        self.assertTrue(0. < scores[2] < 1.)
        self.assertEqual(fusion.agreement_score(nose[:1], expected[:1], np.zeros(1)).tolist(), [0.])

    def test_occlusion_score(self):
        self.assertEqual(fusion.occlusion_score([0., .3, .5, .51, 1., np.nan]).round(6).tolist(),
                         [1., .7, .5, 0., 0., 1.])

    def test_product_and_rejection(self):
        score = fusion.observation_score(np.array([1., .5, 1., 1.]), np.array([1., .5, 0., 1.]),
                                         np.array([1., 1., 1., .25]), np.array([1., 1., 1., np.nan]))
        self.assertEqual(score.tolist(), [1., .25, 0., 0.])

    def test_expected_nose_and_projection(self):
        head = np.array([[0., HEAD, 0.]])
        nose = fusion.expected_nose(head, np.eye(3)[None])
        np.testing.assert_allclose(nose, head + fusion.HEAD_TO_NOSE)
        np.testing.assert_allclose(fusion.expected_nose(head, np.full((1, 3, 3), np.nan)), head)
        uv = fusion.project(head, look_at(CAMERAS['camA']), intrinsics())
        np.testing.assert_allclose(uv, [[160., 120.]], atol=1e-9)
        self.assertTrue(np.isnan(fusion.project(np.array([[0., HEAD, 4.]]), look_at(CAMERAS['camA']),
                                                intrinsics())).all())


# Fusion ------------------------------------------------------------------------

def channel(name):
    return CHANNELS.index(name)


class FusionTests(unittest.TestCase):
    def values(self, views, frames=1):
        values = np.zeros((views, frames, len(CHANNELS)))
        for v in range(views):
            values[v] = .1 + .2*v
        return values

    def test_side_channels_follow_the_camera_side(self):
        weights = np.full((2, 1), .5)
        facing = np.ones((2, 1))
        lateral = np.array([[.8], [-.8]])  # View 0 on the subject's left, view 1 on the right.
        combined = fusion.channel_weights(weights, facing, lateral, CHANNELS)
        left, right = channel('eyeBlinkLeft'), channel('eyeBlinkRight')
        self.assertGreater(combined[0, 0, left], .5)
        self.assertLess(combined[0, 0, right], .5)
        self.assertAlmostEqual(combined[0, 0, left], combined[1, 0, right])
        expected = 1 + fusion.SIDE_GAIN*.8
        self.assertAlmostEqual(combined[0, 0, left], expected/(expected + 1 - fusion.SIDE_GAIN*.8))
        # Mirrored cameras mirror the weights.
        mirrored = fusion.channel_weights(weights, facing, -lateral, CHANNELS)
        self.assertAlmostEqual(mirrored[1, 0, left], combined[0, 0, left])
        np.testing.assert_allclose(combined.sum(axis=0), 1.)

    def test_frontal_cameras_are_symmetric_and_non_sided_channels_ignore_side(self):
        weights = np.array([[.7], [.3]])
        frontal = fusion.channel_weights(weights, np.ones((2, 1)), np.zeros((2, 1)), CHANNELS)
        np.testing.assert_allclose(frontal[:, 0, :], np.repeat(weights, len(CHANNELS), axis=1))
        sided = fusion.channel_weights(weights, np.ones((2, 1)), np.array([[1.], [-1.]]), CHANNELS)
        for name in ('jawLeft', 'jawRight', 'mouthLeft', 'mouthRight', 'jawOpen', 'browInnerUp', 'tongueOut'):
            np.testing.assert_allclose(sided[:, 0, channel(name)], weights[:, 0])
        self.assertNotAlmostEqual(sided[0, 0, channel('mouthSmileLeft')], .7)
        # The floor keeps far-side cameras from vanishing.
        self.assertGreater(sided[1, 0, channel('mouthSmileLeft')], 0.)

    def test_side_assumption_is_one_constant(self):
        weights, facing, lateral = np.full((2, 1), .5), np.ones((2, 1)), np.array([[.8], [-.8]])
        with mock.patch.object(fusion, 'MEDIAPIPE_LEFT_IS_SUBJECT_LEFT', False):
            flipped = fusion.channel_weights(weights, facing, lateral, CHANNELS)
        self.assertLess(flipped[0, 0, channel('eyeBlinkLeft')], .5)

    def test_gaze_emphasises_the_frontal_view(self):
        weights = np.full((2, 1), .5)
        lateral = np.zeros((2, 1))
        facing = np.array([[1.], [.5]])
        combined = fusion.channel_weights(weights, facing, lateral, CHANNELS)
        gaze = channel('eyeLookInLeft')
        self.assertAlmostEqual(combined[0, 0, gaze], 1/(1 + .25))
        self.assertAlmostEqual(combined[0, 0, channel('eyeBlinkLeft')], .5)

    def test_zero_one_and_several_valid_views(self):
        fps = 30.
        values = self.values(3, 5)
        none = fusion.view_weights(np.zeros((3, 5)), np.zeros((3, 5), bool), fps)
        self.assertFalse(none.any())
        self.assertFalse(fusion.fuse(values, none, np.ones((3, 5)), np.zeros((3, 5)), CHANNELS).any())
        valid = np.zeros((3, 5), bool)
        valid[1] = True
        one = fusion.view_weights(np.full((3, 5), .8), valid, fps)
        self.assertEqual(one[1].tolist(), [1.]*5)
        self.assertFalse(one[[0, 2]].any())
        lateral = np.array([[.9]*5, [-.6]*5, [.3]*5])
        facing = np.array([[1.]*5, [.4]*5, [.8]*5])
        fused = fusion.fuse(values, one, facing, lateral, CHANNELS)
        np.testing.assert_array_equal(fused, values[1])
        several = fusion.view_weights(np.array([[.9]*5, [.3]*5, [.6]*5]), np.ones((3, 5), bool), fps)
        np.testing.assert_allclose(several.sum(axis=0), 1.)
        frontal = fusion.fuse(values, several, np.ones((3, 5)), np.zeros((3, 5)), CHANNELS)
        np.testing.assert_allclose(frontal, np.einsum('vf,vfc->fc', several, values))
        # The low-scoring view is below the gate; the others are weighted by score.
        np.testing.assert_allclose(several[:, 2], [.9/1.5, 0., .6/1.5])


class TemporalTests(unittest.TestCase):
    fps = 30.

    def test_lowpass_is_zero_phase_and_edge_normalised(self):
        constant = np.full((1, 20), .7)
        np.testing.assert_allclose(fusion.lowpass(constant, self.fps), constant)
        impulse = np.zeros(31)
        impulse[15] = 1.
        smooth = fusion.lowpass(impulse, self.fps)
        np.testing.assert_allclose(smooth, smooth[::-1])
        self.assertEqual(int(np.argmax(smooth)), 15)
        np.testing.assert_allclose(fusion.lowpass(np.full(3, .4), self.fps), .4)

    def test_alternating_scores_do_not_flicker(self):
        frames = 60
        a = np.where(np.arange(frames) % 2 == 0, .9, .3)
        scores = np.stack((a, 1.2 - a))
        valid = np.ones((2, frames), bool)
        gate = fusion.hysteresis(fusion.lowpass(scores, self.fps))
        self.assertTrue(gate.all())
        weights = fusion.view_weights(scores, valid, self.fps)
        self.assertTrue((np.abs(weights - .5) < .05).all())

    def test_noisy_switching_view_fades_with_bounded_steps(self):
        frames = 90
        rng = np.random.default_rng(4)
        a = .9 + rng.uniform(-.05, .05, frames)
        b = np.where(np.arange(frames) < 40, .85, .1) + rng.uniform(-.02, .02, frames)
        weights = fusion.view_weights(np.stack((a, b)), np.ones((2, frames), bool), self.fps)
        steps = np.abs(np.diff(weights[1]))
        kernel = fusion.window(self.fps)
        self.assertLess(steps.max(), .2)
        self.assertLess(steps.max(), 2*kernel.max()/kernel.sum() + .05)
        self.assertGreater(weights[1, 30], .4)
        self.assertEqual(weights[1, -1], 0.)
        gate = fusion.hysteresis(fusion.lowpass(np.stack((a, b)), self.fps))
        self.assertEqual(int(np.count_nonzero(np.diff(gate[1].astype(int)))), 1)

    def test_view_without_detection_has_zero_weight(self):
        frames = 20
        valid = np.ones((2, frames), bool)
        valid[1, 5:8] = False
        weights = fusion.view_weights(np.full((2, frames), .8), valid, self.fps)
        self.assertFalse(weights[1, 5:8].any())
        self.assertEqual(weights[0, 5:8].tolist(), [1.]*3)
        np.testing.assert_allclose(weights.sum(axis=0), 1.)

    def test_fallback_to_an_ungated_valid_view(self):
        frames = 40
        scores = np.zeros((2, frames))
        scores[0, :30] = .95
        scores[1] = .1
        valid = np.ones((2, frames), bool)
        valid[0, 30:] = False
        smoothed = fusion.lowpass(np.where(valid, scores, 0.), self.fps)
        self.assertFalse(fusion.hysteresis(smoothed)[1, 30])
        weights = fusion.view_weights(scores, valid, self.fps)
        self.assertEqual(weights[1, 30], 1.)
        self.assertTrue((weights[:, 30:].sum(axis=0) == 1.).all())


# Options -----------------------------------------------------------------------

class OptionTests(Workspace):
    def test_defaults_and_persistence(self):
        root = self.tmp
        self.assertIsNone(face_cameras.saved(root))
        self.assertFalse(face_cameras.all_cameras(root))
        self.assertTrue(face_cameras.effective(root, True))
        self.assertFalse(face_cameras.effective(root, False))
        (root/'face_capture.npz').write_bytes(b'x')
        self.assertFalse(face_cameras.effective(root, True))
        face_cameras.save(root, True)
        self.assertEqual(json.loads((root/face_cameras.FILE).read_text(encoding='utf-8')),
                         dict(version=1, all_cameras=True))
        self.assertTrue(face_cameras.effective(root, True))
        self.assertTrue(face_cameras.all_cameras(root))
        self.assertFalse(face_cameras.effective(root, False))
        face_cameras.save(root, False)
        self.assertIs(face_cameras.saved(root), False)
        self.assertFalse(face_cameras.all_cameras(root))
        (root/face_cameras.FILE).write_text('{"version": 1, "all_cameras": "yes"}', encoding='utf-8')
        self.assertIsNone(face_cameras.saved(root))
        self.assertFalse(face_cameras.all_cameras(root))
        self.assertFalse(list(root.glob('*.tmp')))


# Views, projection and fingerprints --------------------------------------------

def legacy_fingerprint(root, media, info, tracks, options=()):
    """The single-camera capture identity, including the capture options block."""
    files = sorted((key, str(path.relative_to(root)), file_stat(path))
                   for key, path in tracks.items() if isinstance(path, Path))
    data = [2, file_stat(media), info['frames'], info['fps'], info['start'], files]
    projected = [(key, [take.identity(root) for take in takes])
                 for key, takes in sorted(tracks.items()) if isinstance(takes, tuple)]
    if projected:
        data.append(projected)
    capture = [key for key in ('sensitive_detection', 'jaw_from_lips') if key in options]
    if capture:
        data.append({'options': capture})
    return json.dumps(data)


class ViewTests(Workspace):
    def scene(self, **options):
        return build_scene(self.tmp, videos=False, **options)

    def touch_videos(self, group, names=('camA', 'camB', 'camC')):
        work = group.parents[1]/'inference/gen'
        for name in names:
            (work/'videos').mkdir(parents=True, exist_ok=True)
            (work/'videos'/(name + '.mp4')).write_bytes(b'video ' + name.encode())
        return work

    def test_camera_views_and_reasons(self):
        from mocap.face_data import manifest
        from mocap.face_tracks import camera_views
        group = self.scene()
        work = self.touch_videos(group)
        views, reason = camera_views(group, manifest(group))
        self.assertEqual(reason, '')
        self.assertEqual([view.name for view in views], ['camA', 'camB', 'camC'])
        np.testing.assert_allclose(views[2].center, CAMERAS['camC'], atol=1e-9)
        np.testing.assert_allclose(views[0].world_to_camera, look_at(CAMERAS['camA']), atol=1e-12)
        (work/'videos/camC.mp4').unlink()
        views, reason = camera_views(group, manifest(group))
        self.assertIsNone(views)
        self.assertIn('camC', reason)
        state = manifest(group)
        self.assertIsNone(camera_views(group, dict(state, pipeline=dict(model='exmr')))[0])
        self.assertIsNone(camera_views(group, dict(state, source=dict(id='camB')))[0])

    def test_single_camera_project_has_no_views(self):
        from mocap.face_data import manifest
        from mocap.face_tracks import camera_views
        group = build_scene(self.tmp, cameras=('camA',), videos=False)
        self.touch_videos(group, ('camA',))
        views, reason = camera_views(group, manifest(group))
        self.assertIsNone(views)
        self.assertIn('one camera', reason)

    def test_primary_view_matches_legacy_projection(self):
        from mocap.face_data import manifest
        from mocap.face_tracks import camera_views, read_projected
        group = self.scene(people=((1, 0.), (2, .6)))
        self.touch_videos(group)
        info = manifest(group)
        _, _, tracks = capture_inputs(group)
        views, _ = camera_views(group, info)
        for actor, takes in tracks.items():
            legacy = read_projected(takes, info)
            primary = read_projected(takes, info, views[0])
            np.testing.assert_array_equal(primary[0], legacy[0])
            np.testing.assert_array_equal(primary[1], legacy[1])
            self.assertTrue(legacy[1].all())
            side = read_projected(takes, info, views[2])
            # Person 1 stands at the point every camera looks at; person 2 does not.
            self.assertEqual(np.array_equal(side[0], legacy[0]), actor == 1)
            self.assertTrue(side[1].all())
            # The box centre column and the head row lie on the projected head joint.
            with np.load(takes[0].joints) as saved:
                joints = saved['joints'][0]
            matrix, K = views[2].world_to_camera, views[2].K
            camera = matrix[:3, :3] @ joints[15] + matrix[:3, 3]
            u, v = (K @ camera)[:2]/camera[2]
            x1, y1, x2, y2 = side[0][0]
            self.assertAlmostEqual((x1 + x2)/2, u, places=3)
            self.assertAlmostEqual(y1 + .132*(y2 - y1), v, places=3)

    def test_fingerprint_rule(self):
        group = self.scene()
        work = self.touch_videos(group)
        inputs = capture_inputs(group)
        legacy = legacy_fingerprint(group, *inputs)
        self.assertEqual(fingerprint(group, *inputs), legacy)
        face_cameras.save(group, False)
        self.assertEqual(fingerprint(group, *inputs), legacy)
        face_cameras.save(group, True)
        multi = fingerprint(group, *inputs)
        self.assertNotEqual(multi, legacy)
        entry = json.loads(multi)[-1]
        self.assertEqual(entry[:2], ['all_cameras', fusion.FUSION_VERSION])
        self.assertEqual([name for name, _ in entry[2]], ['camA', 'camB', 'camC'])
        self.assertEqual(json.loads(multi)[:-1], json.loads(legacy))
        stamp = (work/'videos/camB.mp4').stat()
        os.utime(work/'videos/camB.mp4', ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))
        changed = fingerprint(group, *inputs)
        self.assertNotEqual(changed, multi)
        calibration = json.loads((work/'camera-world.json').read_text(encoding='utf-8'))
        dump(work/'camera-world.json', calibration)
        stamp = (work/'camera-world.json').stat()
        os.utime(work/'camera-world.json', ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))
        self.assertNotEqual(fingerprint(group, *inputs), changed)
        # Capture options and views both enter the identity, views last.
        both = dict(sensitive_detection=True, jaw_from_lips=True, steady_blinks=True)
        with_options = legacy_fingerprint(group, *inputs, options=('sensitive_detection', 'jaw_from_lips'))
        combined = json.loads(fingerprint(group, *inputs, options=both))
        self.assertEqual(combined[:-1], json.loads(with_options))
        self.assertEqual(combined[-1][0], 'all_cameras')
        face_cameras.save(group, False)
        self.assertEqual(fingerprint(group, *inputs, options=both), with_options)
        self.assertEqual(fingerprint(group, *inputs, options=dict(steady_blinks=True)), legacy)
        face_cameras.save(group, True)
        # Unresolvable views fall back to one camera and its identity.
        (work/'videos/camC.mp4').unlink()
        self.assertEqual(fingerprint(group, *inputs), legacy)
        self.assertEqual(fingerprint(group, *inputs, options=both), with_options)

    def archive(self, group, views, view_valid=None, view_weights=None, identity=None):
        frames, count = FRAMES, 1
        arrays = dict(identity=np.asarray(identity or fingerprint(group, *capture_inputs(group))),
                      ids=np.asarray([1], np.int32), channels=np.asarray(CHANNELS),
                      valid=np.ones((count, frames), bool), values=np.zeros((count, frames, 52), np.float32),
                      offsets=np.zeros((count, frames, len(POINTS), 2), np.float32),
                      indices=np.zeros((len(POINTS), 3), np.int32), weights=np.zeros((len(POINTS), 3), np.float32),
                      binding_type=np.asarray('smplx'),
                      face_boxes=np.zeros((count, len(views), frames, 4), np.float32), views=np.asarray(views))
        if view_valid is not None:
            arrays.update(view_valid=view_valid, view_weights=view_weights, fusion=np.asarray('all_cameras/1'),
                          occlusion=np.asarray(['none']*len(views)))
        write(group, **arrays)

    def test_archive_members_and_identity(self):
        group = self.scene()
        self.touch_videos(group)
        names = ['camA', 'camB', 'camC']
        self.archive(group, ['camA'])
        archive = FaceArchive(group)  # Legacy single-camera archive.
        self.assertIsNone(archive.view_valid)
        self.assertIsNone(archive.view_weights)
        face_cameras.save(group, True)
        with self.assertRaises(ValueError):  # The option change makes it out of date.
            FaceArchive(group)
        valid = np.ones((1, 3, FRAMES), bool)
        weights = np.full((1, 3, FRAMES), 1/3, np.float32)
        self.archive(group, names, valid, weights)
        archive = FaceArchive(group)
        self.assertEqual(archive.views, names)
        self.assertEqual(archive.view_valid.shape, (1, 3, FRAMES))
        self.assertEqual(archive.fusion, 'all_cameras/1')
        self.assertEqual(archive.occlusion, ['none']*3)
        self.archive(group, names, valid[:, :2], weights)
        with self.assertRaises(ValueError):
            FaceArchive(group)
        self.archive(group, names, valid, weights.astype(np.int32))
        with self.assertRaises(ValueError):
            FaceArchive(group)
        face_cameras.save(group, False)
        self.archive(group, ['camA'])
        self.assertIsNone(FaceArchive(group).view_weights)



class CliCameraTests(Workspace):
    scene, touch_videos = ViewTests.scene, ViewTests.touch_videos

    def track(self, group, *flags):
        from mocap import cli_tools
        from mocap.cli import parser
        take = group/'actors/person_0001/take_000'
        args = parser().parse_args(['face', 'track', str(take), '--model', 'mamma', *flags])
        calls = []
        with mock.patch('mocap.cli_workflows.model_project', return_value=take),                 mock.patch.object(cli_tools, 'run_worker', side_effect=lambda *call: calls.append(call)),                 mock.patch('mocap.face_data.FaceArchive', return_value=SimpleNamespace(ids=[1])):
            result = cli_tools.face_command(args, lambda line: None)
        return result, calls

    def test_parser(self):
        from mocap.cli import parser
        base = ['face', 'track', 'project']
        self.assertIsNone(parser().parse_args(base).all_cameras)
        self.assertTrue(parser().parse_args(base + ['--all-cameras']).all_cameras)
        self.assertFalse(parser().parse_args(base + ['--no-all-cameras']).all_cameras)

    def test_track_saves_the_choice_before_the_worker(self):
        group = self.scene()
        self.touch_videos(group)
        result, calls = self.track(group)
        self.assertEqual((result['all_cameras'], face_cameras.saved(group)), (True, True))
        self.assertEqual(len(calls), 1)
        result, _ = self.track(group, '--no-all-cameras')
        self.assertEqual((result['all_cameras'], face_cameras.saved(group)), (False, False))
        result, _ = self.track(group)  # Omitted: keep the saved choice.
        self.assertIs(result['all_cameras'], False)

    def test_projects_without_views_refuse_the_flag_and_write_nothing(self):
        group = self.scene()
        self.touch_videos(group, ('camA', 'camB'))  # camC has no prepared video.
        result, calls = self.track(group)
        self.assertNotIn('all_cameras', result)
        self.assertEqual(len(calls), 1)
        with self.assertRaisesRegex(ValueError, 'two or more cameras'):
            self.track(group, '--all-cameras')
        self.track(group, '--no-all-cameras')
        self.assertFalse((group/face_cameras.FILE).exists())


# TXT export ----------------------------------------------------------------------

HEADER = ('export_frame\texport_seconds\tsource_frame\tsource_seconds\tstate\tlast_detected_source_frame\t'
          'browDownLeft\tbrowDownRight\tbrowInnerUp\tbrowOuterUpLeft\tbrowOuterUpRight\tcheekPuff\t'
          'cheekSquintLeft\tcheekSquintRight\teyeBlinkLeft\teyeBlinkRight\teyeLookDownLeft\teyeLookDownRight\t'
          'eyeLookInLeft\teyeLookInRight\teyeLookOutLeft\teyeLookOutRight\teyeLookUpLeft\teyeLookUpRight\t'
          'eyeSquintLeft\teyeSquintRight\teyeWideLeft\teyeWideRight\tjawForward\tjawLeft\tjawOpen\tjawRight\t'
          'mouthClose\tmouthDimpleLeft\tmouthDimpleRight\tmouthFrownLeft\tmouthFrownRight\tmouthFunnel\t'
          'mouthLeft\tmouthLowerDownLeft\tmouthLowerDownRight\tmouthPressLeft\tmouthPressRight\tmouthPucker\t'
          'mouthRight\tmouthRollLower\tmouthRollUpper\tmouthShrugLower\tmouthShrugUpper\tmouthSmileLeft\t'
          'mouthSmileRight\tmouthStretchLeft\tmouthStretchRight\tmouthUpperUpLeft\tmouthUpperUpRight\t'
          'noseSneerLeft\tnoseSneerRight\ttongueOut')
# Output of the exporter before multi-camera fusion, for the archive below.
GOLDEN = ('# rgbmocap_face_v1\n'
          '# channels=ARKit52; tongueOut=unsupported_zero\n'
          '# frame_origin=0; timestamps=seconds; missing_values=empty\n'
          '# state=tracked,held,missing,reference\n'
          '# person="Ana"\n'
          '# fps=30.000000000; capture_fps=30; capture_start=0.000000000\n'
          + HEADER + '\n'
          '0\t0.000000000\t\t\treference\t' + '\t0.0'*52 + '\n'
          '1\t0.033333333\t0\t0.000000000\tmissing\t' + '\t'*52 + '\n'
          '2\t0.066666667\t1\t0.033333333\ttracked\t1\t0.5000000' + '\t0.2500000'*51 + '\n'
          '3\t0.100000000\t2\t0.066666667\theld\t1\t0.5000000' + '\t0.2500000'*51 + '\n')


class TxtTests(Workspace):
    def project(self, views=None, weights=None):
        root = self.tmp/'p'
        root.mkdir(exist_ok=True)
        (root/'input.mp4').write_bytes(b'video')
        dump(root/'project.json', dict(start=0., end=.1, fps=30, frames=3, width=64, height=48,
                                       source=dict(path='C:/v/clip.mp4'), pipeline=dict(model='gvhmr')))
        valid = np.array([[False, True, False]])
        values = np.zeros((1, 3, 52), np.float32)
        values[0, 1] = .25
        values[0, 1, 0] = .5
        arrays = dict(identity=np.asarray(fingerprint(root, *capture_inputs(root))), ids=np.asarray([1], np.int32),
                      channels=np.asarray(CHANNELS), valid=valid, values=values,
                      offsets=np.zeros((1, 3, len(POINTS), 2), np.float32),
                      indices=np.zeros((len(POINTS), 3), np.int32), weights=np.zeros((len(POINTS), 3), np.float32),
                      binding_type=np.asarray('smplx'))
        if views is not None:
            arrays.update(face_boxes=np.zeros((1, len(views), 3, 4), np.float32), views=np.asarray(views))
        if weights is not None:
            arrays.update(view_valid=weights > 0, view_weights=weights)
        write(root, **arrays)
        return root

    def text(self, root):
        from mocap.face_export import write_txt
        state = json.loads((root/'project.json').read_text(encoding='utf-8'))
        stream = io.StringIO()
        write_txt(stream, FaceArchive(root), root, state, 1, True, 'Ana', None)
        return stream.getvalue()

    def test_single_view_text_is_unchanged(self):
        self.assertEqual(self.text(self.project()), GOLDEN)
        self.assertEqual(self.text(self.project(['clip'])), GOLDEN)
        weights = np.ones((1, 1, 3), np.float32)
        self.assertEqual(self.text(self.project(['clip'], weights)), GOLDEN)

    def test_multi_view_appends_comment_and_columns(self):
        weights = np.zeros((1, 2, 3), np.float32)
        weights[0, :, 1] = (.62, .38)
        weights[0, :, 2] = (0., 1.)  # Never used: frame 2 is held from frame 1.
        text = self.text(self.project(['A001', 'C001'], weights))
        lines = text.split('\n')
        golden = GOLDEN.split('\n')
        self.assertEqual(lines[:6], golden[:6])
        self.assertEqual(lines[6], '# cameras=["A001", "C001"]; camera_weights=normalized_expression_weights; '
                                   'separator=semicolon')
        rows = lines[7:]
        self.assertEqual(rows[0], golden[6] + '\tcameras\tcamera_weights')
        self.assertEqual(rows[1], golden[7] + '\t\t')                       # reference
        self.assertEqual(rows[2], golden[8] + '\t\t')                       # missing
        self.assertEqual(rows[3], golden[9] + '\tA001;C001\t0.6200;0.3800')  # tracked
        self.assertEqual(rows[4], golden[10] + '\tA001;C001\t0.6200;0.3800')  # held
        self.assertEqual(rows[5:], golden[11:])

    def test_live_link_csv_is_unchanged(self):
        from mocap.face_export import write_live_link_csv
        state = json.loads((self.project().joinpath('project.json')).read_text(encoding='utf-8'))
        single = io.StringIO()
        write_live_link_csv(single, FaceArchive(self.tmp/'p'), self.tmp/'p', state, 1, True, None)
        weights = np.zeros((1, 2, 3), np.float32)
        weights[0, 0, 1] = 1.
        root = self.project(['A001', 'C001'], weights)
        multi = io.StringIO()
        write_live_link_csv(multi, FaceArchive(root), root, state, 1, True, None)
        self.assertEqual(multi.getvalue(), single.getvalue())


# Occlusion -------------------------------------------------------------------------

class OcclusionTests(unittest.TestCase):
    def test_other_people_masks_cover_the_face_box(self):
        from mocap.face_tracks import CameraView
        from mocap.face_views import occlusion
        view = CameraView('camA', Path('camA.mp4'), SIZE[0], SIZE[1], intrinsics(), look_at(CAMERAS['camA']))
        frames = 3
        front = np.repeat(skeleton(.05, 1.)[None], frames, axis=0)
        front[2] += (4., 0., 0.)  # Frame 2: the other person is far to the side.
        bodies = {1: (np.repeat(skeleton()[None], frames, axis=0), None, False), 2: (front, None, False)}
        extents = np.full((2, frames, 4), np.nan, np.float32)
        extents[0] = (140, 100, 180, 140)
        valid = np.zeros((2, frames), bool)
        valid[0] = True
        reads = []

        class Masks:
            def read(self, frame, ident):
                reads.append((frame, ident))
                mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
                if frame == 0:
                    mask[:, :160] = 255  # Left half of the face box.
                return mask
        fractions = occlusion(view, Masks(), {1: 3, 2: 7}, [1, 2], bodies, extents, valid)
        self.assertAlmostEqual(float(fractions[0, 0]), .5)
        self.assertEqual(fractions[0, 1:].tolist(), [0., 0.])
        self.assertFalse(fractions[1].any())
        self.assertEqual(reads, [(0, 7), (1, 7)])  # Never the person's own mask; not on frame 2.
        self.assertEqual(fusion.occlusion_score(fractions[0]).tolist(), [.5, 1., 1.])


# Stubbed capture -------------------------------------------------------------------

def layout():
    index = np.arange(478)
    points = np.stack((.1 + .8*((index*37) % 478)/477, .1 + .8*((index*91) % 478)/477,
                       .01*((index*13) % 7)), axis=1)
    points[1] = (.5, .5, 0.)
    return points


LAYOUT = layout()


def stub_value(frame, instance, index):
    return ((frame + 1)*(index + 3)*(instance + 2) % 89)/100.


class FakeLandmarker:
    created = []
    events = []

    def __init__(self, options):
        self.index = len(FakeLandmarker.created)
        self.options = options
        self.calls = []
        FakeLandmarker.created.append(self)
        FakeLandmarker.events.append(('create', self.index))

    @classmethod
    def create_from_options(cls, options):
        return cls(options)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        FakeLandmarker.events.append(('close', self.index))

    def detect_for_video(self, image, timestamp):
        frame = round(timestamp*30/1000)
        self.calls.append(frame)
        points = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in LAYOUT]
        shapes = [SimpleNamespace(category_name='_neutral', score=.5)] + [
            SimpleNamespace(category_name=name, score=stub_value(frame, self.index, j))
            for j, name in enumerate(MEDIAPIPE_CHANNELS)]
        return SimpleNamespace(face_landmarks=[points], face_blendshapes=[shapes])

    detect = None


def mediapipe_stub():
    module = types.ModuleType('mediapipe')
    module.Image = lambda image_format, data: SimpleNamespace(image_format=image_format, data=data)
    module.ImageFormat = SimpleNamespace(SRGB='srgb')

    class BaseOptions:
        Delegate = SimpleNamespace(CPU='cpu')

        def __init__(self, **values):
            self.__dict__.update(values)
    vision = SimpleNamespace(FaceLandmarkerOptions=lambda **values: SimpleNamespace(**values),
                             RunningMode=SimpleNamespace(VIDEO='video', IMAGE='image'),
                             FaceLandmarker=FakeLandmarker)
    module.tasks = SimpleNamespace(vision=vision, BaseOptions=BaseOptions)
    return module


class injected_mediapipe:
    """Provide the stub as ``mediapipe`` without unloading other modules on exit."""

    def __init__(self, module=None):
        self.module = module

    def __enter__(self):
        self.previous = sys.modules.get('mediapipe')
        sys.modules['mediapipe'] = self.module or mediapipe_stub()
        return sys.modules['mediapipe']

    def __exit__(self, *_):
        if self.previous is None:
            sys.modules.pop('mediapipe', None)
        else:
            sys.modules['mediapipe'] = self.previous


def canonical():
    rng = np.random.default_rng(5)
    return (rng.normal(size=(468, 3))*(6., 8., 3.)).astype(np.float32)


def neutral_weights():
    return np.array([1.25 if c == 'jawOpen' else .45 if c == 'mouthPucker' else .25 if c.startswith('eyeBlink')
                     else .18 if c.startswith('mouthSmile') else 0 for c in CHANNELS])


class OpenReaders:
    """Wrap cv2.VideoCapture to record how many clips are open at once."""

    def __init__(self, cv2):
        self.real, self.open, self.most, self.paths = cv2.VideoCapture, 0, 0, []

    def __call__(self, path):
        reader = self.real(path)
        self.open += 1
        self.most = max(self.most, self.open)
        self.paths.append(Path(path).name)
        tracker = self

        class Reader:
            def read(self):
                return reader.read()

            def release(self):
                tracker.open -= 1
                reader.release()
        return Reader()


class CaptureTests(Workspace):
    def setUp(self):
        super().setUp()
        FakeLandmarker.created = []
        FakeLandmarker.events = []
        self.canonical = canonical()
        self.binding = np.zeros((len(POINTS), 3), np.int32), np.full((len(POINTS), 3), 1/3, np.float32)

    def run_capture(self, group, people=None, options=None):
        import cv2
        from mocap import face_capture, face_runtime, face_surface
        events = []
        readers = OpenReaders(cv2)
        with injected_mediapipe(), \
                mock.patch.object(face_runtime, 'setup', return_value=self.tmp/'runtime'), \
                mock.patch.object(face_surface, 'read_canonical', return_value=self.canonical), \
                mock.patch.object(face_surface, 'surface_binding', return_value=('smplx', *self.binding)), \
                mock.patch.object(cv2, 'VideoCapture', readers):
            result = face_capture.capture(group, set(people or ()), lambda kind, **values: events.append((kind, values)),
                                          options=options)
        return result, events, readers

    def expected_view(self, group, view, instances):
        """Stub detections through one view's projected search boxes."""
        from mocap.face_capture import face_square
        from mocap.face_data import manifest
        from mocap.face_surface import expression_offsets
        from mocap.face_tracks import read_projected
        info = manifest(group)
        _, _, tracks = capture_inputs(group)
        actors = sorted(tracks)
        geometry = np.zeros((len(actors), FRAMES, len(POINTS), 3), np.float32)
        values = np.zeros((len(actors), FRAMES, 52), np.float32)
        boxes = np.full((len(actors), FRAMES, 4), np.nan, np.float32)
        valid = np.zeros((len(actors), FRAMES), bool)
        for slot, actor in enumerate(actors):
            search, seen = read_projected(tracks[actor], info, view)
            for frame in range(FRAMES):
                if not seen[frame]:
                    continue
                left, top, side = face_square(search[frame], np)
                raw = np.asarray(LAYOUT, np.float32)*[side, side, side] + [left, top, 0]
                geometry[slot, frame] = raw[POINTS]
                scores = {name: stub_value(frame, instances[slot], j) for j, name in enumerate(MEDIAPIPE_CHANNELS)}
                scores['tongueOut'] = 0.
                values[slot, frame] = np.clip([scores[name] for name in CHANNELS], 0, 1)
                points = raw[:468, :2]
                boxes[slot, frame] = (*points.min(0), *points.max(0))
                valid[slot, frame] = True
        offsets = np.zeros((len(actors), FRAMES, len(POINTS), 2), np.float32)
        for slot in range(len(actors)):
            mask = valid[slot]
            best = np.argmin(values[slot, mask] @ neutral_weights())
            samples = geometry[slot, mask]
            offsets[slot, mask] = expression_offsets(samples, samples[best], self.canonical)
        return dict(geometry=geometry, values=values, face_boxes=boxes, valid=valid, offsets=offsets)

    def test_single_camera_capture_is_unchanged(self):
        group = build_scene(self.tmp, people=((1, -.6), (2, .6)))
        (count, cached), events, readers = self.run_capture(group)
        self.assertEqual((count, cached), (2, False))
        self.assertEqual(readers.paths, ['input.mp4'])
        expected = self.expected_view(group, None, [0, 1])
        with np.load(group/'face_capture.npz', allow_pickle=False) as archive:
            self.assertEqual(list(archive.files), ['identity', 'ids', 'channels', 'valid', 'values', 'offsets',
                                                   'indices', 'weights', 'binding_type', 'capture_options',
                                                   'face_boxes', 'views'])
            self.assertEqual(archive['capture_options'].tolist(), [])
            self.assertEqual(archive['ids'].tolist(), [1, 2])
            np.testing.assert_array_equal(archive['valid'], expected['valid'])
            self.assertTrue(archive['valid'].all())
            np.testing.assert_array_equal(archive['values'], expected['values'])
            np.testing.assert_array_equal(archive['face_boxes'], expected['face_boxes'][:, None])
            np.testing.assert_array_equal(archive['offsets'], expected['offsets'])
            self.assertEqual(archive['views'].tolist(), ['camA'])
            self.assertEqual(str(archive['identity']), legacy_fingerprint(group, *capture_inputs(group)))
        progress = [values['message'] for kind, values in events if kind == 'progress' and values.get('total')]
        self.assertEqual(set(progress), {'Tracking faces'})
        self.assertFalse(any('Use all cameras' in values.get('message', '') for _, values in events))
        archive = FaceArchive(group)
        self.assertIsNone(archive.view_weights)
        # A current archive is reused without tracking again.
        (count, cached), _, _ = self.run_capture(group)
        self.assertTrue(cached)

    def test_unresolved_views_fall_back_to_one_camera(self):
        group = build_scene(self.tmp)
        face_cameras.save(group, True)
        (group.parents[1]/'inference/gen/videos/camC.mp4').unlink()
        _, events, readers = self.run_capture(group)
        self.assertEqual(readers.paths, ['input.mp4'])
        self.assertTrue(any('camC' in values.get('message', '') and 'first camera only' in values['message']
                            for kind, values in events if kind == 'info'))
        self.assertIsNone(FaceArchive(group).view_weights)

    def test_all_cameras_capture(self):
        group = build_scene(self.tmp)
        face_cameras.save(group, True)
        (count, cached), events, readers = self.run_capture(group)
        self.assertEqual((count, cached), (1, False))
        # One clip open at a time; each view's landmarker closes before the next.
        self.assertEqual(readers.paths, ['camA.mp4', 'camB.mp4', 'camC.mp4'])
        self.assertEqual(readers.most, 1)
        self.assertEqual(FakeLandmarker.events, [('create', 0), ('close', 0), ('create', 1), ('close', 1),
                                                 ('create', 2), ('close', 2)])
        self.assertTrue(all(landmarker.calls == list(range(FRAMES)) for landmarker in FakeLandmarker.created))
        archive = FaceArchive(group)
        self.assertEqual(archive.views, ['camA', 'camB', 'camC'])
        self.assertEqual(archive.face_boxes.shape, (1, 3, FRAMES, 4))
        self.assertEqual(archive.view_valid.shape, (1, 3, FRAMES))
        self.assertEqual(archive.view_weights.dtype, np.float32)
        self.assertEqual(archive.fusion, 'all_cameras/1')
        self.assertEqual(archive.occlusion, ['none']*3)
        # camB looks at the back of the head: its detections are rejected.
        self.assertEqual(archive.view_valid[0].sum(axis=1).tolist(), [FRAMES, 0, FRAMES])
        self.assertFalse(archive.view_weights[0, 1].any())
        self.assertTrue(np.isnan(archive.face_boxes[0, 1]).all())
        self.assertTrue(archive.valid.all())
        np.testing.assert_allclose(archive.view_weights[0].sum(axis=0), 1., atol=1e-6)
        weights = archive.view_weights[0].astype(float)
        self.assertTrue((weights[0] > weights[2]).all() and (weights[2] > .2).all())
        # Fused values follow the per-view stub values and geometry.
        from mocap.face_tracks import camera_views
        resolved, _ = camera_views(group, json.loads((group/'project.json').read_text(encoding='utf-8')))
        per_view = [self.expected_view(group, view, [index]) for index, view in enumerate(resolved)]
        np.testing.assert_array_equal(archive.face_boxes[0, 0], per_view[0]['face_boxes'][0])
        np.testing.assert_array_equal(archive.face_boxes[0, 2], per_view[2]['face_boxes'][0])
        head = np.repeat(skeleton()[15][None], FRAMES, axis=0)
        rotations = np.broadcast_to(np.eye(3), (FRAMES, 3, 3))
        terms = [fusion.facing_terms(head, rotations, view.center) for view in resolved]
        self.assertEqual([float(t[0][0]) for t in terms][:2], [1., 0.])
        expected = fusion.fuse(np.stack([item['values'][0] for item in per_view]), weights,
                               np.stack([t[0] for t in terms]), np.stack([t[1] for t in terms]), CHANNELS)
        np.testing.assert_allclose(archive.values[0], expected, atol=2e-6)
        # A camera on the subject's left pulls left-side channels towards itself.
        a, c = per_view[0]['values'][0], per_view[2]['values'][0]
        for name in ('eyeBlinkLeft', 'mouthSmileLeft', 'browDownLeft'):
            j = channel(name)
            plain = weights[0]*a[:, j] + weights[2]*c[:, j]
            toward = np.sign(c[:, j] - a[:, j])
            self.assertTrue((toward*(archive.values[0, :, j] - plain) >= -1e-6).all())
            self.assertTrue((toward*(archive.values[0, :, j] - plain) > 1e-4).any())
        np.testing.assert_allclose(archive.values[0, :, channel('jawOpen')],
                                   weights[0]*a[:, channel('jawOpen')] + weights[2]*c[:, channel('jawOpen')], atol=2e-6)
        self.assertEqual(archive.values[0, :, channel('tongueOut')].tolist(), [0.]*FRAMES)
        progress = [values['message'] for kind, values in events if kind == 'progress' and values.get('total')]
        self.assertEqual(progress[0], 'Tracking faces · camera camA (1/3)')
        self.assertEqual(progress[-1], 'Tracking faces · camera camC (3/3)')
        totals = {values['total'] for kind, values in events if kind == 'progress' and values.get('total')}
        self.assertEqual(totals, {3*FRAMES})
        self.assertTrue(any('camB 0' in values.get('message', '') for kind, values in events if kind == 'info'))
        self.assertTrue(np.isfinite(archive.offsets).all())
        # The archive identity includes the views; turning the option off makes it stale.
        face_cameras.save(group, False)
        with self.assertRaises(ValueError):
            FaceArchive(group)

    def test_saved_masks_reject_an_occluded_view(self):
        import cv2
        from mocap.box_export import project_joints
        from mocap.face_data import manifest
        from mocap.face_tracks import camera_views
        from mocap.face_views import OCCLUDER_PAD, mask_identities
        group = build_scene(self.tmp, people=((1, 0.), (2, .45)))
        work = group.parents[1]/'inference/gen'
        views, _ = camera_views(group, manifest(group))
        _, _, tracks = capture_inputs(group)
        joints = {ident: np.repeat(skeleton(x)[None], FRAMES, axis=0) for ident, x in ((1, 0.), (2, .45))}
        hidden = range(4, 8)
        for view in views:
            matrices = np.broadcast_to(view.world_to_camera, (FRAMES, 4, 4))
            landmarks = np.zeros((FRAMES, 2, 20, 3), np.float32)
            rng = np.random.default_rng(3)
            face = self.expected_view(group, view, [0, 1])['face_boxes'][0]
            for ident in (1, 2):
                boxes, _ = project_joints(joints[ident], matrices, view.K)
                for frame in range(FRAMES):
                    x1, y1, x2, y2 = np.clip(boxes[frame], 0, [SIZE[0] - 1, SIZE[1] - 1]*2).astype(int)
                    mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
                    mask[y1:y2, x1:x2] = 255
                    if view.name == 'camC' and ident == 2 and frame in hidden:
                        f1, g1, f2, g2 = face[frame].astype(int)
                        mask[g1:g2 + 1, f1:f2 + 1] = 255  # Person 2 in front of person 1's face.
                        # The cheap prefilter must see the overlap for the mask to be read.
                        pad = OCCLUDER_PAD*(boxes[frame, 2:] - boxes[frame, :2])
                        self.assertTrue(boxes[frame, 0] - pad[0] < face[frame, 2])
                    path = work/'clean-masks/motion'/view.name/'masks'/f'mask_{frame:04d}_{ident:02d}.png'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imencode('.png', mask)[1].tofile(str(path))
                    landmarks[frame, ident - 1, :, 0] = rng.uniform(x1 + 2, x2 - 2, 20)
                    landmarks[frame, ident - 1, :, 1] = rng.uniform(y1 + 2, y2 - 2, 20)
            (work/'landmarks/motion').mkdir(parents=True, exist_ok=True)
            np.savez(work/'landmarks/motion'/(view.name + '.npz'), landmarks=landmarks,
                     visibilities=np.full((FRAMES, 2, 20), .9, np.float32))
        _, ids, problem = mask_identities(work, views[2], tracks, FRAMES)
        self.assertEqual((ids, problem), ({1: 1, 2: 2}, ''))
        face_cameras.save(group, True)
        self.run_capture(group)
        archive = FaceArchive(group)
        self.assertEqual(archive.occlusion, ['masks']*3)
        visible = [frame for frame in range(FRAMES) if frame not in hidden]
        self.assertFalse(archive.view_valid[0, 2, hidden].any())
        self.assertTrue(archive.view_valid[0, 2, visible].all())
        self.assertEqual(archive.view_weights[0, 0, hidden].tolist(), [1.]*len(hidden))
        self.assertTrue(archive.valid.all())
        self.assertTrue(np.isnan(archive.face_boxes[0, 2, hidden]).all())
        # Box export gives detected face boxes per camera from the same archive.
        from mocap.box_export import take_boxes
        _, rows, notes = take_boxes(group/'actors/person_0001/take_000')
        sources = {}
        for row in rows:
            sources.setdefault(row['camera'], []).append(row['face_source'])
        self.assertEqual(sources['camA'], ['detected']*FRAMES)
        self.assertEqual(sources['camB'], ['projected']*FRAMES)
        self.assertEqual(sources['camC'], ['projected' if frame in hidden else 'detected' for frame in range(FRAMES)])
        self.assertFalse([note for note in notes if 'Track Face' in note])

    def test_capture_options_apply_to_every_camera(self):
        from mocap import face_capture
        from mocap.face_data import saved_options
        group = build_scene(self.tmp)
        face_cameras.save(group, True)
        options = dict(sensitive_detection=True, jaw_from_lips=True, steady_blinks=False, expression_model=False)
        lips = mock.Mock(wraps=face_capture.lips_open)
        with mock.patch.object(face_capture, 'lips_open', lips):
            self.run_capture(group, options=options)
        # Sensitive Detection reaches the landmarkers of every view.
        self.assertEqual(len(FakeLandmarker.created), 3)
        for landmarker in FakeLandmarker.created:
            for key, value in face_capture.SENSITIVE.items():
                self.assertEqual(getattr(landmarker.options, key), value)
        # Jaw from Lips runs once per view, on that view's used detections only.
        self.assertEqual(lips.call_count, 3)
        self.assertEqual([int(call.args[2].sum()) for call in lips.call_args_list], [FRAMES, 0, FRAMES])
        archive = FaceArchive(group)
        with np.load(group/'face_capture.npz', allow_pickle=False) as saved:
            self.assertEqual(saved['capture_options'].tolist(), ['sensitive_detection', 'jaw_from_lips'])
            self.assertEqual(list(saved.files)[-6:], ['face_boxes', 'views', 'view_valid', 'view_weights',
                                                      'fusion', 'occlusion'])
        self.assertEqual(archive.options, dict(options))
        self.assertEqual(saved_options(group), dict(options))
        self.assertIn('{"options": ["sensitive_detection", "jaw_from_lips"]}', archive.identity)
        self.assertEqual(json.loads(archive.identity)[-1][0], 'all_cameras')
        # The same options reuse the capture; a different capture option tracks again.
        (count, cached), _, _ = self.run_capture(group, options=options)
        self.assertTrue(cached)
        (count, cached), _, _ = self.run_capture(group, options=dict(options, jaw_from_lips=False))
        self.assertFalse(cached)

    def test_missing_rotations_score_every_view_as_facing(self):
        group = build_scene(self.tmp, rotations=False)
        face_cameras.save(group, True)
        _, events, _ = self.run_capture(group)
        archive = FaceArchive(group)
        self.assertEqual(archive.view_valid[0].sum(axis=1).tolist(), [FRAMES]*3)
        self.assertTrue(any('head rotations are unavailable' in values.get('message', '')
                            for kind, values in events if kind == 'info'))


if __name__ == '__main__':
    unittest.main()
