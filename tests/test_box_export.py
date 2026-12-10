"""Bounding-box export from synthetic saved projects; no video, models or GPU."""
import csv
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mocap import box_export
from mocap.box_export import (Camera, MaskFolder, make_camera, mask_box, match_mask_id,
                              npz_array, plan, publish, release, take_boxes, write_files)
from mocap.face_data import CHANNELS, POINTS, FaceArchive, capture_inputs, fingerprint, write
from mocap.mamma_body import WORLD_ROTATION
from mocap.people_store import media_receipt


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def write_png(path, mask):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode('.png', mask)
    assert ok
    data.tofile(str(path))


def body_joints(frames, depth=4.):
    """SMPL-X-like 22 joints in camera coordinates (x right, y down)."""
    base = np.zeros((22, 3))
    base[:, 0] = np.linspace(-.2, .2, 22)
    base[:, 1] = np.linspace(-.5, .9, 22)
    base[0] = (0., 0., 0.)      # pelvis
    base[12] = (0., -.5, 0.)    # neck
    base[15] = (0., -.7, 0.)    # head
    base[:, 2] = depth
    return np.repeat(base[None], frames, axis=0)


def archive_arrays(ids, frames, views=None, boxes=None):
    count = len(ids)
    arrays = dict(ids=np.asarray(ids, np.int32), channels=np.asarray(CHANNELS),
                  valid=np.zeros((count, frames), bool),
                  values=np.zeros((count, frames, len(CHANNELS)), np.float32),
                  offsets=np.zeros((count, frames, len(POINTS), 2), np.float32),
                  indices=np.zeros((len(POINTS), 3), np.int32),
                  weights=np.zeros((len(POINTS), 3), np.float32), binding_type=np.asarray('test'))
    if views is not None:
        arrays.update(views=np.asarray(views), face_boxes=boxes)
    return arrays


def save_archive(root, **arrays):
    identity = fingerprint(root, *capture_inputs(root))
    write(root, identity=np.asarray(identity), **arrays)


class Workspace(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._dir.name).resolve()  # Expand Windows 8.3 names.

    def tearDown(self):
        self._dir.cleanup()


class GeometryTests(Workspace):
    def test_tight_mask_box_uses_exclusive_edges(self):
        mask = np.zeros((10, 12), np.uint8)
        self.assertIsNone(mask_box(mask))
        self.assertIsNone(mask_box(None))
        mask[2:5, 3:6] = 255
        mask[7, 11] = 1
        self.assertEqual(mask_box(mask), (3., 2., 12., 8.))

    def test_working_to_original_anisotropic_and_clipped(self):
        camera = make_camera('c', (1000, 500), (500, 400), 25)
        self.assertFalse(camera.rotated)
        self.assertEqual((camera.scale_x, camera.scale_y), (2., 1.25))
        self.assertEqual(camera.original_box((10, 20, 30.001, 40)), [20., 25., 60., 50.])
        self.assertEqual(camera.original_box((-10, -5, 600, 500)), [0., 0., 1000., 500.])
        self.assertIsNone(camera.original_box((510, 10, 600, 20)))
        self.assertIsNone(camera.original_box((np.nan, 0, 1, 1)))
        self.assertEqual(camera.source_frame(1.0), 25)
        self.assertEqual(camera.header(), dict(name='c', original_width=1000, original_height=500,
                                               original_fps=25., working_width=500, working_height=400,
                                               rotated=False))

    def test_rotated_source_uses_displayed_pixels(self):
        camera = make_camera('phone', (1920, 1080), (540, 960), 30, 90)
        self.assertTrue(camera.rotated)
        self.assertEqual((camera.original_width, camera.original_height), (1080, 1920))
        self.assertEqual(camera.original_box((10, 20, 100, 900)), [20., 40., 200., 1800.])
        self.assertEqual(camera.source_frame(10.), 89)  # Clamped to the last frame.
        square = make_camera('square', (1081, 1080), (1080, 1080))
        self.assertFalse(square.rotated)

    def test_gemx_padding_keeps_original_pixels(self):
        camera = make_camera('g', (1279, 719), (1280, 720), padded=True)
        self.assertEqual((camera.scale_x, camera.scale_y), (1., 1.))
        self.assertEqual(camera.original_box((1200, 700, 1280, 720)), [1200., 700., 1279., 719.])

    def test_face_square_matches_capture_crop(self):
        import cv2
        from mocap.face_capture import crop, face_square
        image = np.zeros((480, 640, 3), np.uint8)
        for box in ((100., 50., 180., 400.), (10.4, 3.3, 30.2, 70.9), (np.float32(300), np.float32(20),
                                                                      np.float32(500), np.float32(470))):
            _, placement = crop(image, box, cv2, np)
            left, top, side = face_square(box, np)
            self.assertEqual(placement, (left, top, side, side))

    def test_projected_joint_box_requires_front_points(self):
        joints = body_joints(2)
        joints[1, 3, 2] = -1.
        K = np.array([[500., 0, 320], [0, 500, 180], [0, 0, 1]])
        boxes, valid = box_export.project_joints(joints, np.broadcast_to(np.eye(4), (2, 4, 4)), K)
        self.assertEqual(valid.tolist(), [True, False])
        pixels = joints[0] @ K.T
        uv = pixels[:, :2]/pixels[:, 2:]
        self.assertTrue((boxes[0, :2] < uv.min(0)).all() and (boxes[0, 2:] > uv.max(0)).all())
        # The head radius exceeds the default joint radius above the head joint.
        self.assertAlmostEqual(boxes[0, 1], uv[15, 1] - .15*500/4)


class MappingTests(Workspace):
    def masks(self):
        size = (60, 40)
        people = {1: (2, 2, 18, 38), 2: (22, 2, 38, 38), 3: (42, 2, 58, 38)}
        stored = {}
        for frame in range(4):
            for ident, (x1, y1, x2, y2) in people.items():
                mask = np.zeros((size[1], size[0]), np.uint8)
                mask[y1:y2, x1:x2] = 255
                stored[frame, ident] = mask
        rng = np.random.default_rng(3)

        def landmarks(region):
            x1, y1, x2, y2 = people[region]
            return [(frame, np.column_stack((rng.uniform(x1, x2, 20), rng.uniform(y1, y2, 20))))
                    for frame in range(4)]
        read = lambda frame, ident: stored.get((frame, ident))
        ids = lambda frame: sorted(ident for index, ident in stored if index == frame)
        return size, landmarks, read, ids

    def test_hypothesis_raw_id_plus_one(self):
        size, landmarks, read, ids = self.masks()
        self.assertEqual(match_mask_id(1, landmarks(2), size, read, ids), 2)

    def test_shifted_and_permuted_ids_vote(self):
        size, landmarks, read, ids = self.masks()
        self.assertEqual(match_mask_id(0, landmarks(3), size, read, ids), 3)
        self.assertEqual(match_mask_id(2, landmarks(1), size, read, ids), 1)

    def test_ambiguous_or_sparse_mapping_is_rejected(self):
        size, landmarks, read, ids = self.masks()
        mixed = [(frame, np.vstack((a[::2], b[::2]))) for (frame, a), (_, b) in zip(landmarks(1), landmarks(3))]
        self.assertIsNone(match_mask_id(5, mixed, size, read, ids))
        sparse = [(0, landmarks(2)[0][1][:5])]
        self.assertIsNone(match_mask_id(1, sparse, size, read, ids))

    def test_mask_folder_and_unicode_paths(self):
        folder = self.tmp/'카메라 ü'/'masks'
        mask = np.zeros((8, 8), np.uint8)
        mask[1:3, 4:6] = 255
        write_png(folder/'mask_0012_03.png', mask)
        (folder/'notes.txt').write_text('x', encoding='utf-8')
        masks = MaskFolder(folder)
        self.assertEqual(masks.ids(12), [3])
        self.assertEqual(mask_box(masks.read(12, 3)), (4., 1., 6., 3.))
        self.assertIsNone(masks.read(12, 4))
        self.assertEqual(MaskFolder(self.tmp/'missing').names, {})

    def test_npz_members_are_mapped_or_loaded(self):
        values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        for save in (np.savez, np.savez_compressed):
            path = self.tmp/f'{save.__name__}.npz'
            save(path, landmarks=values)
            array = npz_array(path, 'landmarks')
            try:
                np.testing.assert_array_equal(array, values)
                self.assertEqual(isinstance(array, np.memmap), save is np.savez)
            finally:
                release(array)


class SingleVideoTests(Workspace):
    def scene(self, with_scores=True):
        root = self.tmp/'scene'
        root.mkdir()
        (root/'input.mp4').write_bytes(b'video')
        source = dict(path='C:/videos/My clip.mp4', width=1280, height=720, fps=25., frames=500)
        dump(root/'project.json', dict(start=2., end=4., fps=30, frames=60, width=640, height=360,
                                       source=source, pipeline=dict(model='exmr')))
        relative = 'people/g/person_0005/takes/000000010_000000016_scene_v1'
        take = root/relative
        take.mkdir(parents=True)
        dump(root/'people.json', dict(version=1, input=media_receipt(root), observations='people/g/observations.sqlite',
                                      people=[dict(id=2, observation_id=5, name='Person 2', color='#b5b5b5',
                                                   preview='people/g/person_0005',
                                                   takes=[dict(project=relative, first=10, end=16)])]))
        if with_scores:
            db = sqlite3.connect(root/'people/g/observations.sqlite')
            db.execute('CREATE TABLE observations(person INTEGER, frame INTEGER, x1 REAL,y1 REAL,x2 REAL,y2 REAL, score REAL, PRIMARY KEY(person,frame))')
            db.executemany('INSERT INTO observations VALUES(?,?,0,0,1,1,?)',
                           [(5, 10, .91), (5, 11, .82), (5, 13, .73), (5, 15, .64), (7, 10, .5)])
            db.commit()
            db.close()
        dump(take/'project.json', dict(start=2.+10/30, end=2.+16/30, fps=30, frames=6, width=640, height=360,
                                       source=source, people_root=os.path.relpath(root, take), person_id=2,
                                       person_frames=[10, 16], pipeline=dict(model='exmr')))
        boxes = np.array([[100, 50, 200, 300]]*6, np.float32) + np.arange(6, dtype=np.float32)[:, None]
        np.savez_compressed(take/'tracking.npz', boxes=boxes, observed=np.array([1, 1, 0, 1, 0, 1], bool),
                            K=np.eye(3, dtype=np.float32))
        return root, take

    def test_detected_interpolated_and_confidence(self):
        root, take = self.scene()
        header, rows, notes = take_boxes(take, 'Hero')
        rows = list(rows)
        self.assertEqual(header['person_id'], 2)
        self.assertEqual(header['person_name'], 'Hero')
        self.assertEqual(header['model'], 'exmr')
        self.assertEqual(header['timeline'], dict(fps=30., trim_start_s=2., trim_end_s=4., frames=60,
                                                  take_first_frame=10, take_end_frame=16))
        self.assertEqual(header['cameras'][0]['name'], 'My clip')
        self.assertEqual([r['source'] for r in rows], ['detected', 'detected', 'interpolated',
                                                       'detected', 'interpolated', 'detected'])
        self.assertEqual([r['confidence'] for r in rows], [.91, .82, None, .73, None, .64])
        self.assertEqual([r['frame'] for r in rows], list(range(10, 16)))
        self.assertEqual([r['take_frame'] for r in rows], list(range(6)))
        self.assertTrue(all(r['person_id'] == 2 for r in rows))
        self.assertEqual(rows[1]['body_box'], [202., 102., 402., 602.])
        self.assertAlmostEqual(rows[1]['time_s'], 2.+11/30, places=6)
        self.assertEqual(rows[1]['source_frame'], round((2.+11/30)*25))
        self.assertEqual({r['face_source'] for r in rows}, {'projected'})
        self.assertTrue(any('estimated' in note for note in notes))

    def test_confidence_is_null_without_observations(self):
        _, take = self.scene(with_scores=False)
        _, rows, _ = take_boxes(take)
        self.assertEqual({r['confidence'] for r in rows}, {None})


class LegacyAndGemxTests(Workspace):
    def legacy(self, archive=None):
        project = self.tmp/'legacy'
        project.mkdir()
        (project/'input.mp4').write_bytes(b'video')
        dump(project/'project.json', dict(start=0., end=4/30, fps=30, frames=4, width=540, height=960,
                                          source=dict(path='C:/v/phone.mov', width=1920, height=1080, fps=30.),
                                          pipeline=dict(model='gvhmr')))
        boxes = np.array([[10, 20, 100, 900], [np.nan]*4, [10, 20, 100, 900], [10, 20, 100, 900]], np.float32)
        np.savez_compressed(project/'tracking.npz', boxes=boxes, observed=np.array([1, 0, 0, 1], bool),
                            K=np.eye(3, dtype=np.float32))
        if archive == 'new':
            faces = np.full((1, 1, 4, 4), np.nan, np.float32)
            faces[0, 0, 0] = (40, 60, 80, 110)
            arrays = archive_arrays([1], 4, ['phone'], faces)
            arrays['valid'][0, [0, 2]] = True  # Frame 2 is valid but has no saved extent.
            save_archive(project, **arrays)
        elif archive == 'old':
            arrays = archive_arrays([1], 4)
            arrays['valid'][0] = True
            save_archive(project, **arrays)
        return project

    def test_legacy_rotated_project_person_one(self):
        project = self.legacy()
        header, rows, _ = take_boxes(project)
        rows = list(rows)
        self.assertEqual(header['person_id'], 1)
        self.assertTrue(header['cameras'][0]['rotated'])
        self.assertEqual((header['cameras'][0]['original_width'], header['cameras'][0]['original_height']),
                         (1080, 1920))
        self.assertEqual([r['take_frame'] for r in rows], [0, 2, 3])  # NaN box: no record.
        self.assertEqual([r['source'] for r in rows], ['detected', 'interpolated', 'detected'])
        self.assertEqual(rows[0]['body_box'], [20., 40., 200., 1800.])
        self.assertEqual(rows[0]['frame'], 0)

    def test_detected_face_from_archive_and_projected_fallback(self):
        project = self.legacy('new')
        archive = FaceArchive(project)
        self.assertEqual(archive.views, ['phone'])
        _, rows, notes = take_boxes(project)
        rows = list(rows)
        self.assertEqual(rows[0]['face_source'], 'detected')
        self.assertEqual(rows[0]['face_box'], [80., 120., 160., 220.])
        self.assertEqual([r['face_source'] for r in rows[1:]], ['projected', 'projected'])
        self.assertFalse(notes)

    def test_old_archive_without_boxes_still_loads(self):
        project = self.legacy('old')
        archive = FaceArchive(project)
        self.assertIsNone(archive.face_boxes)
        self.assertIsNone(archive.views)
        self.assertEqual(archive.resolve(project, 1), (0, 1, 1))
        _, rows, _ = take_boxes(project)
        self.assertEqual({r['face_source'] for r in rows}, {'projected'})

    def test_invalid_face_box_shape_is_rejected(self):
        project = self.legacy()
        save_archive(project, **archive_arrays([1], 4, ['phone'], np.zeros((1, 2, 4, 4), np.float32)))
        with self.assertRaises(ValueError):
            FaceArchive(project)
        _, rows, _ = take_boxes(project)  # Box export falls back to estimates.
        self.assertEqual({r['face_source'] for r in rows}, {'projected'})

    def test_gemx_primary_boxes(self):
        project = self.tmp/'gemx'
        project.mkdir()
        dump(project/'project.json', dict(start=1., end=1.1, fps=30, frames=3, width=1280, height=720,
                                          source=dict(path='C:/v/take.mp4', width=1279, height=719, fps=60.),
                                          pipeline=dict(model='gemx')))
        np.savez_compressed(project/'gemx_face_boxes.npz',
                            boxes=np.array([[1200, 600, 1280, 720]]*3, np.float32),
                            observed=np.array([1, 0, 1], bool))
        header, rows, _ = take_boxes(project)
        rows = list(rows)
        self.assertEqual(header['model'], 'gemx')
        self.assertEqual([r['source'] for r in rows], ['detected', 'interpolated', 'detected'])
        self.assertEqual(rows[0]['body_box'], [1200., 600., 1279., 719.])
        self.assertEqual(rows[2]['source_frame'], round((1.+2/30)*60))
        self.assertIsNone(rows[0]['confidence'])


class MammaTests(Workspace):
    first, frames, total = 2, 6, 10

    def build(self, masks=True):
        ws = self.tmp/'워크 ü'
        work = ws/'mamma/inference/gen'
        group = ws/'mamma/results/gen'
        take = group/'actors/person_0001/take_000'
        cameras = dict(camA=dict(size=[640, 360], original=[1280, 720], f=500., fps=25.),
                       camB=dict(size=[320, 240], original=[1440, 1080], f=250., fps=60.),
                       camC=dict(size=[320, 180], original=[1920, 1080], f=250., fps=30.))
        dump(ws/'project.json', dict(workspace_version=2, mamma_inputs=[
            dict(id=name, path=f'C:/missing/{name}.mp4',
                 metadata=dict(width=c['original'][0], height=c['original'][1], fps=c['fps'], frames=1000))
            for name, c in cameras.items()]))
        dump(work/'inputs.json', [dict(id=name, path=f'C:/stale/{name}.mp4', size=c['size'],
                                       original_size=c['original']) for name, c in cameras.items()])
        # MAMMA's Z-up extrinsics for an identity camera in the app's Y-up world.
        ext = np.column_stack((WORLD_ROTATION, np.zeros(3))).tolist()
        dump(work/'camera-world.json', {name: dict(intrinsic_matrix=[[c['f'], 0, c['size'][0]/2],
                                                                     [0, c['f'], c['size'][1]/2], [0, 0, 1]],
                                                   extrinsics_matrix=ext, image_size=c['size'],
                                                   distortion_coeffs=[0.]*4)
                                        for name, c in cameras.items()})
        dump(group/'project.json', dict(start=1., end=1.+self.total/30, fps=30, frames=self.total,
                                        width=640, height=360, pipeline=dict(model='mamma'),
                                        source=dict(id='camA', path='C:/missing/camA.mp4', width=1280,
                                                    height=720, fps=25.),
                                        mamma_work='../../inference/gen', workspace_root='../../..'))
        dump(take/'project.json', dict(start=1.+self.first/30, end=1.+(self.first+self.frames)/30, fps=30,
                                       frames=self.frames, width=640, height=360, pipeline=dict(model='mamma'),
                                       people_root='../../..', person_id=1,
                                       person_frames=[self.first, self.first+self.frames],
                                       source=dict(id='camA', path='C:/missing/camA.mp4')))
        dump(take/'mamma_source.json', dict(version=1, native=dict(
            raw_source='mamma/inference/gen/fit/motion/smplx_params_body_id-1.npz',
            range=[self.first, self.first+self.frames])))
        np.savez_compressed(take/'initial_joints.npz', joints=body_joints(self.frames))
        rng = np.random.default_rng(7)
        regions = dict(camA={2: (290, 90, 350, 300), 1: (20, 20, 80, 200), 3: (500, 20, 600, 300)},
                       camB={3: (140, 60, 180, 210), 2: (10, 10, 60, 100)})
        for name, c in cameras.items():
            w, h = c['size']
            landmarks = np.zeros((self.total, 3, 512, 3), np.float32)
            visibility = np.zeros((self.total, 3, 512), np.float32)
            own = {'camA': 2, 'camB': 3}.get(name)
            for frame in range(self.total):
                for ident, (x1, y1, x2, y2) in regions.get(name, {}).items():
                    visible_b = name != 'camB' or frame in (2, 3, 4)
                    if ident == own and not visible_b:
                        continue
                    if masks and not (name == 'camA' and ident == own and frame == 5):
                        mask = np.zeros((h, w), np.uint8)
                        mask[y1:y2, x1:x2] = 255
                        write_png(work/'clean-masks/motion'/name/'masks'/f'mask_{frame:04d}_{ident:02d}.png', mask)
                    if ident == own and self.first <= frame < self.first+self.frames:
                        landmarks[frame, 1, :, 0] = rng.uniform(x1+2, x2-2, 512)
                        landmarks[frame, 1, :, 1] = rng.uniform(y1+2, y2-2, 512)
                        visibility[frame, 1] = .9 if name == 'camA' else .8
            (work/'landmarks/motion').mkdir(parents=True, exist_ok=True)
            np.savez(work/'landmarks/motion'/f'{name}.npz', landmarks=landmarks, visibilities=visibility)
        return take

    def test_masks_projection_and_invisible_cameras(self):
        take = self.build()
        header, rows, notes = take_boxes(take, 'Person 1')
        rows = list(rows)
        self.assertEqual([c['name'] for c in header['cameras']], ['camA', 'camB', 'camC'])
        self.assertEqual([c['working_width'] for c in header['cameras']], [640, 320, 320])
        self.assertEqual(header['timeline']['take_first_frame'], 2)
        cam_a = [r for r in rows if r['camera'] == 'camA']
        cam_b = [r for r in rows if r['camera'] == 'camB']
        self.assertFalse([r for r in rows if r['camera'] == 'camC'])
        self.assertEqual([r['frame'] for r in cam_a], [2, 3, 4, 5, 6, 7])
        self.assertEqual([r['source'] for r in cam_a], ['mask']*3 + ['projected'] + ['mask']*2)
        self.assertEqual(cam_a[0]['body_box'], [580., 180., 700., 600.])
        self.assertAlmostEqual(cam_a[0]['confidence'], .9, places=4)
        self.assertEqual(cam_a[0]['source_frame'], round((1.+2/30)*25))
        # camB's person uses mask file 3, not raw_id + 1 = 2.
        self.assertEqual([r['frame'] for r in cam_b], [2, 3, 4])
        self.assertEqual({r['source'] for r in cam_b}, {'mask'})
        self.assertEqual(cam_b[0]['body_box'], [630., 270., 810., 945.])
        self.assertEqual(cam_b[0]['source_frame'], round((1.+2/30)*60))
        projected = cam_a[3]['body_box']
        self.assertTrue(projected[0] < 640 < projected[2] and projected[1] < 2*(180-.7*125) < projected[3])
        self.assertEqual({r['face_source'] for r in rows}, {'projected'})
        self.assertTrue(all(r['face_box'] is not None for r in rows))
        self.assertEqual([r['camera'] for r in rows[:2]], ['camA', 'camB'])
        self.assertTrue(any('camC' in note for note in notes))

    def test_missing_masks_fall_back_to_projection(self):
        take = self.build(masks=False)
        _, rows, notes = take_boxes(take)
        rows = list(rows)
        self.assertEqual({r['source'] for r in rows}, {'projected'})
        self.assertEqual(sorted({(r['camera'], r['frame']) for r in rows if r['camera'] == 'camB'}),
                         [('camB', 2), ('camB', 3), ('camB', 4)])
        self.assertTrue(any('no saved masks' in note for note in notes))

    def test_camera_without_landmarks_is_skipped(self):
        take = self.build()
        work = take.parents[4]/'inference/gen'
        (work/'landmarks/motion/camB.npz').unlink()
        (work/'landmarks/motion/camC.npz').write_bytes(b'damaged')
        _, rows, notes = take_boxes(take)
        rows = list(rows)
        self.assertEqual({r['camera'] for r in rows}, {'camA'})
        self.assertEqual(len(rows), 6)
        self.assertTrue(any(note.startswith('camB: no saved landmarks') for note in notes))
        self.assertTrue(any(note.startswith('camC:') and 'no boxes' in note for note in notes))

    def test_detected_face_on_primary_camera(self):
        take = self.build()
        group = take.parents[2]
        (group/'input.mp4').write_bytes(b'video')
        dump(group/'people.json', dict(version=1, input=media_receipt(group), people=[
            dict(id=1, name='Person 1', color='#b5b5b5', preview='actors/person_0001/take_000',
                 takes=[dict(project='actors/person_0001/take_000', first=2, end=8)])]))
        from mocap.scene_camera import VERSION, camera_sources
        dump(take/'scene_camera.json', dict(version=VERSION, sources=camera_sources(take), model=[0, 0],
                                            world_to_camera=np.eye(4).tolist(),
                                            K=[[500, 0, 320], [0, 500, 180], [0, 0, 1]], source_model='mamma'))
        faces = np.full((1, 1, self.total, 4), np.nan, np.float32)
        faces[0, 0, 3] = (300, 70, 340, 120)
        arrays = archive_arrays([1], self.total, ['camA'], faces)
        arrays['valid'][0, 3] = True
        save_archive(group, **arrays)
        _, rows, _ = take_boxes(take)
        detected = [(r['camera'], r['frame'], r['face_box']) for r in rows if r['face_source'] == 'detected']
        self.assertEqual(detected, [('camA', 3, [600., 140., 680., 240.])])


class PromptHmrTests(Workspace):
    def test_projected_body_and_face(self):
        from mocap.paths import MODELS
        from mocap.scene_camera import VERSION, camera_sources, stamp
        group = self.tmp/'phmr'
        take = group/'actors/person_0001/take_000'
        source = dict(path='C:/v/clip.mp4', width=1280, height=720, fps=30.)
        dump(group/'project.json', dict(start=0., end=1., fps=30, frames=30, width=640, height=360,
                                        source=source, pipeline=dict(model='prompthmr')))
        dump(take/'project.json', dict(start=.1, end=.2, fps=30, frames=3, width=640, height=360, source=source,
                                       people_root='../../..', person_id=1, person_frames=[3, 6],
                                       pipeline=dict(model='prompthmr')))
        dump(take/'prompthmr_source.json', dict(version=1))
        np.savez_compressed(take/'initial_joints.npz', joints=body_joints(3))
        model = MODELS/'body_models/smplx/SMPLX_NEUTRAL.npz'
        dump(take/'scene_camera.json', dict(version=VERSION, sources=camera_sources(take),
                                            model=stamp(model) if model.exists() else [0, 0],
                                            world_to_camera=np.eye(4).tolist(),
                                            K=[[500, 0, 320], [0, 500, 180], [0, 0, 1]], source_model='prompthmr'))
        header, rows, _ = take_boxes(take)
        rows = list(rows)
        self.assertEqual(header['cameras'][0]['name'], 'clip')
        self.assertEqual([r['frame'] for r in rows], [3, 4, 5])
        self.assertEqual({r['source'] for r in rows}, {'projected'})
        self.assertEqual({r['face_source'] for r in rows}, {'projected'})
        face = rows[0]['face_box']
        self.assertTrue(face[0] < 640 < face[2] and face[1] < 2*(180-.7*125) < face[3])


class FileTests(Workspace):
    def sample(self):
        header = dict(format='rgbmocap_boxes', version=1, person_id=1, person_name='Ünïcode',
                      cameras=[Camera('c', 10, 10, None, 10, 10, False, 1., 1.).header()])
        records = [dict(frame=3, take_frame=0, source_frame=None, time_s=.1, camera='c', person_id=1,
                        body_box=[1., 2., 3.5, 4.], source='detected', confidence=None,
                        face_box=None, face_source=None),
                   dict(frame=4, take_frame=1, source_frame=7, time_s=.133333, camera='c', person_id=1,
                        body_box=[1., 2., 3., 4.], source='mask', confidence=.5,
                        face_box=[1., 1., 2., 2.], face_source='projected')]
        return header, records

    def test_json_and_csv_contents(self):
        header, records = self.sample()
        written, count = write_files(self.tmp, 'Motion_boxes', header, iter(records), ('.json', '.csv'))
        self.assertEqual([p.name for p in written], ['Motion_boxes.json', 'Motion_boxes.csv'])
        self.assertEqual(count, 2)
        document = json.loads(written[0].read_text(encoding='utf-8'))
        self.assertEqual(document['person_name'], 'Ünïcode')
        self.assertEqual(document['records'], records)
        with written[1].open(encoding='utf-8', newline='') as stream:
            table = list(csv.reader(stream))
        self.assertEqual(tuple(table[0]), box_export.CSV_COLUMNS)
        self.assertEqual(table[1], ['3', '0', '', '0.100000', 'c', '1', '1.00', '2.00', '3.50', '4.00',
                                    'detected', '', '', '', '', '', ''])
        self.assertEqual(table[2][-6:], ['0.5000', '1.00', '1.00', '2.00', '2.00', 'projected'])
        self.assertFalse(list(self.tmp.glob('.*.partial')))

    def test_empty_records_and_name_collisions(self):
        header, records = self.sample()
        (self.tmp/'Motion_boxes.json').write_text('keep', encoding='utf-8')
        (self.tmp/'Motion_boxes_2.csv').write_text('keep', encoding='utf-8')
        written, _ = write_files(self.tmp, 'Motion_boxes', header, iter(records), ('.json', '.csv'))
        self.assertEqual([p.name for p in written], ['Motion_boxes_3.json', 'Motion_boxes_3.csv'])
        self.assertEqual((self.tmp/'Motion_boxes.json').read_text(encoding='utf-8'), 'keep')
        written, count = write_files(self.tmp, 'Other_boxes', header, iter(()), ('.json',))
        self.assertEqual(count, 0)
        self.assertEqual(json.loads(written[0].read_text(encoding='utf-8'))['records'], [])

    def test_failed_records_leave_no_files(self):
        header, records = self.sample()
        records[1]['confidence'] = float('nan')
        with self.assertRaises(ValueError):
            write_files(self.tmp, 'Motion_boxes', header, iter(records), ('.json', '.csv'))
        self.assertFalse(list(self.tmp.iterdir()))


class PlanTests(Workspace):
    def takes(self):
        root = self.tmp/'scene'
        (root/'a').mkdir(parents=True)
        (root/'input.mp4').write_bytes(b'video')
        projects = []
        for name, start in (('t1', 3.), ('t2', 1.)):
            project = root/'a'/name
            dump(project/'project.json', dict(start=start))
            projects.append(project)
        dump(root/'people.json', dict(version=1, input=media_receipt(root), people=[
            dict(id=1, name='Ana', color='#b5b5b5', preview='a/t1',
                 takes=[dict(project='a/t1', first=0, end=4), dict(project='a/t2', first=5, end=9)])]))
        return root, projects

    def request(self, value):
        path = self.tmp/('request-' + str(len(list(self.tmp.glob('request-*')))) + '.json')
        dump(path, value)
        return path

    def test_three_payload_shapes(self):
        root, (first, second) = self.takes()
        rows = [dict(project=str(first), target='a.fbx', export_boxes=True, boxes_format='json_csv'),
                dict(project=str(second), target='b.fbx')]
        planned = plan(self.request(rows), 'save_fbx')
        self.assertEqual([(row['target'], suffix) for row, suffix in planned], [('a.fbx', '_boxes')])
        combined = dict(target='x.blend', takes=[dict(project=str(first), target='x.blend', export_boxes=True),
                                                 dict(project=str(second), target='x.blend', export_boxes=True)])
        planned = plan(self.request(combined), 'save_blend')
        self.assertEqual([(Path(row['project']).name, suffix) for row, suffix in planned],
                         [('t2', '_boxes_01'), ('t1', '_boxes_02')])
        single = dict(target='x.blend', takes=combined['takes'][:1])
        self.assertEqual(plan(self.request(single), 'save_blend')[0][1], '_boxes')
        spec = dict(root=str(root), people=[1], takes=['a/t1', 'a/t2'], target='s.blend',
                    export_boxes=True, boxes_format='json')
        planned = plan(self.request(spec), 'save_blend_scene')
        self.assertEqual([(row['rig_name'], Path(row['project']).name, row['boxes_format'], suffix)
                          for row, suffix in planned],
                         [('Ana', 't1', 'json', '_boxes_01'), ('Ana', 't2', 'json', '_boxes_02')])

    def test_unchecked_requests_plan_nothing(self):
        root, (first, second) = self.takes()
        self.assertEqual(plan(self.request([dict(project=str(first), target='a.fbx', export_face=True)]),
                              'save_fbx'), [])
        self.assertEqual(plan(self.request(dict(target='x', takes=[dict(project=str(first))])), 'save_blend'), [])
        self.assertEqual(plan(self.request(dict(root=str(root), people=[1], target='s.blend')),
                              'save_blend_scene'), [])

    def test_publish_writes_beside_target_and_reports_failures(self):
        project = LegacyAndGemxTests.legacy(self)
        target = self.tmp/'out'/'Motion.bvh'
        target.parent.mkdir()
        target.write_text('bvh', encoding='utf-8')
        messages = []
        rows = [(dict(project=str(project), target=str(target), rig_name='P', boxes_format='json_csv'), '_boxes'),
                (dict(project=str(self.tmp/'missing'), target=str(target), rig_name='Q'), '_boxes'),
                (dict(project=str(project), target=str(self.tmp/'out'/'absent.bvh')), '_boxes')]
        publish(rows, lambda kind, **values: messages.append((kind, values['message'])))
        self.assertTrue((target.parent/'Motion_boxes.json').is_file())
        self.assertTrue((target.parent/'Motion_boxes.csv').is_file())
        self.assertEqual(sorted(p.name for p in target.parent.iterdir()),
                         ['Motion.bvh', 'Motion_boxes.csv', 'Motion_boxes.json'])
        self.assertTrue(any(kind == 'info' and 'Exported boxes (3 records)' in text for kind, text in messages))
        self.assertTrue(any(text.startswith('Box export for Q:') for _, text in messages))


class WorkerTests(Workspace):
    """The export workers keep motion results independent of box files."""

    def run_worker(self, module, stage, request, writer):
        import sys
        from unittest import mock
        events = []
        argv = ['worker', stage, '--project', str(self.tmp), '--output', str(request)]
        with mock.patch.dict(os.environ), mock.patch.object(sys, 'argv', argv), \
                mock.patch(writer, side_effect=lambda path, emit: (Path(self.target).write_text('m', encoding='utf-8'), 1)[1]):
            code = module.main(lambda kind, **values: events.append((kind, values)))
        return code, events

    def test_source_worker_with_and_without_boxes(self):
        from mocap import source_export_worker
        project = LegacyAndGemxTests.legacy(self)
        self.target = self.tmp/'out.bvh'
        row = dict(project=str(project), kind='initial', target=str(self.target), rig_name='P')
        for checked in (False, True):
            request = self.tmp/f'request-{checked}.json'
            dump(request, [dict(row, export_boxes=True, boxes_format='json') if checked else row])
            code, events = self.run_worker(source_export_worker, 'copy_bvh', request, 'mocap.export_copy.run')
            self.assertEqual(code, 0)
            self.assertEqual(events[-1][0], 'complete')
            self.assertEqual((self.tmp/'out_boxes.json').is_file(), checked)
            self.assertEqual(any('box' in str(values.get('message', '')).lower() for _, values in events), checked)

    def test_box_failures_do_not_fail_motion_export(self):
        from mocap import blend_export_worker, source_export_worker
        self.target = self.tmp/'out.fbx'
        request = self.tmp/'request.json'
        dump(request, [dict(project=str(self.tmp/'missing'), kind='initial', target=str(self.target),
                            export_boxes=True)])
        code, events = self.run_worker(source_export_worker, 'save_fbx', request, 'mocap.fbx_export.run')
        self.assertEqual((code, events[-1][0]), (0, 'complete'))
        self.assertTrue(any('Box export for' in values.get('message', '') for kind, values in events if kind == 'info'))
        self.target = self.tmp/'bundle'/'out.blend'
        self.target.parent.mkdir()
        request = self.tmp/'scene.json'
        dump(request, dict(root=str(self.tmp/'missing'), people=[1], target=str(self.target), export_boxes=True))
        code, events = self.run_worker(blend_export_worker, 'save_blend_scene', request, 'mocap.blend_multicam_export.run')
        self.assertEqual((code, events[-1][0]), (0, 'complete'))
        self.assertTrue(any('Box export skipped' in values.get('message', '') for _, values in events))



class UnsupportedTakeTests(Workspace):
    def test_first_person_takes_are_skipped_with_a_message(self):
        project = self.tmp/'vidi'
        project.mkdir()
        (project/'input.mp4').write_bytes(b'video')
        dump(project/'project.json', dict(start=0., end=.1, fps=30, frames=3, width=64, height=48,
                                          source=dict(path='C:/v/wearer.mp4'), pipeline=dict(model='vidihand2')))
        target = self.tmp/'out.fbx'
        target.write_text('fbx', encoding='utf-8')
        events = []
        publish([(dict(project=str(project), target=str(target), rig_name='Wearer'), '_boxes')],
                lambda kind, **values: events.append((kind, values)))
        self.assertEqual(len(events), 1)
        kind, values = events[0]
        self.assertEqual(kind, 'info')
        self.assertTrue(values['message'].startswith('Box export skipped: ViDiHand2'))
        self.assertEqual(values['box_error'], values['message'])
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ['out.fbx', 'vidi'])

    def test_outputs_and_failures_are_reported_for_the_cli(self):
        project = LegacyAndGemxTests.legacy(self)
        target = self.tmp/'Motion.bvh'
        target.write_text('bvh', encoding='utf-8')
        events = []
        publish([(dict(project=str(project), target=str(target), boxes_format='json_csv'), '_boxes'),
                 (dict(project=str(project), target=str(self.tmp/'absent.bvh'), rig_name='Q'), '_boxes')],
                lambda kind, **values: events.append(values))
        outputs = [path for values in events for path in values.get('box_outputs', ())]
        self.assertEqual([Path(path).name for path in outputs], ['Motion_boxes.json', 'Motion_boxes.csv'])
        errors = [values['box_error'] for values in events if 'box_error' in values]
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0].startswith('Box export for Q: the exported motion file is missing'))


class CliBoxTests(Workspace):
    def run_export(self, extra, events):
        from types import SimpleNamespace
        from unittest import mock
        from mocap import cli_workflows
        from mocap.cli import parser
        root = self.tmp/'project'
        root.mkdir()
        take = root/'take'
        args = parser().parse_args(['export', str(take), '--output', str(self.tmp/'out'/'Motion.fbx'), *extra])
        requests = []

        def worker(stage, arguments, env, report):
            requests.append((stage, json.loads(Path(arguments[arguments.index('--output') + 1]).read_text(encoding='utf-8'))))
            return events
        with mock.patch.object(cli_workflows, 'select_takes', return_value=(root, None, [('take', take, dict(id=1, name='Ana'))])),                 mock.patch.object(cli_workflows, 'selected_kind', return_value='initial'),                 mock.patch.object(cli_workflows, 'selected_export', return_value=take/'initial.fbx'),                 mock.patch.object(cli_workflows, 'environment', return_value={}),                 mock.patch.object(cli_workflows, 'run_worker', side_effect=worker):
            result = cli_workflows.export(args, lambda line: None)
        return result, requests

    def test_parser(self):
        from mocap.cli import parser
        base = ['export', 'project', '--output', 'motion.fbx']
        self.assertIsNone(parser().parse_args(base).boxes)
        self.assertEqual(parser().parse_args(base + ['--boxes', 'json_csv']).boxes, 'json_csv')

    def test_export_requests_and_reports_boxes(self):
        written = str(self.tmp/'out'/'Motion_boxes.json')
        result, requests = self.run_export(['--boxes', 'json'], [dict(type='info', box_outputs=[written])])
        (stage, rows), = requests
        self.assertEqual(stage, 'save_fbx')
        self.assertEqual((rows[0]['export_boxes'], rows[0]['boxes_format']), (True, 'json'))
        self.assertEqual(result['box_outputs'], [written])
        self.assertNotIn('failed', result)

    def test_export_without_boxes_is_unchanged(self):
        result, requests = self.run_export([], [])
        self.assertFalse({'export_boxes', 'boxes_format'} & set(requests[0][1][0]))
        self.assertNotIn('box_outputs', result)

    def test_box_failure_is_reported(self):
        result, _ = self.run_export(['--boxes', 'json_csv'], [dict(type='info', box_error='Box export skipped: x')])
        self.assertEqual((result['failed'], result['box_errors'], result['box_outputs']),
                         (True, ['Box export skipped: x'], []))

    def test_missing_box_files_are_reported(self):
        result, _ = self.run_export(['--boxes', 'json'], [])
        self.assertEqual((result['failed'], result['box_errors']), (True, ['Box export did not publish any files.']))


if __name__ == '__main__':
    unittest.main()
