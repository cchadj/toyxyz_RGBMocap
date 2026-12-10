"""Write per-frame body and face bounding boxes beside exported motion.

Only saved project data are read: person tracking boxes, GEM-X boxes, MAMMA
masks/landmarks/calibration, saved joints and cameras, and Track Face archives.
No detection runs, no video is decoded and no project file is written. Boxes
describe the source take, independently of export placement or leading poses.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sqlite3
import zipfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

FORMAT = 'rgbmocap_boxes'
VERSION = 1
BOX_FORMAT = 'xyxy_original_pixels'
FORMATS = {'json': ('.json',), 'json_csv': ('.json', '.csv')}
CSV_COLUMNS = ('frame', 'take_frame', 'source_frame', 'time_s', 'camera', 'person_id',
               'body_x_min', 'body_y_min', 'body_x_max', 'body_y_max', 'source', 'confidence',
               'face_x_min', 'face_y_min', 'face_x_max', 'face_y_max', 'face_source')
# mamma_publish treats a person as seen in a camera above this visibility.
SEEN = .01
# Landmarks counted when matching MAMMA mask files to a fitted person.
VISIBLE = .5
MAPPING_FRAMES = 12
MAPPING_MIN_LANDMARKS = 8
MAPPING_MIN_POINTS = 30
HYPOTHESIS_SHARE = .7
VOTE_SHARE = .5
VOTE_MARGIN = 2.
MIN_DEPTH = .05
# Body-surface radius in metres around each projected SMPL-X body joint. The
# head joint lies below the top of the skull and the 22 joints end at the wrists.
JOINT_RADIUS = np.full(22, .10)
JOINT_RADIUS[15] = .15
JOINT_RADIUS[[20, 21]] = .15
MASK_NAME = re.compile(r'mask_(\d+)_(\d+)\.png', re.IGNORECASE)
RAW_SOURCE = re.compile(r'smplx_params_body_id-(\d+)\.npz$')


def read_json(path, limit=8*1024**2):
    path = Path(path)
    if path.stat().st_size > limit:
        raise ValueError(f'{path.name} exceeds its size limit.')
    return json.loads(path.read_text(encoding='utf-8'))


def finite_number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


# Coordinates ---------------------------------------------------------------

def transposed(original, working):
    """Whether rotation metadata turned the coded frame into the working frame."""
    (ow, oh), (ww, wh) = original, working
    if (ow - oh)*(ww - wh) >= 0:  # Same orientation, or a square frame.
        return False
    direct = abs(math.log(ow/oh) - math.log(ww/wh))
    swapped = abs(math.log(oh/ow) - math.log(ww/wh))
    return swapped < direct


@dataclass
class Camera:
    name: str
    original_width: int
    original_height: int
    original_fps: float | None
    working_width: int
    working_height: int
    rotated: bool
    scale_x: float
    scale_y: float
    original_frames: int | None = None
    time_shift: float = 0.

    def header(self):
        return dict(name=self.name, original_width=self.original_width,
                    original_height=self.original_height, original_fps=self.original_fps,
                    working_width=self.working_width, working_height=self.working_height,
                    rotated=self.rotated)

    def original_box(self, box):
        """A working-pixel box in clipped original pixels, or None when empty."""
        if box is None:
            return None
        x1, y1, x2, y2 = (float(v) for v in box)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        w, h = self.original_width, self.original_height
        result = [round(min(max(x1*self.scale_x, 0.), w), 2), round(min(max(y1*self.scale_y, 0.), h), 2),
                  round(min(max(x2*self.scale_x, 0.), w), 2), round(min(max(y2*self.scale_y, 0.), h), 2)]
        if result[2] <= result[0] or result[3] <= result[1]:
            return None
        return result

    def source_frame(self, time_s):
        if self.original_fps is None:
            return None
        frame = max(0, math.floor((time_s - self.time_shift)*self.original_fps + .5))
        if self.original_frames:
            frame = min(frame, self.original_frames - 1)
        return frame


def make_camera(name, original, working, fps=None, frames=None, *, padded=False, shift=0.):
    """Map working pixels to the original video's displayed pixels.

    Working clips are scaled from the original. GEM-X instead pads to even
    dimensions, so its pixels already equal original pixels.
    """
    ww, wh = int(working[0]), int(working[1])
    if ww <= 0 or wh <= 0:
        raise ValueError('Invalid working video size.')
    try:
        ow, oh = int(original[0]), int(original[1])
        if ow <= 0 or oh <= 0:
            raise ValueError
    except (TypeError, ValueError, IndexError):
        ow, oh = ww, wh
    rotated = transposed((ow, oh), (ww, wh))
    if rotated:
        ow, oh = oh, ow
    sx, sy = (1., 1.) if padded else (ow/ww, oh/wh)
    frames = finite_number(frames)
    return Camera(name, ow, oh, finite_number(fps), ww, wh, rotated, sx, sy,
                  int(frames) if frames else None, float(shift))


def face_region(box):
    """Track Face's square search region for a body-like box (working pixels)."""
    from .face_capture import face_square
    if box is None or not np.isfinite(np.asarray(box, float)).all() or box[3] <= box[1]:
        return None
    left, top, side = face_square(box, np)
    return (float(left), float(top), float(left + side), float(top + side))


def mask_box(mask):
    """Tight box of non-zero pixels; maxima are exclusive pixel edges."""
    if mask is None or mask.ndim != 2:
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return (float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1))


def read_mask(path):
    """Decode one 8-bit mask with Unicode-safe file I/O; None if unreadable."""
    try:
        import cv2
        data = np.fromfile(str(path), np.uint8)
    except (ImportError, OSError):
        return None
    if not data.size:
        return None
    mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return mask if mask is not None and mask.ndim == 2 else None


def project_joints(joints, matrices, K):
    """Padded image boxes around projected joints, with all joints in front."""
    joints = np.asarray(joints, float)
    matrices = np.asarray(matrices, float)
    K = np.asarray(K, float)
    camera = np.einsum('nij,nkj->nki', matrices[:, :3, :3], joints) + matrices[:, None, :3, 3]
    depth = camera[..., 2]
    front = np.isfinite(camera).all(axis=(1, 2)) & (depth > MIN_DEPTH).all(axis=1)
    safe = np.maximum(np.where(np.isfinite(depth), depth, MIN_DEPTH), MIN_DEPTH)
    pixels = camera @ K.T
    u, v = pixels[..., 0]/safe, pixels[..., 1]/safe
    rx, ry = JOINT_RADIUS*K[0, 0]/safe, JOINT_RADIUS*K[1, 1]/safe
    boxes = np.stack(((u - rx).min(axis=1), (v - ry).min(axis=1),
                      (u + rx).max(axis=1), (v + ry).max(axis=1)), axis=1)
    return boxes, front & np.isfinite(boxes).all(axis=1)


def projected_faces(joints, matrices, K, camera):
    from .face_tracks import project_boxes
    heads, observed = project_boxes(np.asarray(joints, float), np.asarray(matrices, float),
                                    np.asarray(K, float), camera.working_width, camera.working_height)
    return [face_region(heads[i]) if observed[i] else None for i in range(len(heads))]


# Saved inputs --------------------------------------------------------------

def npz_array(path, key):
    """Memory-map a stored .npz member; compressed members are loaded."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(key + '.npy')
        stored = info.compress_type == zipfile.ZIP_STORED
    if stored:
        try:
            with open(path, 'rb') as stream:
                stream.seek(info.header_offset)
                local = stream.read(30)
                if local[:4] != b'PK\x03\x04':
                    raise ValueError
                stream.seek(info.header_offset + 30 + int.from_bytes(local[26:28], 'little')
                            + int.from_bytes(local[28:30], 'little'))
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError
                offset = stream.tell()
            if dtype.hasobject:
                raise ValueError('Object arrays are not supported.')
            return np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=shape,
                             order='F' if fortran else 'C')
        except (ValueError, OSError):
            pass
    with np.load(path, allow_pickle=False) as values:
        return values[key]


def release(array):
    mapped = getattr(array, '_mmap', None)
    if mapped is not None:
        mapped.close()


def load_boxes(path, frames, names=('boxes', 'observed')):
    with np.load(path, allow_pickle=False) as values:
        boxes = np.asarray(values[names[0]], np.float64)
        observed = np.asarray(values[names[1]], bool)
    if boxes.shape != (frames, 4) or observed.shape != (frames,):
        raise ValueError(f'{Path(path).name} does not match the take length.')
    return boxes, observed


def load_joints(project, frames):
    with np.load(project/'initial_joints.npz', allow_pickle=False) as values:
        joints = np.asarray(values['joints'], np.float64)
    if joints.shape != (frames, 22, 3):
        raise ValueError('Saved joints do not match the take length.')
    return joints


def media_shift(project, state):
    """Seconds between the timeline and the file that ``source`` describes.

    ``time_offset`` places the project's linked media on the timeline. It only
    applies when ``source`` is that media, e.g. a prepared clip that replaced a
    missing original during Save Project As; the original keeps timeline time.
    """
    source = state.get('source')
    if not isinstance(source, dict) or not source.get('path'):
        return 0.
    try:
        offset, media = 0., None
        if state.get('workspace_root') is not None:
            root = (project/state['workspace_root']).resolve()
            workspace = read_json(root/'project.json')
            offset = float(workspace.get('time_offset', 0.))
            media = (root/workspace['media']).resolve() if workspace.get('media') else None
        elif isinstance(state.get('storage'), dict):
            storage = state['storage']
            offset = float(storage.get('time_offset', 0.))
            if storage.get('media'):
                media = (project/storage.get('root', '.')/storage['media']).resolve()
        if not offset or not math.isfinite(offset) or media is None:
            return 0.
        same = os.path.normcase(str(Path(source['path']).resolve())) == os.path.normcase(str(media))
        return offset if same else 0.
    except (OSError, ValueError, KeyError, TypeError):
        return 0.


@dataclass
class Take:
    project: Path
    state: dict
    root: Path
    root_state: dict
    person_id: int
    first: int
    frames: int
    fps: float
    start: float
    model: str | None

    def scene_frame(self, frame):
        fps = float(self.root_state.get('fps', self.fps))
        if abs(fps - self.fps) < 1e-9:
            return self.first + frame
        return self.first + math.floor(frame*fps/self.fps + .5)

    def time(self, frame):
        return self.start + frame/self.fps

    def timeline(self):
        root = self.root_state
        fps = float(root.get('fps', self.fps))
        start = float(root.get('start', self.start))
        frames = int(root.get('frames', self.frames))
        end = root.get('end')
        return dict(fps=fps, trim_start_s=round(start, 6),
                    trim_end_s=round(float(end) if end is not None else start + frames/fps, 6),
                    frames=frames, take_first_frame=self.first,
                    take_end_frame=self.scene_frame(self.frames - 1) + 1 if self.frames else self.first)


def load_take(project):
    from .people_store import root_for
    project = Path(project).resolve()
    state = read_json(project/'project.json')
    root = root_for(project, state)
    root_state = state if root == project else read_json(root/'project.json')
    frames, fps, start = int(state['frames']), float(state['fps']), float(state['start'])
    if frames < 1 or not math.isfinite(fps) or fps <= 0 or not math.isfinite(start):
        raise ValueError('Invalid take timing.')
    if root == project:
        first = 0
    elif state.get('person_frames') is not None:
        first, end = map(int, state['person_frames'])
        if end - first != frames:
            raise ValueError('The take frame range does not match its frame count.')
    else:
        first = math.floor((start - float(root_state['start']))*float(root_state['fps']) + .5)
    if first < 0:
        raise ValueError('Invalid take frame range.')
    model = state.get('pipeline', {}).get('model') or root_state.get('pipeline', {}).get('model')
    return Take(project, state, root, root_state, int(state.get('person_id', 1)), first,
                frames, fps, start, model)


def single_camera(take):
    from .face_data import view_names
    source = take.state.get('source') if isinstance(take.state.get('source'), dict) else {}
    padded = take.model == 'gemx'
    return make_camera(view_names(take.state)[0], (source.get('width'), source.get('height')),
                       (take.state['width'], take.state['height']), source.get('fps'),
                       source.get('frames'), padded=padded, shift=media_shift(take.project, take.state))


def observation_scores(take):
    """Tracker scores by scene frame, read-only; empty when unavailable."""
    if take.root == take.project:
        return {}
    from .people_store import load_people, safe_child
    try:
        people = load_people(take.root)
        person = next(p for p in people['people'] if p['id'] == take.person_id)
        if not people.get('observations'):
            return {}
        path = safe_child(take.root, people['observations'])
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return {}
    if not path.is_file():
        return {}
    ident = person.get('observation_id', person['id'])
    end = take.scene_frame(take.frames - 1) + 1
    try:
        db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
        try:
            rows = db.execute('SELECT frame,score FROM observations WHERE person=? AND frame>=? AND frame<?',
                              (ident, take.first, end)).fetchall()
        finally:
            db.close()
    except sqlite3.Error:
        return {}
    scores = {}
    for frame, score in rows:
        if score is not None and math.isfinite(float(score)):
            scores[int(frame)] = round(float(score), 4)
    return scores


def preview_track(take):
    """The person's whole-clip tracking boxes for takes without their own."""
    from .people_store import load_people, safe_child
    try:
        people = load_people(take.root)
        person = next(p for p in people['people'] if p['id'] == take.person_id)
        path = safe_child(take.root, person['preview'])/'tracking.npz'
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return None
    if not path.is_file():
        return None
    boxes, observed = load_boxes(path, int(take.root_state['frames']))
    end = take.first + take.frames
    if end > len(boxes):
        raise ValueError('Person tracking does not cover the take.')
    return boxes[take.first:end], observed[take.first:end]


class FaceSource:
    """Detected face extents from a current Track Face archive."""

    def __init__(self, archive, person, cameras):
        self.archive = archive
        self.slot = archive.index.get(person) if archive is not None else None
        self.views = {}
        if self.slot is None or archive.face_boxes is None:
            return
        names = [camera.name for camera in cameras]
        for index, view in enumerate(archive.views):
            if view in names:
                self.views[view] = index
        if not self.views and len(names) == 1 and len(archive.views) == 1:
            # Single-video capture reads the same prepared clip as the take.
            self.views[names[0]] = 0

    @property
    def available(self):
        return bool(self.views)

    def box(self, camera, time_s):
        view = self.views.get(camera)
        if view is None:
            return None
        info = self.archive.info
        index = math.floor((time_s - float(info['start']))*float(info['fps']) + .5)
        if not 0 <= index < self.archive.valid.shape[1] or not self.archive.valid[self.slot, index]:
            return None
        box = self.archive.face_boxes[self.slot, view, index]
        return tuple(float(v) for v in box) if np.isfinite(box).all() else None


def face_archive(root, cache):
    if cache is None:
        cache = {}
    if root not in cache:
        from .face_data import FaceArchive
        try:
            cache[root] = FaceArchive(root)
        except Exception:  # Missing, stale or damaged capture: use estimates.
            cache[root] = None
    return cache[root]


# Records -------------------------------------------------------------------

def record(take, frame, camera, body, source, confidence, face, face_source):
    time_s = take.time(frame)
    face = camera.original_box(face)
    return dict(frame=take.scene_frame(frame), take_frame=frame, source_frame=camera.source_frame(time_s),
                time_s=round(time_s, 6), camera=camera.name, person_id=take.person_id, body_box=body,
                source=source, confidence=confidence, face_box=face,
                face_source=face_source if face is not None else None)


def tracked_records(take, camera, boxes, observed, scores, faces):
    for frame in range(take.frames):
        body = camera.original_box(boxes[frame])
        if body is None:
            continue
        detected = bool(observed[frame])
        face = faces.box(camera.name, take.time(frame))
        face_source = 'detected'
        if face is None:
            face, face_source = face_region(boxes[frame]), 'projected'
        yield record(take, frame, camera, body, 'detected' if detected else 'interpolated',
                     scores.get(take.scene_frame(frame)) if detected else None, face, face_source)


def single_video(take, archives, notes):
    camera = single_camera(take)
    faces = FaceSource(face_archive(take.root, archives), take.person_id, [camera])
    if not faces.available:
        notes.append('No current Track Face boxes; face boxes are estimated regions.')
    track = take.project/'tracking.npz'
    if track.is_file():
        boxes, observed = load_boxes(track, take.frames)
    elif take.root != take.project and (found := preview_track(take)) is not None:
        boxes, observed = found
    elif take.model == 'gemx' and (take.project/'gemx_face_boxes.npz').is_file():
        boxes, observed = load_boxes(take.project/'gemx_face_boxes.npz', take.frames)
    elif take.model == 'prompthmr':
        return [camera], prompthmr_records(take, camera, faces)
    else:
        raise ValueError('No saved person boxes for this take. Prepare or reconstruct it first.')
    return [camera], tracked_records(take, camera, boxes, observed, observation_scores(take), faces)


def prompthmr_records(take, camera, faces):
    from .result_artifacts import file_stat
    from .scene_camera import read_camera
    saved = read_camera(take.project)
    if saved is None:
        raise ValueError('The saved PromptHMR camera is unavailable or stale. Use Prepare Preview.')
    joints = load_joints(take.project, take.frames)
    if saved.get('camera_track'):
        track = saved['camera_track']
        path = (take.project/track['path']).resolve()
        root = take.root_state
        if (not path.is_relative_to(take.root) or not path.is_file() or track['stat'] != file_stat(path)
                or track['fps'] != root['fps'] or abs(track['start'] - root['start']) > 1e-6):
            raise ValueError('The PromptHMR camera track is stale. Reconstruct 3D.')
        with np.load(path, allow_pickle=False) as values:
            matrices = np.asarray(values['world_to_camera'][take.first:take.first + take.frames], float)
    else:
        matrices = np.broadcast_to(np.asarray(saved['world_to_camera'], float), (take.frames, 4, 4))
    if matrices.shape != (take.frames, 4, 4) or not np.isfinite(matrices).all():
        raise ValueError('The saved camera does not cover the take.')
    K = np.asarray(saved['K'], float)
    boxes, valid = project_joints(joints, matrices, K)
    estimated = projected_faces(joints, matrices, K, camera)

    def rows():
        for frame in range(take.frames):
            body = camera.original_box(boxes[frame]) if valid[frame] else None
            if body is None:
                continue
            face = faces.box(camera.name, take.time(frame))
            face_source = 'detected'
            if face is None:
                face, face_source = estimated[frame], 'projected'
            yield record(take, frame, camera, body, 'projected', None, face, face_source)
    return rows()


# MAMMA -----------------------------------------------------------------------

def inside(mask, points):
    if mask is None or not len(points):
        return 0
    xy = np.floor(points).astype(np.int64)
    return int((mask[xy[:, 1], xy[:, 0]] > 0).sum())


def match_mask_id(raw_id, samples, size, read, candidates):
    """Mask file ID containing the person's visible landmarks, or None.

    ``samples`` holds (frame, visible landmark pixels). The upstream
    ``raw_id + 1`` naming is tried first and accepted only when it contains
    most of the landmarks; otherwise every mask on the sampled frames votes.
    """
    width, height = size
    kept = []
    for frame, points in samples:
        points = np.asarray(points, float).reshape(-1, 2)
        points = points[np.isfinite(points).all(axis=1)]
        points = points[(points[:, 0] >= 0) & (points[:, 0] < width)
                        & (points[:, 1] >= 0) & (points[:, 1] < height)]
        if len(points):
            kept.append((frame, points))
    total = sum(len(points) for _, points in kept)
    if total < MAPPING_MIN_POINTS:
        return None

    def usable(frame, ident):
        mask = read(frame, ident)
        return mask if mask is not None and mask.shape == (height, width) else None
    hypothesis = raw_id + 1
    if sum(inside(usable(frame, hypothesis), points) for frame, points in kept) >= HYPOTHESIS_SHARE*total:
        return hypothesis
    votes = {}
    for frame, points in kept:
        for ident in candidates(frame):
            votes[ident] = votes.get(ident, 0) + inside(usable(frame, ident), points)
    ranked = sorted(votes.items(), key=lambda item: (-item[1], item[0]))
    if not ranked:
        return None
    best, count = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0
    if count >= VOTE_SHARE*total and count > VOTE_MARGIN*runner:
        return best
    return None


class MaskFolder:
    """One camera's saved masks, listed once and decoded one file at a time."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.names = {}
        if not self.folder.is_dir():
            return
        with os.scandir(self.folder) as entries:
            for entry in entries:
                found = MASK_NAME.fullmatch(entry.name)
                if found and entry.is_file():
                    self.names[int(found.group(1)), int(found.group(2))] = entry.name

    def ids(self, frame):
        return sorted(ident for (index, ident) in self.names if index == frame)

    def read(self, frame, ident):
        name = self.names.get((frame, ident))
        return read_mask(self.folder/name) if name is not None else None


def mapping_samples(landmarks, visibility, first, raw_id):
    """Visible landmark pixels on up to MAPPING_FRAMES scene frames.

    ``visibility`` covers scene frames ``first`` onwards for ``raw_id``.
    """
    strong = (visibility > VISIBLE).sum(axis=1)
    frames = np.flatnonzero(strong >= MAPPING_MIN_LANDMARKS)
    if not frames.size:
        return []
    picks = np.unique(frames[np.linspace(0, len(frames) - 1, min(MAPPING_FRAMES, len(frames))).round().astype(int)])
    samples = []
    for frame in picks:
        scene = first + int(frame)
        points = np.array(landmarks[scene, raw_id, :, :2], float)  # Copy out of the map.
        samples.append((scene, points[visibility[frame] > VISIBLE]))
    return samples


def read_landmarks(path, total):
    """One camera's saved landmarks and visibilities, mapped when stored."""
    landmarks = visible = None
    try:
        landmarks = npz_array(path, 'landmarks')
        visible = npz_array(path, 'visibilities')
        if (visible.ndim != 3 or landmarks.ndim != 4 or visible.shape[0] != total
                or landmarks.shape[:3] != visible.shape or landmarks.shape[3] < 2):
            raise ValueError('landmarks do not match the scene')
    except BaseException:
        release(landmarks)
        release(visible)
        raise
    return landmarks, visible


def mask_identity(landmarks, visible, raw_id, ranges, size, masks):
    """Mask file ID of a fitted person in one camera, or None.

    ``ranges`` lists the person's [first, end) scene frame ranges.
    """
    samples = []
    for first, end in ranges:
        visibility = np.array(visible[first:end, raw_id], np.float32)
        samples.extend(mapping_samples(landmarks, visibility, first, raw_id))
    return match_mask_id(raw_id, samples, size, masks.read, masks.ids)


def mamma_work(root, group):
    """Validated inference generation and workspace folders of a people group."""
    work = (root/group['mamma_work']).resolve()
    workspace = (root/group['workspace_root']).resolve()
    if not work.is_relative_to(workspace) or not root.is_relative_to(workspace):
        raise ValueError('Invalid MAMMA data path.')
    return work, workspace


def mamma_cameras(work):
    """Ordered camera entries (primary first) and their saved calibration."""
    entries = read_json(work/'inputs.json')
    calibration = read_json(work/'camera-world.json')
    if not isinstance(entries, list) or not entries or set(calibration) != {e['id'] for e in entries}:
        raise ValueError('MAMMA camera identities differ.')
    for entry in entries:
        name = entry['id']
        if not isinstance(name, str) or Path(name).name != name or any(c in name for c in '/\\:'):
            raise ValueError('Invalid MAMMA camera name.')
    return entries, calibration


def mamma_camera(entry, saved):
    """Working size, working-pixel K and Y-up world_to_camera of one camera."""
    from .mamma_body import WORLD_ROTATION
    name = entry['id']
    working = [int(v) for v in entry['size']]
    if len(working) != 2 or min(working) <= 0:
        raise ValueError('Invalid working video size.')
    K = np.asarray(saved['intrinsic_matrix'], float)
    size = saved.get('image_size') or working
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError(f'{name}: invalid camera intrinsics.')
    if list(size) != working:
        K = K.copy()
        K[0] *= working[0]/float(size[0])
        K[1] *= working[1]/float(size[1])
    ext = np.asarray(saved['extrinsics_matrix'], float)
    if ext.shape != (3, 4) or not np.isfinite(ext).all():
        raise ValueError(f'{name}: invalid camera extrinsics.')
    matrix = np.eye(4)
    matrix[:3, :3] = ext[:, :3]@WORLD_ROTATION.T
    matrix[:3, 3] = ext[:, 3]
    return working, K, matrix


def mamma_inputs(take):
    work, workspace = mamma_work(take.root, take.root_state)
    entries, calibration = mamma_cameras(work)
    try:
        originals = {e['id']: e.get('metadata', {}) for e in read_json(workspace/'project.json').get('mamma_inputs', [])}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        originals = {}
    return work, entries, calibration, originals


def mamma_raw_id(take):
    native = read_json(take.project/'mamma_source.json')['native']
    found = RAW_SOURCE.search(str(native['raw_source']))
    if found is None:
        raise ValueError('The MAMMA take does not name its fitted person.')
    if list(native.get('range', [])) != [take.first, take.first + take.frames]:
        raise ValueError('The MAMMA take range changed. Reconstruct 3D.')
    return int(found.group(1))


def mamma_records(take, archives, notes):
    work, entries, calibration, originals = mamma_inputs(take)
    raw_id = mamma_raw_id(take)
    total = int(take.root_state['frames'])
    if take.first + take.frames > total:
        raise ValueError('The MAMMA take lies outside the scene.')
    try:
        joints = load_joints(take.project, take.frames)
    except (OSError, ValueError, KeyError) as error:
        joints = None
        notes.append(f'No projected fallback: {error}')
    cameras, views = [], []
    for entry in entries:
        name = entry['id']
        working, K, matrix = mamma_camera(entry, calibration[name])
        meta = originals.get(name, {})
        if not meta and name == take.root_state.get('source', {}).get('id'):
            meta = take.root_state['source']
        camera = make_camera(name, entry.get('original_size') or (meta.get('width'), meta.get('height')),
                             working, meta.get('fps'), meta.get('frames'))
        visibility = None
        mask_id = None
        problem = 'no saved landmarks'
        masks = MaskFolder(work/'clean-masks/motion'/name/'masks')
        path = work/'landmarks/motion'/(name + '.npz')
        if path.is_file():
            landmarks = visible = None
            try:
                landmarks, visible = read_landmarks(path, total)
                if raw_id >= visible.shape[1]:
                    raise ValueError('the fitted person has no landmarks')
                visibility = np.array(visible[take.first:take.first + take.frames, raw_id], np.float32)
                if masks.names:
                    mask_id = mask_identity(landmarks, visible, raw_id, [(take.first, take.first + take.frames)],
                                            working, masks)
            except (OSError, ValueError, KeyError, IndexError, zipfile.BadZipFile) as error:
                visibility = mask_id = None
                problem = str(error) or 'unreadable landmarks'
            finally:
                release(landmarks)
                release(visible)
        if visibility is None:
            # Without landmarks neither a mask identity nor the seen rule holds.
            notes.append(f'{name}: {problem}; this camera has no boxes.')
        elif not masks.names:
            notes.append(f'{name}: no saved masks; using projected boxes.')
        elif mask_id is None:
            notes.append(f'{name}: mask identity not established; using projected boxes.')
        projected = estimated = None
        if joints is not None:
            matrices = np.broadcast_to(matrix, (take.frames, 4, 4))
            projected = project_joints(joints, matrices, K)
            estimated = projected_faces(joints, matrices, K, camera)
        cameras.append(camera)
        views.append(dict(camera=camera, masks=masks, mask_id=mask_id, visibility=visibility,
                          projected=projected, faces=estimated))
    faces = FaceSource(face_archive(take.root, archives), take.person_id, cameras)
    if not faces.available:
        notes.append('No current Track Face boxes for these cameras; face boxes are estimated regions.')

    def rows():
        for frame in range(take.frames):
            scene = take.first + frame
            for view in views:
                camera, visibility = view['camera'], view['visibility']
                body = source = None
                if view['mask_id'] is not None:
                    mask = view['masks'].read(scene, view['mask_id'])
                    if mask is not None and mask.shape == (camera.working_height, camera.working_width):
                        body = camera.original_box(mask_box(mask))
                        source = 'mask'
                if body is None and visibility is not None and visibility[frame].max() > SEEN \
                        and view['projected'] is not None and view['projected'][1][frame]:
                    body = camera.original_box(view['projected'][0][frame])
                    source = 'projected'
                if body is None:
                    continue
                confidence = round(float(visibility[frame].mean()), 4) if visibility is not None else None
                face = faces.box(camera.name, take.time(frame))
                face_source = 'detected'
                if face is None and view['faces'] is not None:
                    face, face_source = view['faces'][frame], 'projected'
                yield record(take, frame, camera, body, source, confidence, face, face_source)
    return cameras, rows()


# Files -----------------------------------------------------------------------

class Unsupported(ValueError):
    """A take whose model has no person boxes to export."""


# First-person takes follow the camera wearer, who is not visible in the video.
UNSUPPORTED = {'vidihand2': 'ViDiHand2 first-person takes have no person boxes'}


def take_boxes(project, person_name=None, archives=None):
    """Header, record iterator and notes for one exported take."""
    take = load_take(project)
    if take.model in UNSUPPORTED:
        raise Unsupported(UNSUPPORTED[take.model] + '.')
    notes = []
    if take.model == 'mamma' and take.root_state.get('mamma_work'):
        cameras, rows = mamma_records(take, archives, notes)
    else:
        cameras, rows = single_video(take, archives, notes)
    header = dict(format=FORMAT, version=VERSION, person_id=take.person_id,
                  person_name=person_name or f'Person {take.person_id}', model=take.model,
                  box_format=BOX_FORMAT, missing='omitted', timeline=take.timeline(),
                  cameras=[camera.header() for camera in cameras])
    return header, rows, notes


def csv_row(item):
    def numbers(box, digits=2):
        return [''] * 4 if box is None else [f'{value:.{digits}f}' for value in box]
    return [item['frame'], item['take_frame'], '' if item['source_frame'] is None else item['source_frame'],
            f'{item["time_s"]:.6f}', item['camera'], item['person_id'], *numbers(item['body_box']),
            item['source'], '' if item['confidence'] is None else f'{item["confidence"]:.4f}',
            *numbers(item['face_box']), item['face_source'] or '']


def claim(temp, target):
    if os.name == 'nt':
        temp.rename(target)
    else:
        os.link(temp, target)


def unclaim(temp, target):
    if os.name == 'nt':
        target.rename(temp)
    else:
        target.unlink()


def write_files(folder, stem, header, records, extensions=('.json',)):
    """Stream records to temporary files, then claim unused names together."""
    folder = Path(folder)
    temps = {extension: folder/('.' + uuid4().hex + '.partial') for extension in extensions}
    count = 0
    try:
        with ExitStack() as stack:
            streams = {extension: stack.enter_context(path.open('x', encoding='utf-8', newline=''))
                       for extension, path in temps.items()}
            document = streams.get('.json')
            table = csv.writer(streams['.csv'], lineterminator='\n') if '.csv' in streams else None
            if document is not None:
                document.write(json.dumps(header, ensure_ascii=False, allow_nan=False)[:-1] + ', "records": [')
            if table is not None:
                table.writerow(CSV_COLUMNS)
            for item in records:
                if document is not None:
                    document.write((',\n' if count else '\n') + json.dumps(item, ensure_ascii=False, allow_nan=False))
                if table is not None:
                    table.writerow(csv_row(item))
                count += 1
            if document is not None:
                document.write('\n]}\n')
        for version in range(1, 10000):
            name = stem if version == 1 else f'{stem}_{version}'
            targets = {extension: folder/(name + extension) for extension in extensions}
            if any(target.exists() for target in targets.values()):
                continue
            claimed = []
            try:
                for extension, target in targets.items():
                    claim(temps[extension], target)
                    claimed.append(extension)
            except FileExistsError:
                for extension in claimed:
                    unclaim(temps[extension], targets[extension])
                continue
            return [targets[extension] for extension in extensions], count
        raise OSError('Too many existing box export files.')
    finally:
        for path in temps.values():
            path.unlink(missing_ok=True)


# Worker hooks ----------------------------------------------------------------

def plan(request, stage):
    """Rows and file suffixes, in the same take order as face sidecars."""
    from .blend_support import read
    payload = read(request)
    if stage == 'save_blend_scene':
        if not payload.get('export_boxes'):
            return []
        from .people_store import load_people, safe_child
        from .scene_export import scene_take_rows
        root = Path(payload['root']).resolve()
        state = load_people(root)
        rows = [dict(project=str(safe_child(root, take['project'])), target=payload['target'],
                     rig_name=person['name'], export_boxes=True,
                     boxes_format=payload.get('boxes_format', 'json'))
                for person, take in scene_take_rows(state, payload['people'], payload.get('takes'))]
        shared = True
    elif isinstance(payload, dict):
        rows = payload['takes']
        if not any(row.get('export_boxes') for row in rows):
            return []
        timed = sorted(((float(read_json(Path(row['project'])/'project.json')['start']), row) for row in rows),
                       key=lambda entry: entry[0])
        rows = [row for _, row in timed]
        shared = True
    else:
        rows = payload
        shared = False
    rows = [row for row in rows if row.get('export_boxes')]
    return [(row, f'_boxes_{ordinal:02d}' if shared and len(rows) > 1 else '_boxes')
            for ordinal, row in enumerate(rows, 1)]


def publish(rows, emit):
    archives = {}
    for row, suffix in rows:
        name = row.get('rig_name', 'selected person')
        try:
            target = Path(row['target'])
            if not target.is_file():
                message = f'Box export for {name}: the exported motion file is missing: {target}'
                emit('info', message=message, box_error=message)
                continue
            header, records, notes = take_boxes(row['project'], row.get('rig_name'), archives)
            extensions = FORMATS.get(row.get('boxes_format', 'json'), FORMATS['json'])
            written, count = write_files(target.parent, target.stem + suffix, header, records, extensions)
            for note in notes:
                emit('info', message=f'Box export for {name}: {note}')
            emit('info', message=f'Exported boxes ({count} records): ' + ', '.join(map(str, written)),
                 box_outputs=[str(path) for path in written])
        except Unsupported as error:
            message = f'Box export skipped: {error}'
            emit('info', message=message, box_error=message)
        except Exception as error:  # A box file never fails the motion export.
            message = f'Box export for {name}: {error}'
            emit('info', message=message, box_error=message)
