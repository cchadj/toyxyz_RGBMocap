"""Project-local Face Landmarker results and deterministic gap handling."""
from bisect import bisect_left
from pathlib import Path
import json
import os
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np

from .people_store import load_people, root_for, safe_child
from .result_artifacts import file_stat

VERSION = 2
FILE = 'face_capture.npz'
CHANNELS = '''browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight
cheekPuff cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight
eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft
eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight
eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose
mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel
mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight
mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower
mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight
mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight tongueOut'''.split()
CONTOURS = (
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33),
    (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249, 263),
    (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
    (300, 293, 334, 296, 336, 285, 295, 282, 283, 276),
    (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61),
    (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78),
    (168, 6, 197, 195, 5, 4, 2), (129, 98, 97, 2, 326, 327, 358),
)
STABLE = (33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 2)
POINTS = sorted({n for contour in CONTOURS for n in contour} | set(STABLE))
POINT_INDEX = {landmark: i for i, landmark in enumerate(POINTS)}
EDGES = np.array([(POINT_INDEX[a], POINT_INDEX[b])
                  for path in CONTOURS for a,b in zip(path, path[1:])], dtype=np.int32)


def manifest(project):
    return json.loads((project/'project.json').read_text(encoding='utf8'))


# Optional Track Face behaviour, all off by default. Only the capture options
# enter the capture identity; Steady Blinks applies when curves are smoothed.
# New options go at the end, so identities without them keep their form.
FACE_OPTIONS = ('sensitive_detection', 'jaw_from_lips', 'steady_blinks', 'expression_model')
CAPTURE_OPTIONS = ('sensitive_detection', 'jaw_from_lips', 'expression_model')
# Optional archive members of the Expression Model, all present only when it was on:
# per person and frame the class probabilities, valence and arousal and whether the
# face was classified, then the model name and its class names in model order.
EXPRESSION_MEMBERS = ('expression_probabilities', 'expression_valence_arousal', 'expression_classified',
                      'expression_model', 'expression_classes')


def face_options(value=None):
    value = value if isinstance(value, dict) else {}
    return {key: value.get(key) is True for key in FACE_OPTIONS}


def _applied_options(info, archive):
    options = face_options(info.get('face_options'))
    if 'capture_options' in archive:
        enabled = archive['capture_options']
        if enabled.ndim != 1 or not set(enabled.tolist()).issubset(CAPTURE_OPTIONS):
            raise ValueError('Invalid saved face capture options.')
        options.update({key: key in enabled for key in CAPTURE_OPTIONS})
    return options


def saved_options(root, info=None):
    """Read capture choices from the committed archive and playback choices from the project."""
    info = manifest(root) if info is None else info
    try:
        with np.load(root/FILE, allow_pickle=False) as archive:
            return _applied_options(info, archive)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return face_options(info.get('face_options'))


def save_options(root, options):
    """Store only the enabled options, so projects that never use them keep their manifest."""
    from .storage import atomic_json
    state = manifest(root)
    enabled = {key: True for key, on in face_options(options).items() if on}
    if state.get('face_options', {}) != enabled:
        state.pop('face_options', None)
        if enabled:
            state['face_options'] = enabled
        atomic_json(root/'project.json', state)


def view_names(info):
    """Camera name of the prepared clip that face capture reads.

    MAMMA scenes record the primary camera ID; other projects use the
    original video's filename stem.
    """
    source = info.get('source')
    if isinstance(source, dict):
        if isinstance(source.get('id'), str) and source['id']:
            return [source['id']]
        source = source.get('path')
    if isinstance(source, str) and source:
        return [Path(source).stem]
    return ['Camera 1']


def capture_inputs(root):
    media = root/'input.mp4'
    info = manifest(root)
    people = load_people(root)
    if people:
        actors = people['people']
        tracks = {}
        project_model = info.get('pipeline', {}).get('model')
        for actor in actors:
            path = safe_child(root, actor['preview']) / 'tracking.npz'
            if path.is_file():
                tracks[actor['id']] = path
            elif project_model in ('mamma', 'prompthmr'):
                from .face_tracks import projected_takes
                tracks[actor['id']] = projected_takes(root, actor)
            else:
                tracks[actor['id']] = None if len(actors) == 1 else ()
    else:
        path = root/'tracking.npz'
        if not path.is_file() and info.get('pipeline',{}).get('model')=='gemx':
            path = root/'gemx_face_boxes.npz'
        tracks = {1: path if path.is_file() else None}
    return media, info, tracks


def capture_views(root, info, tracks):
    """Camera views when the project asks for all cameras, else (None, reason).

    Only ``face_cameras.json`` decides; absent or false keeps one camera.
    Every person must be located by saved joints for multi-camera capture.
    """
    from .face_cameras import all_cameras
    if not all_cameras(root):
        return None, ''
    if not tracks or not all(isinstance(source, tuple) for source in tracks.values()):
        return None, 'some people have no saved 3D joints to locate their faces'
    from .face_tracks import camera_views
    return camera_views(root, info)


RESOLVE = object()


def fingerprint(root, media, info, tracks, *, options=None, views=RESOLVE):
    files = sorted((key, str(path.relative_to(root)), file_stat(path))
                   for key,path in tracks.items() if isinstance(path, Path))
    data = [VERSION, file_stat(media), info['frames'], info['fps'], info['start'], files]
    projected = [(key, [take.identity(root) for take in takes])
                 for key, takes in sorted(tracks.items()) if isinstance(takes, tuple)]
    if projected:
        data.append(projected)
    options = face_options(info.get('face_options') if options is None else options)
    capture = [key for key in CAPTURE_OPTIONS if options[key]]
    if capture:
        data.append({'options': capture})
    if views is RESOLVE:
        views, _ = capture_views(root, info, tracks)
    if views:
        # Only multi-camera captures add this entry; single-camera identities
        # keep their form for the same options.
        from .face_tracks import views_identity
        data.append(views_identity(views))
    return json.dumps(data)


def expression_arrays(probabilities, valence_arousal, classified):
    """The Expression Model's archive members from its per-person, per-frame output."""
    from .face_expression_model import CLASSES, NAME
    return dict(expression_probabilities=np.asarray(probabilities, np.float32),
                expression_valence_arousal=np.asarray(valence_arousal, np.float32),
                expression_classified=np.asarray(classified, bool), expression_model=np.asarray(NAME),
                expression_classes=np.asarray(CLASSES))


def write(root, **arrays):
    target = root/FILE
    temp = target.with_name('.'+uuid4().hex+'.npz')
    try:
        np.savez_compressed(temp, **arrays)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def last_success(valid):
    frames = np.arange(len(valid), dtype=np.int32)
    return np.maximum.accumulate(np.where(valid, frames, -1))


class FaceArchive:
    def __init__(self, root, verify=True):
        self.root = Path(root).resolve()
        self.media, self.info, tracks = capture_inputs(self.root)
        try:
            with np.load(self.root/FILE, allow_pickle=False) as z:
                self.options = _applied_options(self.info, z)
                self.identity = fingerprint(self.root, self.media, self.info, tracks, options=self.options)
                if str(z['identity']) != self.identity and verify:
                    raise ValueError('Face tracking is out of date. Run Track Face again.')
                self.ids = z['ids'].tolist()
                self.channels = z['channels'].tolist()
                self.valid, self.values, self.offsets = z['valid'], z['values'], z['offsets']
                self.indices, self.weights = z['indices'], z['weights']
                self.binding_type = str(z['binding_type'])
                # Optional per-view landmark extents; older archives have none.
                self.face_boxes = self.views = None
                if 'face_boxes' in z.files and 'views' in z.files:
                    self.face_boxes, self.views = z['face_boxes'], z['views'].tolist()
                # Optional multi-camera members: per-view validity, normalised
                # expression weights and short fusion/occlusion descriptions.
                self.view_valid = self.view_weights = self.fusion = self.occlusion = None
                if 'view_valid' in z.files or 'view_weights' in z.files:
                    if 'view_valid' not in z.files or 'view_weights' not in z.files:
                        raise ValueError('Invalid face tracking data.')
                    self.view_valid, self.view_weights = z['view_valid'], z['view_weights']
                if 'fusion' in z.files:
                    self.fusion = str(z['fusion'])
                if 'occlusion' in z.files:
                    self.occlusion = z['occlusion'].tolist()
                # Optional Expression Model output; absent unless the option was on.
                self.expression_probabilities = self.expression_valence_arousal = None
                self.expression_classified = self.expression_model = self.expression_classes = None
                present = [key in z.files for key in EXPRESSION_MEMBERS]
                if any(present):
                    if not all(present):
                        raise ValueError('Invalid face tracking data.')
                    (self.expression_probabilities, self.expression_valence_arousal, self.expression_classified,
                     self.expression_model, self.expression_classes) = (z[key] for key in EXPRESSION_MEMBERS)
        except (BadZipFile, EOFError) as error:
            raise ValueError('Face tracking data is damaged. Run Track Face again.') from error
        n, frames = len(self.ids), int(self.info['frames'])
        if (len(set(self.ids)) != n or self.valid.shape != (n, frames)
                or self.values.shape != (n, frames, len(self.channels))
                or self.offsets.shape != (n, frames, len(POINTS), 2)
                or self.indices.shape != (len(POINTS), 3) or self.weights.shape != self.indices.shape
                or self.channels != CHANNELS
                or (self.face_boxes is not None
                    and (not isinstance(self.views, list) or not self.views
                         or not all(isinstance(view, str) for view in self.views)
                         or self.face_boxes.shape != (n, len(self.views), frames, 4)
                         or self.face_boxes.dtype.kind != 'f'))
                or (self.view_valid is not None
                    and (self.face_boxes is None
                         or self.view_valid.shape != (n, len(self.views), frames)
                         or self.view_valid.dtype != bool
                         or self.view_weights.shape != self.view_valid.shape
                         or self.view_weights.dtype.kind != 'f'
                         or (self.occlusion is not None and (not isinstance(self.occlusion, list)
                                                             or len(self.occlusion) != len(self.views)))))):
            raise ValueError('Invalid face tracking data.')
        if not self._expressions_valid(n, frames):
            raise ValueError('Invalid face tracking data.')
        if self.expression_model is not None:
            self.expression_model, self.expression_classes = str(self.expression_model), self.expression_classes.tolist()
        self.index = {person: slot for slot, person in enumerate(self.ids)}
        self.held = np.array([last_success(v) for v in self.valid])

    def _expressions_valid(self, n, frames):
        """Expression Model members exactly when the capture option was on, in the known model's form."""
        if self.expression_probabilities is None:
            return not self.options['expression_model']
        from .face_expression_model import CLASSES, NAME
        model, classes, classified = self.expression_model, self.expression_classes, self.expression_classified
        probabilities, affect = self.expression_probabilities, self.expression_valence_arousal
        return (self.options['expression_model']
                and model.ndim == 0 and model.dtype.kind == 'U' and str(model) == NAME
                and classes.ndim == 1 and classes.dtype.kind == 'U' and tuple(classes.tolist()) == CLASSES
                and probabilities.shape == (n, frames, len(CLASSES)) and probabilities.dtype.kind == 'f'
                and affect.shape == (n, frames, 2) and affect.dtype.kind == 'f'
                and classified.shape == (n, frames) and classified.dtype == bool
                and not (classified & ~self.valid).any()
                and bool(np.isfinite(probabilities).all()) and bool(np.isfinite(affect).all()))

    def resolve(self, project, frame, person=None, state=None):
        state = manifest(Path(project)) if state is None else state
        t0 = float(state['start'])
        fps = float(state['fps'])
        now = t0 + frame/fps
        index = round((now - self.info['start'])*self.info['fps'])
        slot = self.index.get(state.get('person_id', 1) if person is None else person)
        if slot is None or not 0 <= index < self.valid.shape[1]:
            return -1, -1, index
        return slot, int(self.held[slot,index]), index

    def pose(self, person, source_frame):
        slot = self.index.get(person)
        if slot is not None and 0 <= source_frame < self.valid.shape[1]:
            previous = self.held[slot, source_frame]
            if previous >= 0:
                return self.offsets[slot, previous]
        return None


def archive_for(project):
    project = Path(project)
    return FaceArchive(root_for(project))
