"""Multi-camera Track Face for MAMMA people groups.

Each camera's working video is tracked with the single-camera logic, one view
after another: one video and one set of landmarkers open at a time, and no
decoded frames are kept. Per-view observations are then scored, weighted over
time and fused into the usual archive arrays (``face_multiview``). Only saved
joints, calibration, landmarks and masks are read; nothing is written here.
"""
import zipfile

import numpy as np

from . import face_multiview as fusion
from .face_data import CHANNELS, POINTS

# Detected face boxes are compared with another person's projected body box,
# padded by this fraction of its size, before that person's mask is decoded.
OCCLUDER_PAD = .1


def search_regions(tracks, info, views):
    """Per-view face search boxes of every person, projected from saved joints."""
    from .face_tracks import read_projected
    count = info['frames']
    regions = []
    for view in views:
        boxes = {}
        for actor, takes in tracks.items():
            boxes[actor] = read_projected(takes, info, view)
            if boxes[actor][0].shape != (count, 4) or boxes[actor][1].shape != (count,):
                raise ValueError('Person tracking has a different frame count.')
        regions.append(boxes)
    return regions


def mask_identities(work, view, tracks, count):
    """One camera's saved masks, each person's mask file ID and a problem note."""
    from . import box_export
    masks = box_export.MaskFolder(work/'clean-masks/motion'/view.name/'masks')
    if not masks.names:
        return masks, {}, 'no saved masks'
    path = work/'landmarks/motion'/(view.name + '.npz')
    if not path.is_file():
        return masks, {}, 'no saved landmarks to identify the masks'
    ids = {}
    landmarks = visible = None
    try:
        landmarks, visible = box_export.read_landmarks(path, count)
        for actor, takes in tracks.items():
            raw, ranges = None, []
            for face_take in takes:
                try:
                    take = box_export.load_take(face_take.project)
                    ident = box_export.mamma_raw_id(take)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                raw = ident if raw is None else raw
                if ident == raw:
                    ranges.append((take.first, take.first + take.frames))
            ids[actor] = None
            if raw is not None and raw < visible.shape[1] and ranges:
                ids[actor] = box_export.mask_identity(landmarks, visible, raw, ranges,
                                                      [view.width, view.height], masks)
    except (OSError, ValueError, KeyError, IndexError, zipfile.BadZipFile) as error:
        return masks, {}, f'saved landmarks cannot be read ({error or "unreadable"})'
    finally:
        box_export.release(landmarks)
        box_export.release(visible)
    if not any(value is not None for value in ids.values()):
        return masks, ids, 'mask identity not established'
    if any(value is None for value in ids.values()):
        return masks, ids, 'mask identity not established for some people'
    return masks, ids, ''


def occlusion(view, masks, ids, actors, bodies, extents, valid):
    """Fraction of each detected face box covered by other people's masks.

    Another person's visible mask pixels inside the face box mean that person
    is in front. A mask is decoded only when that person's padded projected
    body box overlaps the face box, one file at a time.
    """
    from .box_export import project_joints
    count = valid.shape[1]
    fractions = np.zeros(valid.shape, np.float32)
    occluders = {}
    matrices = np.broadcast_to(view.world_to_camera, (count, 4, 4))
    for other, mask_id in ids.items():
        if mask_id is None or other not in bodies:
            continue
        with np.errstate(invalid='ignore'):
            boxes, front = project_joints(bodies[other][0], matrices, view.K)
        pad = OCCLUDER_PAD*(boxes[:, 2:] - boxes[:, :2])
        occluders[other] = (mask_id, np.concatenate((boxes[:, :2] - pad, boxes[:, 2:] + pad), axis=1), front)
    if not occluders:
        return fractions
    for frame in np.flatnonzero(valid.any(axis=0)):
        needed = {}
        for slot in np.flatnonzero(valid[:, frame]):
            left, top, right, bottom = extents[slot, frame]
            x1, y1 = max(0, int(np.floor(left))), max(0, int(np.floor(top)))
            x2, y2 = min(view.width, int(np.ceil(right))), min(view.height, int(np.ceil(bottom)))
            if x2 <= x1 or y2 <= y1:
                continue
            for other, (_, boxes, front) in occluders.items():
                box = boxes[frame]
                if (other != actors[slot] and front[frame]
                        and box[0] < x2 and box[2] > x1 and box[1] < y2 and box[3] > y1):
                    needed.setdefault(other, []).append((slot, x1, y1, x2, y2))
        covered = {}
        for other, regions in needed.items():
            mask = masks.read(int(frame), occluders[other][0])
            if mask is None or mask.shape != (view.height, view.width):
                continue
            for slot, x1, y1, x2, y2 in regions:
                part = mask[y1:y2, x1:x2] > 0
                covered[slot] = part if slot not in covered else covered[slot] | part
            del mask
        for slot, area in covered.items():
            fractions[slot, frame] = area.mean()
    return fractions


def observations(view, actors, bodies, extents, noses, valid, fractions):
    """Observation scores, facing scores and lateral components (actors, frames)."""
    scores = np.zeros(valid.shape)
    facing = np.ones(valid.shape)
    lateral = np.zeros(valid.shape)
    for slot, actor in enumerate(actors):
        joints, heads, _ = bodies[actor]
        head = joints[:, 15]
        facing[slot], lateral[slot], _ = fusion.facing_terms(head, heads, view.center)
        expected = fusion.project(fusion.expected_nose(head, heads), view.world_to_camera, view.K)
        width = extents[slot, :, 2] - extents[slot, :, 0]
        score = fusion.observation_score(facing[slot], fusion.size_score(width),
                                         fusion.agreement_score(noses[slot], expected, width),
                                         fusion.occlusion_score(fractions[slot]))
        scores[slot] = np.where(valid[slot], score, 0.)
    return scores, facing, lateral


def capture_all(project, info, tracks, actors, views, regions, options, task, mp, cv2, canonical, emit,
                *, sensitive=None, jaw_from_lips=False, classifier=None):
    """Track, score and fuse every camera; returns the archive arrays.

    Capture options apply per view exactly as for one camera: ``sensitive``
    holds the landmarker confidence settings and Jaw from Lips raises each
    view's jawOpen from that view's own lip gap before the views are fused.
    With a ``classifier`` (Expression Model) each view's used detections are
    classified and fused with the same per-view weights as the channels.
    """
    from .face_capture import lips_open, neutral_index, track_clip
    from .face_data import expression_arrays
    from .face_expression_model import CLASSES, ExpressionRecorder, fuse_views
    from .face_surface import expression_offsets
    from .face_tracks import read_bodies

    count, fps = int(info['frames']), info['fps']
    work = views[0].video.parent.parent
    bodies = {actor: read_bodies(takes, count) for actor, takes in tracks.items()}
    for actor in actors:
        if bodies[actor][2]:
            emit('info', message=f'Face tracking Person {actor}: saved head rotations are unavailable for '
                                 'some takes; camera facing and face side are not scored there.')
    per_view = []
    states = []
    for index, (view, boxes) in enumerate(zip(views, regions)):
        def report(current, index=index, view=view):
            emit('progress', current=index*count + current, total=len(views)*count,
                 message=f'Tracking faces · camera {view.name} ({index + 1}/{len(views)})')
        recorder = None if classifier is None else ExpressionRecorder(classifier, len(actors), count, cv2)
        geometry, values, valid, extents, noses = track_clip(view.video, count, fps, actors, boxes, options,
                                                             task, mp, cv2, np, report, sensitive, recorder)
        masks, ids, problem = mask_identities(work, view, tracks, count)
        fractions = occlusion(view, masks, ids, actors, bodies, extents, valid)
        scores, facing, lateral = observations(view, actors, bodies, extents, noses, valid, fractions)
        usable = valid & (scores > 0)
        if jaw_from_lips:
            lips_open(geometry, values, usable, CHANNELS, np)
        states.append('masks' if not problem else 'partial' if any(v is not None for v in ids.values()) else 'none')
        if problem:
            emit('info', message=f'Face tracking camera {view.name}: {problem}; occlusion by other people '
                                 + ('is partly scored.' if states[-1] == 'partial' else 'is not scored.'))
        per_view.append(dict(geometry=geometry, values=values, valid=usable, extents=extents,
                             scores=scores, facing=facing, lateral=lateral))
        if recorder is not None:
            per_view[-1].update(probabilities=recorder.probabilities, affect=recorder.valence_arousal,
                                classified=recorder.classified & usable)
    actors_n, views_n = len(actors), len(views)
    view_valid = np.stack([item['valid'] for item in per_view], axis=1)
    weights = np.zeros((actors_n, views_n, count), np.float32)
    values = np.zeros((actors_n, count, len(CHANNELS)), np.float32)
    valid = view_valid.any(axis=1)
    offsets = np.zeros((actors_n, count, len(POINTS), 2), np.float32)
    model = None
    if classifier is not None:
        model = (np.zeros((actors_n, count, len(CLASSES)), np.float32),
                 np.zeros((actors_n, count, 2), np.float32), np.zeros((actors_n, count), bool))
    for slot in range(actors_n):
        w = fusion.view_weights(np.stack([item['scores'][slot] for item in per_view]), view_valid[slot], fps)
        weights[slot] = w
        if model is not None:
            model[0][slot], model[1][slot], model[2][slot] = fuse_views(
                *(np.stack([item[key][slot] for item in per_view]) for key in ('probabilities', 'affect', 'classified')), w)
        fused = fusion.fuse(np.stack([item['values'][slot] for item in per_view]), w,
                            np.stack([item['facing'][slot] for item in per_view]),
                            np.stack([item['lateral'][slot] for item in per_view]), CHANNELS)
        values[slot] = np.where(valid[slot, :, None], np.clip(fused, 0., 1.), 0.)
        mask = valid[slot]
        if not mask.any():
            continue
        best = np.flatnonzero(mask)[neutral_index(values[slot, mask], np)]
        total = np.zeros((count, len(POINTS), 2))
        for v, item in enumerate(per_view):
            own = view_valid[slot, v]
            if not own.any():
                continue
            if own[best]:
                reference = item['geometry'][slot, best]
            else:  # This view missed the fused neutral frame; use its own.
                frames = np.flatnonzero(own)
                reference = item['geometry'][slot, frames[neutral_index(item['values'][slot, own], np)]]
            part = expression_offsets(item['geometry'][slot, own], reference, canonical)
            total[own] += w[v, own, None, None]*part
        offsets[slot] = total
    face_boxes = np.full((actors_n, views_n, count, 4), np.nan, np.float32)
    for v, item in enumerate(per_view):
        face_boxes[:, v] = np.where(view_valid[:, v, :, None], item['extents'], np.nan)
    for slot, actor in enumerate(actors):
        detail = ', '.join(f'{view.name} {int(view_valid[slot, v].sum())}' for v, view in enumerate(views))
        emit('info', message=f'Face tracking Person {actor}: {int(valid[slot].sum())}/{count} frames detected '
                             f'in at least one camera ({detail}).')
    arrays = dict(valid=valid, values=values, offsets=offsets, face_boxes=face_boxes,
                  views=np.asarray([view.name for view in views]), view_valid=view_valid,
                  view_weights=weights, fusion=np.asarray(f'all_cameras/{fusion.FUSION_VERSION}'),
                  occlusion=np.asarray(states))
    if model is not None:
        arrays.update(expression_arrays(*model))
    return arrays
