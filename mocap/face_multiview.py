"""Score, weight and fuse face observations from several calibrated cameras.

Pure numpy; no video, MediaPipe or Qt. Every score is in [0, 1] and 0 rejects
a camera view on that frame. Geometry uses the shared Y-up world of the saved
SMPL-X joints. SMPL-X head axes: +Z is the face direction (the nose is the
largest-Z head vertex), +Y is up and +X is the subject's left. The left sign
was checked on saved ExMR takes, where (left shoulder - right shoulder) has a
positive dot product with the head rotation's first column on every frame.
"""
import numpy as np

FUSION_VERSION = 1

# Facing: angle between the head's forward axis and the direction from the
# head to the camera centre. Full score up to FACING_FULL_DEG, smooth ramp,
# rejected at FACING_LIMIT_DEG or more (profile and back-of-head views).
FACING_FULL_DEG = 30.
FACING_LIMIT_DEG = 85.
# Detected face width (x extent of the 468 face landmarks) in working pixels.
SIZE_MIN_PX = 24.
SIZE_FULL_PX = 96.
# Distance between the detected nose tip and the projected expected nose tip,
# in detected face widths. MediaPipe reports no detection confidence.
AGREEMENT_FULL = .35
AGREEMENT_LIMIT = 1.5
# SMPL-X neutral rest pose: nose tip relative to the head joint (15), metres,
# in head axes. Measured from the registered template; x asymmetry dropped.
HEAD_TO_NOSE = np.array((0., .013, .119))
# Fraction of the detected face box covered by other people's saved masks.
OCCLUSION_LIMIT = .5
MIN_DEPTH = .05
# Temporal weighting: zero-phase Hann low-pass radius, and hysteresis on the
# smoothed score relative to the best view of the frame.
WINDOW_S = .2
GATE_ON = .5
GATE_OFF = .25
# Side-specific channels favour cameras on that side of the face.
SIDE_GAIN = .8
SIDE_FLOOR = .1
# Assumption: MediaPipe '*Left' blendshapes follow ARKit and describe the
# subject's anatomical left. Not verified on multi-camera footage here; set to
# False to mirror the side weighting if footage shows the opposite.
MEDIAPIPE_LEFT_IS_SUBJECT_LEFT = True
# Movement directions of central features, not one side of the face.
NON_SIDED = frozenset(('jawLeft', 'jawRight', 'mouthLeft', 'mouthRight'))
GAZE_PREFIX = 'eyeLook'


def ramp(value, zero, full):
    """Smoothstep from 0 at ``zero`` to 1 at ``full`` (either order); NaN -> 0."""
    value = np.asarray(value, float)
    with np.errstate(invalid='ignore'):
        t = np.clip((value - zero)/(full - zero), 0., 1.)
    t = np.where(np.isfinite(t), t, 0.)
    return t*t*(3. - 2.*t)


def unit(vectors):
    vectors = np.asarray(vectors, float)
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(norm > 1e-9, vectors/norm, np.nan)


def facing_terms(head, rotations, center):
    """Facing score, lateral component and rotation availability per frame.

    ``head`` (F, 3) world head joint, ``rotations`` (F, 3, 3) global head
    rotation (NaN where unknown), ``center`` (3,) camera centre. Without a
    rotation the view counts as facing (1) and frontal (lateral 0).
    """
    rotations = np.asarray(rotations, float)
    direction = unit(np.asarray(center, float)[None] - np.asarray(head, float))
    known = np.isfinite(rotations).all(axis=(1, 2))
    with np.errstate(invalid='ignore'):
        cosine = np.einsum('ni,ni->n', rotations[:, :, 2], direction)
        lateral = np.einsum('ni,ni->n', rotations[:, :, 0], direction)
        angle = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
    facing = np.where(known, ramp(angle, FACING_LIMIT_DEG, FACING_FULL_DEG), 1.)
    lateral = np.where(known & np.isfinite(lateral), np.clip(lateral, -1., 1.), 0.)
    return facing, lateral, known


def size_score(width):
    return ramp(width, SIZE_MIN_PX, SIZE_FULL_PX)


def expected_nose(head, rotations):
    """World nose tip from the head joint and rotation, else the head joint."""
    head = np.asarray(head, float)
    offset = np.einsum('nij,j->ni', np.asarray(rotations, float), HEAD_TO_NOSE)
    return np.where(np.isfinite(offset).all(axis=1, keepdims=True), head + offset, head)


def project(points, world_to_camera, K):
    """Pixel positions of world points; NaN behind or at the camera."""
    matrix = np.asarray(world_to_camera, float)
    camera = np.asarray(points, float) @ matrix[:3, :3].T + matrix[:3, 3]
    depth = camera[:, 2]
    with np.errstate(invalid='ignore', divide='ignore'):
        uv = (camera @ np.asarray(K, float).T)[:, :2]/depth[:, None]
        uv[~(depth > MIN_DEPTH)] = np.nan
    return uv


def agreement_score(nose, expected, width):
    distance = np.linalg.norm(np.asarray(nose, float) - np.asarray(expected, float), axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = distance/np.asarray(width, float)
    return ramp(np.where(np.asarray(width, float) > 0, ratio, np.nan), AGREEMENT_LIMIT, AGREEMENT_FULL)


def occlusion_score(fraction):
    fraction = np.clip(np.nan_to_num(np.asarray(fraction, float)), 0., 1.)
    return np.where(fraction > OCCLUSION_LIMIT, 0., 1. - fraction)


def observation_score(facing, size, agreement, occlusion):
    score = np.asarray(facing, float)*size*agreement*occlusion
    return np.where(np.isfinite(score), np.clip(score, 0., 1.), 0.)


# Temporal weights ------------------------------------------------------------

def window(fps):
    radius = max(1, int(round(WINDOW_S*float(fps))))
    offsets = np.arange(-radius, radius + 1)
    return .5*(1. + np.cos(np.pi*offsets/(radius + 1)))


def lowpass(values, fps):
    """Zero-phase, edge-normalised Hann low-pass along the last axis."""
    values = np.asarray(values, float)
    frames = values.shape[-1]
    if not frames:
        return values.copy()
    kernel = window(fps)
    radius = len(kernel)//2
    norm = np.convolve(np.ones(frames), kernel)[radius:radius + frames]
    rows = values.reshape(-1, frames)
    smooth = np.array([np.convolve(row, kernel)[radius:radius + frames] for row in rows])
    return (smooth/norm).reshape(values.shape)


def hysteresis(smoothed):
    """Forward gate: on at >= GATE_ON of the best view, off below GATE_OFF."""
    smoothed = np.asarray(smoothed, float)
    views, frames = smoothed.shape
    gate = np.zeros((views, frames), bool)
    if not views:
        return gate
    best = smoothed.max(axis=0)
    state = np.zeros(views, bool)
    for frame in range(frames):
        top = best[frame]
        if top > 0:  # Keep the previous state through frames without any view.
            ratio = smoothed[:, frame]/top
            state = np.where(state, ratio >= GATE_OFF, ratio >= GATE_ON)
        gate[:, frame] = state
    return gate


def view_weights(scores, valid, fps):
    """Normalised (views, frames) weights; a view without a detection gets 0.

    weight = low-passed gate x valid x low-passed score. When no gated view is
    valid on a frame, the valid views are used by their smoothed scores.
    """
    valid = np.asarray(valid, bool)
    scores = np.where(valid, np.clip(np.nan_to_num(np.asarray(scores, float)), 0., 1.), 0.)
    smoothed = lowpass(scores, fps)
    faded = lowpass(hysteresis(smoothed).astype(float), fps)
    weights = faded*smoothed*valid
    seen = valid.any(axis=0)
    empty = seen & (weights.sum(axis=0) <= 0)
    weights[:, empty] = (smoothed*valid)[:, empty]
    empty = seen & (weights.sum(axis=0) <= 0)
    weights[:, empty] = valid[:, empty]
    total = weights.sum(axis=0)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)


# Fusion ----------------------------------------------------------------------

def channel_sides(channels):
    """+1 for the subject's left, -1 for the right, 0 for central channels."""
    sign = 1. if MEDIAPIPE_LEFT_IS_SUBJECT_LEFT else -1.
    sides = [0. if name in NON_SIDED else sign if name.endswith('Left')
             else -sign if name.endswith('Right') else 0. for name in channels]
    return np.asarray(sides)


def channel_weights(weights, facing, lateral, channels):
    """(views, frames, channels) weights normalised over views.

    Side channels scale each view's weight by 1 + SIDE_GAIN x side x lateral
    (at least SIDE_FLOOR). Gaze blendshapes are head-relative, so views are
    averaged without conversion; their side weights are multiplied by the
    squared facing score so the most frontal view dominates.
    """
    weights = np.asarray(weights, float)
    lateral = np.nan_to_num(np.asarray(lateral, float))
    facing = np.nan_to_num(np.asarray(facing, float))
    factor = np.maximum(1. + SIDE_GAIN*lateral[:, :, None]*channel_sides(channels), SIDE_FLOOR)
    result = weights[:, :, None]*factor
    gaze = np.array([name.startswith(GAZE_PREFIX) for name in channels], bool)
    if gaze.any():
        emphasis = result[:, :, gaze]*facing[:, :, None]**2
        result[:, :, gaze] = np.where(emphasis.sum(axis=0, keepdims=True) > 0, emphasis, result[:, :, gaze])
    total = result.sum(axis=0, keepdims=True)
    return np.divide(result, total, out=np.zeros_like(result), where=total > 0)


def fuse(values, weights, facing, lateral, channels):
    """Weighted per-frame average of per-view channel values (frames, channels)."""
    combined = channel_weights(weights, facing, lateral, channels)
    return np.einsum('vfc,vfc->fc', combined, np.asarray(values, float))
