"""Timeline frames to rule-of-thumb expression labels for the Face timeline row.

Pure numpy, no Qt or file access. The mapping repeats, vectorised, the steps
the viewport readout takes for one frame: ``PeopleScene.take_at`` for People
scenes, then ``FaceArchive.resolve`` and the held capture sample, so every
timeline frame gets the label the readout shows there.
"""
import numpy as np

from .face_emotion import LABELS

# One row per label, in LABELS order: (label, dark-theme colour, light-theme colour, hatched).
# Four hues were checked for colour-blind separation on the #242424 track surface; disgusted
# shares angry's red and differs by its diagonal hatch. Neutral is a translucent gray.
EXPRESSION_STYLES = (
    ('neutral', '#888888', '#888888', False),
    ('happy', '#d28e05', '#f2a600', False),
    ('surprised', '#00a888', '#00b894', False),
    ('sad', '#338ced', '#257de0', False),
    ('angry', '#e5484d', '#ec4647', False),
    ('disgusted', '#e5484d', '#ec4647', True),
)
NEUTRAL_ALPHA = 70
# The hatched fill sits on a light tint of its own colour, so it still reads as red when zoomed out.
HATCH_TINT_ALPHA = 60
# Near-black ink for words on the solid emotion fills, in both themes.
SOLID_INK = '#141414'


def frame_at(take, seconds):
    """Vectorised ``SceneTake.frame_at``: (take frame, present) per time."""
    value = (np.asarray(seconds, float) - take.start)*take.fps
    present = ~(value < -1e-6) & ~(value >= take.frames - 1e-6)
    return np.maximum(0, np.floor(value + 1e-6)).astype(np.int64), present


def scene_take_frames(seconds, spans, preferred=None):
    """Vectorised ``PeopleScene.take_at`` for one person.

    ``spans`` is that person's ``PeopleScene.spans`` list of (first, end, take);
    ``preferred`` the displayed take when it belongs to the same person.
    Returns (owner, frame, takes): an index into ``takes`` per time (-1 without
    a take) and the take frame.
    """
    seconds = np.asarray(seconds, float)
    owner = np.full(len(seconds), -1, np.int64)
    frame = np.zeros(len(seconds), np.int64)
    takes = []

    def index_of(take):
        for number, known in enumerate(takes):
            if known is take:
                return number
        takes.append(take)
        return len(takes) - 1
    if spans:
        starts = np.array([span[0] for span in spans], float)
        slot = np.searchsorted(starts, seconds + 1e-7, side='right') - 1
        for number, (first, end, take) in enumerate(spans):
            inside = (slot == number) & (first - 1e-7 <= seconds) & (seconds < end - 1e-7)
            if not inside.any():
                continue
            frames, present = frame_at(take, seconds[inside])
            chosen = np.flatnonzero(inside)[present]
            owner[chosen], frame[chosen] = index_of(take), frames[present]
    if preferred is not None:
        frames, present = frame_at(preferred, seconds)
        if present.any():
            owner[present], frame[present] = index_of(preferred), frames[present]
    return owner, frame, takes


def capture_indices(start, fps, frames, info):
    """Vectorised ``FaceArchive.resolve`` capture index of take frames."""
    now = float(start) + np.asarray(frames, np.int64)/float(fps)
    return np.round((now - info['start'])*info['fps']).astype(np.int64)


def frame_labels(labels, held, indices, present=None):
    """Label index per timeline frame (-1 without face data) and whether it is held.

    ``labels`` and ``held`` are one person's ``ExpressionTrack.labels`` and
    ``FaceArchive.held`` rows; ``indices`` the capture index of each frame.
    """
    indices = np.asarray(indices, np.int64)
    present = np.ones(len(indices), bool) if present is None else np.asarray(present, bool)
    inside = present & (indices >= 0) & (indices < len(held))
    sample = np.full(len(indices), -1, np.int64)
    sample[inside] = np.asarray(held)[indices[inside]]
    result = np.full(len(indices), -1, np.int8)
    known = sample >= 0
    result[known] = np.asarray(labels)[sample[known]]
    return result, known & (sample != indices)


def single_video_labels(track, held, count, state, info):
    """Labels for frames 0..count-1 of one prepared video (``state`` is its manifest)."""
    return frame_labels(track.labels, held, capture_indices(state['start'], state['fps'], np.arange(count), info))


def scene_labels(track, held, count, offset, fps, spans, info, preferred=None):
    """Labels for frames 0..count-1 of a People scene timeline starting at ``offset`` seconds."""
    seconds = offset + np.arange(count)/fps
    owner, frames, takes = scene_take_frames(seconds, spans, preferred)
    indices = np.full(count, -1, np.int64)
    for number, take in enumerate(takes):
        mine = owner == number
        indices[mine] = capture_indices(take.start, take.fps, frames[mine], info)
    return frame_labels(track.labels, held, indices, owner >= 0)


def segments(labels, held):
    """Runs (first, end_exclusive, label, held) of frames with a label; gaps are left out."""
    labels, held = np.asarray(labels), np.asarray(held, bool)
    if not len(labels):
        return ()
    change = np.flatnonzero((labels[1:] != labels[:-1]) | (held[1:] != held[:-1])) + 1
    bounds = np.r_[0, change, len(labels)]
    return tuple((int(first), int(end), LABELS[labels[first]], bool(held[first]))
                 for first, end in zip(bounds[:-1], bounds[1:]) if labels[first] >= 0)
