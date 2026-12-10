"""Timeline frames to capture samples and expression labels for the Face timeline row.

Pure numpy, no Qt or file access. The mapping repeats, vectorised, the steps
the viewport readout takes for one frame: ``PeopleScene.take_at`` for People
scenes, then ``FaceArchive.resolve`` and the held capture sample, so every
timeline frame gets the sample and label the readout shows there.
"""
import re

import numpy as np

# One row per label: (label, dark-theme colour, light-theme colour, hatched). The rule-of-thumb
# labels in face_emotion.LABELS order, then the Expression Model's other labels in its order.
# Four hues were checked for colour-blind separation on the #242424 track surface and a fifth
# fails, so a second label of a hue is the hatched one: disgusted shares angry's red,
# contemptuous happy's yellow and fearful surprised's aqua. Neutral is a translucent gray.
EXPRESSION_STYLES = (
    ('neutral', '#888888', '#888888', False),
    ('happy', '#d28e05', '#f2a600', False),
    ('surprised', '#00a888', '#00b894', False),
    ('sad', '#338ced', '#257de0', False),
    ('angry', '#e5484d', '#ec4647', False),
    ('disgusted', '#e5484d', '#ec4647', True),
    ('contemptuous', '#d28e05', '#f2a600', True),
    ('fearful', '#00a888', '#00b894', True),
)
NEUTRAL_ALPHA = 70
# The hatched fill sits on a light tint of its own colour, so it still reads as red when zoomed out.
HATCH_TINT_ALPHA = 60
# Near-black ink for words on the solid emotion fills, in both themes.
SOLID_INK = '#141414'
# Channel graphs under the Face row: one hue for every channel (dark, light), its area fill
# alpha, and the faint gridline at 0.5.
CHANNEL_LINE = ('#338ced', '#257de0')
CHANNEL_FILL_ALPHA = 26
CHANNEL_GRID = ('#303030', '#e7e7e7')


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


def frame_samples(held, indices, present=None):
    """Held capture sample per timeline frame (-1 without face data) and whether it is held.

    ``held`` is one person's ``FaceArchive.held`` row; ``indices`` the capture
    index of each frame. The Face row's labels and its channel graphs both read
    these samples, so they always show the same capture frame.
    """
    indices = np.asarray(indices, np.int64)
    present = np.ones(len(indices), bool) if present is None else np.asarray(present, bool)
    inside = present & (indices >= 0) & (indices < len(held))
    sample = np.full(len(indices), -1, np.int64)
    sample[inside] = np.asarray(held)[indices[inside]]
    return sample, (sample >= 0) & (sample != indices)


def sample_labels(labels, samples):
    """Label index of each sample (-1 where the sample is -1)."""
    samples = np.asarray(samples, np.int64)
    result = np.full(len(samples), -1, np.int8)
    known = samples >= 0
    result[known] = np.asarray(labels)[samples[known]]
    return result


def frame_labels(labels, held, indices, present=None):
    """Label index per timeline frame (-1 without face data) and whether it is held.

    ``labels`` and ``held`` are one person's ``ExpressionTrack.labels`` and
    ``FaceArchive.held`` rows; ``indices`` the capture index of each frame.
    """
    samples, is_held = frame_samples(held, indices, present)
    return sample_labels(labels, samples), is_held


def single_video_samples(held, count, state, info):
    """Samples for frames 0..count-1 of one prepared video (``state`` is its manifest)."""
    return frame_samples(held, capture_indices(state['start'], state['fps'], np.arange(count), info))


def scene_samples(held, count, offset, fps, spans, info, preferred=None):
    """Samples for frames 0..count-1 of a People scene timeline starting at ``offset`` seconds."""
    seconds = offset + np.arange(count)/fps
    owner, frames, takes = scene_take_frames(seconds, spans, preferred)
    indices = np.full(count, -1, np.int64)
    for number, take in enumerate(takes):
        mine = owner == number
        indices[mine] = capture_indices(take.start, take.fps, frames[mine], info)
    return frame_samples(held, indices, owner >= 0)


def single_video_labels(track, held, count, state, info):
    """Labels for frames 0..count-1 of one prepared video (``state`` is its manifest)."""
    samples, is_held = single_video_samples(held, count, state, info)
    return sample_labels(track.labels, samples), is_held


def scene_labels(track, held, count, offset, fps, spans, info, preferred=None):
    """Labels for frames 0..count-1 of a People scene timeline starting at ``offset`` seconds."""
    samples, is_held = scene_samples(held, count, offset, fps, spans, info, preferred)
    return sample_labels(track.labels, samples), is_held


def segments(labels, held, names):
    """Runs (first, end_exclusive, label, held) of frames with a label; gaps are left out.

    ``names`` are the label names the indices refer to (``ExpressionTrack.names``).
    """
    labels, held = np.asarray(labels), np.asarray(held, bool)
    if not len(labels):
        return ()
    change = np.flatnonzero((labels[1:] != labels[:-1]) | (held[1:] != held[:-1])) + 1
    bounds = np.r_[0, change, len(labels)]
    return tuple((int(first), int(end), names[labels[first]], bool(held[first]))
                 for first, end in zip(bounds[:-1], bounds[1:]) if labels[first] >= 0)


def channel_region(name):
    """Face region of an ARKit channel name: its lowercase prefix (brow, cheek, eye, jaw, mouth, nose, tongue)."""
    return re.match('[a-z]*', name).group()


def column_extents(columns, values, held):
    """Min and max per pixel column of a channel graph that shows more frames than pixels.

    ``columns`` is the nondecreasing pixel column of each frame with face data,
    ``values`` (frames, rows) their values and ``held`` whether each frame is
    held. Returns (column, low, high, all_held), one entry per occupied column.
    """
    columns = np.asarray(columns, np.int64)
    if not len(columns):
        empty = np.zeros((0,) + np.shape(values)[1:])
        return columns, empty, empty, np.zeros(0, bool)
    starts = np.flatnonzero(np.r_[True, columns[1:] != columns[:-1]])
    return (columns[starts], np.minimum.reduceat(values, starts), np.maximum.reduceat(values, starts),
            np.logical_and.reduceat(np.asarray(held, bool), starts))
