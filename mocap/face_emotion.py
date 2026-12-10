"""Rule-of-thumb expression labels from ARKit blendshape weights.

This is a documented rule of thumb, not a trained model. It describes visible
facial movement (smiling, raised brows, frowning, ...) from the 52 tracked
channels, not what a person feels. Fear is not offered: with these channels a
fearful face (raised inner brows, wide eyes, open mouth) cannot be told apart
from surprise. Numpy only; no Qt, files or MediaPipe.
"""
from dataclasses import dataclass

import numpy as np

EMOTION_VERSION = 1
NAME = f'rule_of_thumb_v{EMOTION_VERSION}'
LABELS = ('neutral', 'happy', 'surprised', 'sad', 'angry', 'disgusted')
# Scores are low-passed over about +/- WINDOW_S seconds before labelling.
WINDOW_S = .15
# A label turns on at ON and stays until its score drops below OFF, or another
# label (itself at ON or above) beats it by MARGIN.
ON = .35
OFF = .25
MARGIN = .05
# Readout: up to TOP channels at STRONG or above; gaze and tongue are left out.
STRONG = .15
TOP = 3
EXCLUDED_PREFIXES = ('eyeLook', 'tongueOut')
# Shown wherever the labels are displayed (viewport readout, Face timeline row).
ESTIMATE_NOTE = ('A rule-of-thumb estimate of the visible expression from the tracked channels, '
                 'not a measurement of what the person feels.')


def emotion_scores(values, channels):
    """Scores in [0, 1] for LABELS[1:] from (..., channels) weights.

    Left and right channels are averaged:
    happy = .75 mouthSmile + .25 cheekSquint;
    surprised = .35 browInnerUp + .25 browOuterUp + .25 eyeWide + .15 jawOpen;
    sad = .6 mouthFrown + .4 browInnerUp x (1 - browOuterUp);
    angry = .5 browDown + .2 noseSneer + .15 mouthPress + .15 eyeSquint;
    disgusted = .5 noseSneer + .35 mouthUpperUp + .15 browDown.
    """
    values = np.asarray(values, float)
    index = {name: i for i, name in enumerate(channels)}

    def channel(base):
        if base in index:
            return values[..., index[base]]
        return (values[..., index[base + 'Left']] + values[..., index[base + 'Right']])/2

    smile, cheek = channel('mouthSmile'), channel('cheekSquint')
    inner, outer, wide, jaw = channel('browInnerUp'), channel('browOuterUp'), channel('eyeWide'), channel('jawOpen')
    frown, down, sneer = channel('mouthFrown'), channel('browDown'), channel('noseSneer')
    press, squint, upper = channel('mouthPress'), channel('eyeSquint'), channel('mouthUpperUp')
    scores = (.75*smile + .25*cheek,
              .35*inner + .25*outer + .25*wide + .15*jaw,
              .6*frown + .4*inner*(1. - outer),
              .5*down + .2*sneer + .15*press + .15*squint,
              .5*sneer + .35*upper + .15*down)
    return np.clip(np.stack(scores, axis=-1), 0., 1.)


def smooth_scores(scores, present, fps):
    """Zero-phase Hann low-pass over present frames only, edge- and gap-normalised."""
    scores = np.asarray(scores, float)
    present = np.asarray(present, bool)
    frames = len(present)
    radius = max(1, int(round(WINDOW_S*float(fps))))
    kernel = .5*(1. + np.cos(np.pi*np.arange(-radius, radius + 1)/(radius + 1)))
    weight = np.convolve(present.astype(float), kernel)[radius:radius + frames]
    result = np.full(scores.shape, np.nan)
    for column in range(scores.shape[1]):
        total = np.convolve(np.where(present, scores[:, column], 0.), kernel)[radius:radius + frames]
        result[:, column] = np.divide(total, weight, out=np.full(frames, np.nan), where=weight > 0)
    return result


def sequence_labels(values, channels, fps):
    """Per-frame label index into LABELS (-1 without a value) and its score.

    ``values`` is (frames, channels) with NaN rows for frames without a value.
    The score is the smoothed score of the label; for neutral it is
    1 - the highest smoothed emotion score.
    """
    values = np.asarray(values, float)
    frames = len(values)
    present = np.isfinite(values).all(axis=1) if frames else np.zeros(0, bool)
    raw = np.zeros((frames, len(LABELS) - 1))
    if present.any():
        raw[present] = emotion_scores(values[present], channels)
    smooth = smooth_scores(raw, present, fps)
    labels = np.full(frames, -1, np.int8)
    scores = np.full(frames, np.nan, np.float32)
    current = 0
    for frame in np.flatnonzero(present):
        score = smooth[frame]
        best = int(np.argmax(score))
        if current:
            own = score[current - 1]
            if own < OFF:
                current = 0
            elif best + 1 != current and score[best] >= ON and score[best] >= own + MARGIN:
                current = best + 1
        if not current and score[best] >= ON:
            current = best + 1
        labels[frame] = current
        scores[frame] = score[current - 1] if current else 1. - score.max()
    return labels, scores


def excluded(channels):
    return np.array([name.startswith(EXCLUDED_PREFIXES) for name in channels], bool)


def strongest(values, channels, count=TOP, minimum=STRONG):
    """Up to ``count`` (channel, value) pairs at ``minimum`` or above, strongest first."""
    skip = excluded(channels)
    pairs = [(name, float(value)) for name, value, out in zip(channels, values, skip)
             if not out and np.isfinite(value) and value >= minimum]
    return sorted(pairs, key=lambda pair: -pair[1])[:count]


@dataclass(frozen=True)
class ExpressionTrack:
    """Per-frame readout data of one person on the capture timeline."""
    labels: np.ndarray       # (frames,) int8 index into LABELS, -1 without a value
    scores: np.ndarray       # (frames,) float32
    top_index: np.ndarray    # (frames, TOP) int16 channel index, -1 when unused
    top_value: np.ndarray    # (frames, TOP) float32


def expression_track(values, valid, channels, fps):
    values = np.where(np.asarray(valid, bool)[:, None], np.asarray(values, float), np.nan)
    labels, scores = sequence_labels(values, channels, fps)
    ranked = np.where(excluded(channels)[None] | ~np.isfinite(values), -np.inf, values)
    order = np.argsort(-ranked, axis=1, kind='stable')[:, :TOP]
    top = np.take_along_axis(ranked, order, axis=1)
    keep = top >= STRONG
    return ExpressionTrack(labels, scores, np.where(keep, order, -1).astype(np.int16),
                           np.where(keep, top, 0.).astype(np.float32))


def archive_expressions(archive, cancelled=None):
    """One ExpressionTrack per archive slot, from its (prepared) values."""
    fps = float(archive.info['fps'])
    tracks = []
    for slot, valid in enumerate(archive.valid):
        if cancelled is not None and cancelled():
            raise InterruptedError('Face expression labelling cancelled.')
        tracks.append(expression_track(archive.values[slot], valid, archive.channels, fps))
    return tracks


def readout(track, sample, channels):
    """Readout text for one capture sample, e.g. 'surprised · browInnerUp 0.72'."""
    label = int(track.labels[sample])
    parts = [LABELS[label] if label >= 0 else 'no expression']
    parts += [f'{channels[index]} {value:.2f}' for index, value in zip(track.top_index[sample], track.top_value[sample])
              if index >= 0]
    return ' · '.join(parts)
