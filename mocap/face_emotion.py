"""Expression labels: a rule of thumb from ARKit blendshape weights, or the Expression Model's output.

The rule is documented, not a trained model. It describes visible facial
movement (smiling, raised brows, frowning, ...) from the 52 tracked channels,
not what a person feels. Fear is not offered: with these channels a fearful
face (raised inner brows, wide eyes, open mouth) cannot be told apart from
surprise. A capture made with the Expression Model option is labelled from
that trained classifier's per-frame probabilities instead
(``face_expression_model``). Numpy only; no Qt, files or MediaPipe.
"""
from dataclasses import dataclass

import numpy as np

from .face_expression_model import NAME as MODEL_NAME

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
# Expression Model: app label names in the model's class order
# (face_expression_model.CLASSES), and its note in place of ESTIMATE_NOTE.
MODEL_LABELS = ('angry', 'contemptuous', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised')
MODEL_NOTE = ('A trained model’s estimate of the visible expression from the face image, right about two times '
              'in three on a hard benchmark, not a measurement of what the person feels.')


def estimate_note(method=NAME):
    """The note shown with labels of this method (``ExpressionTrack.method``)."""
    return MODEL_NOTE if method == MODEL_NAME else ESTIMATE_NOTE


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


def model_labels(probabilities, classified, fps):
    """Expression Model label index into MODEL_LABELS per frame (-1 where not classified) and its score.

    ``probabilities`` is (frames, classes) in model order. They are low-passed
    like the rule's scores, over classified frames only. Each classified frame
    takes the label with the highest smoothed probability, but the current
    label changes only when another one beats it by MARGIN; the current label
    carries across unclassified frames, which get none. The score is the
    smoothed probability of the label.
    """
    classified = np.asarray(classified, bool)
    smooth = smooth_scores(np.where(classified[:, None], np.asarray(probabilities, float), 0.), classified, fps)
    labels = np.full(len(classified), -1, np.int8)
    scores = np.full(len(classified), np.nan, np.float32)
    current = -1
    for frame in np.flatnonzero(classified):
        score = smooth[frame]
        best = int(np.argmax(score))
        if current < 0 or (best != current and score[best] >= score[current] + MARGIN):
            current = best
        labels[frame], scores[frame] = current, score[current]
    return labels, scores


def has_model(archive):
    """Whether a face archive holds Expression Model output."""
    return getattr(archive, 'expression_probabilities', None) is not None


def archive_method(archive):
    """Labelling method of an archive's expressions; the rule without an archive."""
    return MODEL_NAME if has_model(archive) else NAME


def archive_model_labels(archive, slot):
    """``model_labels`` of one archive slot on capture frames, as the readout and timeline use them."""
    return model_labels(archive.expression_probabilities[slot], archive.expression_classified[slot],
                        float(archive.info['fps']))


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
    labels: np.ndarray       # (frames,) int8 index into names, -1 without a label
    scores: np.ndarray       # (frames,) float32
    top_index: np.ndarray    # (frames, TOP) int16 channel index, -1 when unused
    top_value: np.ndarray    # (frames, TOP) float32
    names: tuple = LABELS    # label names the indices refer to: LABELS or MODEL_LABELS
    method: str = NAME       # NAME or MODEL_NAME; see estimate_note


def expression_track(values, valid, channels, fps, model=None):
    """Labels and strongest channels of one person; ``model`` is (probabilities, classified) of the
    Expression Model, whose labels then replace the rule's."""
    values = np.where(np.asarray(valid, bool)[:, None], np.asarray(values, float), np.nan)
    if model is None:
        labels, scores = sequence_labels(values, channels, fps)
        names, method = LABELS, NAME
    else:
        labels, scores = model_labels(*model, fps)
        names, method = MODEL_LABELS, MODEL_NAME
    ranked = np.where(excluded(channels)[None] | ~np.isfinite(values), -np.inf, values)
    order = np.argsort(-ranked, axis=1, kind='stable')[:, :TOP]
    top = np.take_along_axis(ranked, order, axis=1)
    keep = top >= STRONG
    return ExpressionTrack(labels, scores, np.where(keep, order, -1).astype(np.int16),
                           np.where(keep, top, 0.).astype(np.float32), names, method)


def archive_expressions(archive, cancelled=None):
    """One ExpressionTrack per archive slot, from its (prepared) values.

    An archive with Expression Model output is labelled by the model for every
    slot; others by the rule of thumb.
    """
    fps = float(archive.info['fps'])
    model = has_model(archive)
    tracks = []
    for slot, valid in enumerate(archive.valid):
        if cancelled is not None and cancelled():
            raise InterruptedError('Face expression labelling cancelled.')
        output = (archive.expression_probabilities[slot], archive.expression_classified[slot]) if model else None
        tracks.append(expression_track(archive.values[slot], valid, archive.channels, fps, output))
    return tracks


def readout(track, sample, channels):
    """Readout text for one capture sample, e.g. 'surprised · browInnerUp 0.72'.

    Expression Model labels carry their smoothed probability as a whole
    percentage, e.g. 'happy 71% · mouthSmileLeft 0.80'; a detected face the
    model did not classify reads 'no label'.
    """
    label = int(track.labels[sample])
    if track.method == MODEL_NAME:
        head = f'{track.names[label]} {100*float(track.scores[sample]):.0f}%' if label >= 0 else 'no label'
    else:
        head = track.names[label] if label >= 0 else 'no expression'
    parts = [head]
    parts += [f'{channels[index]} {value:.2f}' for index, value in zip(track.top_index[sample], track.top_value[sample])
              if index >= 0]
    return ' · '.join(parts)
