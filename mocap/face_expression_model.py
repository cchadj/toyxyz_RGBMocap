"""Optional trained expression classifier for Track Face (the Expression Model option).

HSEmotion / EmotiEffLib ``enet_b0_8_va_mtl``: an EfficientNet-B0 trained on
AffectNet that outputs eight expression class logits, then valence and
arousal. The face crop follows the authors' MediaPipe demo: the tight box of
all face landmarks, clipped to the image and truncated to integers, not
squared, resized straight to the input size. Preprocessing follows their ONNX
recognizer: RGB, /255, ImageNet mean and standard deviation, NCHW float32.

Numpy only; the face worker passes OpenCV in. Everything that touches
OpenCV's DNN module is ``load_classifier`` and ``OpenCvClassifier``, so tests
inject a fake classifier and the backend can be swapped without touching the
crop, preprocessing, recording or fusion. No Qt, files or MediaPipe here.
"""
import numpy as np

NAME = 'hsemotion_enet_b0_8_va_mtl'
FILE = 'enet_b0_8_va_mtl.onnx'
# Class logits in model output order; valence and arousal follow them.
CLASSES = ('Anger', 'Contempt', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness', 'Surprise')
OUTPUTS = len(CLASSES) + 2
# The model's single input ('input') takes this square size.
INPUT_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# A judgement call, not a measured limit: a face box under 24 source pixels on
# a side is mostly upscaled blur at 224 x 224, so it is not classified. The
# camera fusion's size score rejects faces of that width for the same reason.
MIN_CROP_PX = 24


def crop_box(points, width, height):
    """(left, top, right, bottom) of the landmarks' tight box in a width x height image.

    ``points`` are landmark pixels (N, 2 or more) in that image. The min/max
    box is clipped to the image and truncated to integers, as in the authors'
    demo. None for non-finite points or a side under MIN_CROP_PX.
    """
    xy = np.asarray(points, float)[:, :2]
    if not len(xy) or not np.isfinite(xy).all():
        return None
    left, top = int(max(0., xy[:, 0].min())), int(max(0., xy[:, 1].min()))
    right, bottom = int(min(float(width), xy[:, 0].max())), int(min(float(height), xy[:, 1].max()))
    if min(right - left, bottom - top) < MIN_CROP_PX:
        return None
    return left, top, right, bottom


def preprocess(patch, cv2):
    """(1, 3, INPUT_SIZE, INPUT_SIZE) float32 input from a BGR uint8 face crop."""
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    scaled = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE))/255.
    normalised = (scaled - np.asarray(MEAN))/np.asarray(STD)
    return np.ascontiguousarray(normalised.transpose(2, 0, 1)[None], dtype=np.float32)


def softmax(logits):
    logits = np.asarray(logits, float)
    exponent = np.exp(logits - logits.max())
    return exponent/exponent.sum()


def classify_face(image, points, classifier, cv2):
    """(probabilities in CLASSES order, (valence, arousal)) of one face, or None when skipped.

    ``image`` is the decoded BGR frame and ``points`` the face's landmark
    pixels in it. Small crops and non-finite outputs are skipped; an output of
    the wrong size means a different model and raises.
    """
    box = crop_box(points, image.shape[1], image.shape[0])
    if box is None:
        return None
    left, top, right, bottom = box
    output = np.asarray(classifier(preprocess(image[top:bottom, left:right], cv2)), float).reshape(-1)
    if output.size != OUTPUTS:
        raise ValueError(f'The Expression Model returned {output.size} values instead of {OUTPUTS}.')
    if not np.isfinite(output).all():
        return None
    return softmax(output[:len(CLASSES)]), output[len(CLASSES):]


class ExpressionRecorder:
    """Classifier output of one clip, per person slot and frame.

    ``face_capture.track_clip`` calls ``record`` for each accepted detection
    with the frame it already decoded; one crop is classified at a time.
    """

    def __init__(self, classifier, people, frames, cv2):
        self.classifier, self.cv2 = classifier, cv2
        self.probabilities = np.zeros((people, frames, len(CLASSES)), np.float32)
        self.valence_arousal = np.zeros((people, frames, 2), np.float32)
        self.classified = np.zeros((people, frames), bool)

    def record(self, slot, frame, image, points):
        result = classify_face(image, points, self.classifier, self.cv2)
        if result is not None:
            self.probabilities[slot, frame], self.valence_arousal[slot, frame] = result
            self.classified[slot, frame] = True


def fuse_views(probabilities, valence_arousal, classified, weights):
    """One person's classifier output combined over camera views, frame by frame.

    ``probabilities`` (views, frames, classes), ``valence_arousal`` (views,
    frames, 2), ``classified`` (views, frames) and ``weights`` (views, frames),
    the normalised expression weights that fuse the channel values. Each frame
    combines the views classified there by those weights, renormalised. A frame
    whose classified views all have zero weight stays unclassified. Returns
    (probabilities, valence_arousal, classified).
    """
    classified = np.asarray(classified, bool)
    share = np.where(classified, np.clip(np.nan_to_num(np.asarray(weights, float)), 0., None), 0.)
    total = share.sum(axis=0)
    share = np.divide(share, total, out=np.zeros_like(share), where=total > 0)
    fused = np.einsum('vf,vfc->fc', share, np.asarray(probabilities, float))
    affect = np.einsum('vf,vfc->fc', share, np.asarray(valence_arousal, float))
    return fused.astype(np.float32), affect.astype(np.float32), total > 0


class OpenCvClassifier:
    """OpenCV DNN backend: one input blob in, the model's output values out."""

    def __init__(self, net):
        self.net = net

    def __call__(self, blob):
        self.net.setInput(blob)
        return self.net.forward()


def load_classifier(path, cv2):
    """Classifier from the verified ONNX file, checked with one blank input.

    OpenCV DNN's default backend and target run on the CPU, with the thread
    count the worker sets for OpenCV.
    """
    advice = ' Untick Expression Model to track faces without it.'
    try:
        classifier = OpenCvClassifier(cv2.dnn.readNetFromONNX(str(path)))
        size = np.asarray(classifier(np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), np.float32))).size
    except Exception as error:
        raise RuntimeError(f'OpenCV could not run the Expression Model ({error}).' + advice) from error
    if size != OUTPUTS:
        raise RuntimeError(f'The Expression Model returned {size} values instead of {OUTPUTS}.' + advice)
    return classifier
