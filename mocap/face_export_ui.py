"""Shared options for exporting facial expression tracks beside motion files."""
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QWidget


class FaceExportControls(QWidget):
    def __init__(self, parent=None, shape_keys=False, emotion=False):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.checkbox = QCheckBox('Export Face')
        self.checkbox.setToolTip('Save ARKit-style expressions from the source person beside the motion file.')
        layout.addWidget(self.checkbox)
        self.format = QComboBox()
        self.format.addItem('RGB MoCap Face (.txt)', 'txt')
        self.format.addItem('Unreal Live Link Face (.csv)', 'livelink_csv')
        if shape_keys:
            self.format.addItem('Character shape keys (FBX)', 'shape_keys')
        self.format.setAccessibleName('Face export format')
        self.format.setToolTip('TXT includes tracking status and source timing. Unreal CSV is imported as a Level Sequence.'
                               + (' Character shape keys animates the character\'s shape keys named after the 52 ARKit channels inside the FBX.' if shape_keys else ''))
        self.format.hide()
        self.checkbox.toggled.connect(self.format.setVisible)
        layout.addWidget(self.format, 1)
        self.smooth = QCheckBox('Smooth Face')
        self.smooth.setChecked(True)
        self.smooth.setToolTip('Reduce expression jitter using channel-specific One Euro filtering. Uncheck to export unsmoothed values. Saved neutral-face calibration still applies.')
        self.smooth.hide()
        self.checkbox.toggled.connect(self.smooth.setVisible)
        layout.addWidget(self.smooth)
        # Source export only: emotion columns in the TXT file, off unless asked for.
        self.emotion = None
        if emotion:
            self.emotion = QCheckBox('Emotion labels')
            self.emotion.setToolTip('Add emotion and emotion_score columns to the TXT file: a rough rule-of-thumb '
                                    'label (neutral, happy, surprised, sad, angry or disgusted) of the visible '
                                    'expression from the exported channels. Faces tracked with Expression Model '
                                    'get that model’s label and probability instead, as in the readout. Not a '
                                    'measurement of what the person feels. Not remembered.')
            self.emotion.hide()
            self.checkbox.toggled.connect(self.update_emotion)
            self.format.currentIndexChanged.connect(self.update_emotion)
            layout.addWidget(self.emotion)
        layout.addStretch(1)

    def update_emotion(self, *_):
        self.emotion.setVisible(self.checkbox.isChecked() and self.format.currentData() == 'txt')

    def options(self):
        options = dict(export_face=self.checkbox.isChecked(), face_format=self.format.currentData(),
                       smooth_face=self.smooth.isChecked())
        if (self.emotion is not None and self.emotion.isChecked() and options['export_face']
                and options['face_format'] == 'txt'):
            options['face_emotion'] = True
        return options

    def controls(self):
        # Remembered by the export windows under the same names as options().
        return dict(export_face=self.checkbox, face_format=self.format, smooth_face=self.smooth)

    def reset_controls(self):
        # Reset by Defaults but never remembered, like the box option.
        return {} if self.emotion is None else dict(face_emotion=self.emotion)


class BoxExportControls(QWidget):
    """Source-export option for per-frame body and face bounding boxes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.checkbox = QCheckBox('Export Boxes')
        self.checkbox.setToolTip('Save per-frame body and face bounding boxes for each camera and person '
                                 'beside the motion file, in original video pixels. Uses saved tracking, '
                                 'masks and cameras; no detection is run.')
        layout.addWidget(self.checkbox)
        self.format = QComboBox()
        self.format.addItem('JSON (.json)', 'json')
        self.format.addItem('JSON + CSV', 'json_csv')
        self.format.setAccessibleName('Bounding-box export format')
        self.format.setToolTip('JSON includes the file header and camera sizes. CSV adds one row per box record.')
        self.format.hide()
        self.checkbox.toggled.connect(self.format.setVisible)
        layout.addWidget(self.format)
        layout.addStretch(1)

    def options(self):
        # Nothing is added to the export request unless box files were asked for.
        if not self.checkbox.isChecked():
            return {}
        return dict(export_boxes=True, boxes_format=self.format.currentData())

    def controls(self):
        # Reset by Defaults; never remembered, so box files are written only when asked for in this window.
        return dict(export_boxes=self.checkbox, boxes_format=self.format)
