"""Shared options for exporting facial expression tracks beside motion files."""
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QWidget


class FaceExportControls(QWidget):
    def __init__(self, parent=None, shape_keys=False):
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
        layout.addStretch(1)

    def options(self):
        return dict(export_face=self.checkbox.isChecked(), face_format=self.format.currentData(),
                    smooth_face=self.smooth.isChecked())

    def controls(self):
        # Remembered by the export windows under the same names as options().
        return dict(export_face=self.checkbox, face_format=self.format, smooth_face=self.smooth)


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
