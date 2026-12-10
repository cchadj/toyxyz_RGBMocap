"""Expression Model in the GUI: the Track Face option, readout, Face timeline row and export agreement; offscreen Qt."""
import io
import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from mocap import face_timeline
from mocap.face_data import FaceArchive, manifest
from mocap.face_emotion import ESTIMATE_NOTE, MODEL_LABELS, MODEL_NAME, MODEL_NOTE, NAME
from mocap.face_smoothing import prepare_archive
from mocap.face_ui import FACE_OPTION_BOXES, READOUT_LEAD
from mocap.theme import theme_color
from mocap.timeline_editor import FACE_ROW_TIP, MODEL_ROW_TIP, TimelineSlider
from test_face_emotion import project
from test_face_expression_model import model_project
from test_face_readout_gui import Host, Temporary

APP = QApplication.instance() or QApplication([])


def head(text):
    """(label or None, percent or None, held) from a readout text; None for 'Face: no detection yet'."""
    if text == 'Face: no detection yet':
        return None
    held = text.startswith('held from ')
    first = text.split(' · ')[1 if held else 0]
    if first == 'no label':
        return None, None, held
    label, percent = first.rsplit(' ', 1)
    return label, int(percent.rstrip('%')), held


class OptionTest(Temporary):
    def window(self):
        from mocap.gui import MainWindow
        window = MainWindow()
        self.jobs = []
        starts = patch.object(window, 'start_jobs', side_effect=self.jobs.append)
        starts.start()
        self.addCleanup(starts.stop)

        def close():
            window.close_face_playback()
            window.close()
            window.deleteLater()
            APP.processEvents()
        self.addCleanup(close)
        return window

    def test_checkbox_beside_jaw_from_lips(self):
        window = self.window()
        box = window.face_expression_model
        self.assertEqual(box.text(), 'Expression Model')
        self.assertFalse(box.isChecked())
        self.assertIs(box.parentWidget(), window.face_options_panel)
        layout = window.face_options_panel.layout()
        self.assertEqual(layout.indexOf(box), layout.indexOf(window.face_jaw) + 1)
        for words in ('trained classifier', '16 MB', 'Off by default.', 'Changing it tracks faces again.'):
            self.assertIn(words, box.toolTip())
        self.assertIn(('expression_model', 'face_expression_model'), FACE_OPTION_BOXES)
        self.assertIs(window.selected_face_options()['expression_model'], False)
        window.restore_face_options({'expression_model': True})
        self.assertTrue(box.isChecked())
        self.assertEqual(self.jobs, [])  # restoring starts nothing
        self.assertIs(window.selected_face_options()['expression_model'], True)

    def test_changing_it_with_track_face_on_starts_tracking(self):
        window = self.window()
        root = project(self.tmp/'p')
        window.project, window.people_root, window.people_state = root, None, None
        window.track_face.blockSignals(True)
        window.track_face.setChecked(True)
        window.track_face.blockSignals(False)
        window.face_expression_model.setChecked(True)
        self.assertEqual(len(self.jobs), 1)
        (stage, arguments), = self.jobs[0]
        self.assertEqual(stage, 'face_track')
        self.assertIs(json.loads(arguments[arguments.index('--face-options') + 1])['expression_model'], True)
        self.assertNotIn('face_options', manifest(root))  # the worker saves the options after a capture


class ReadoutTest(Temporary):
    def host(self, root):
        host = Host(prepare_archive(root), root)
        self.addCleanup(host.face_readout.deleteLater)
        return host

    def test_model_text_and_note(self):
        root = model_project(self.tmp/'p')
        host = self.host(root)
        track = host.motion_view.face_archive.expressions[0]
        self.assertEqual(host.at(0), 'Face: no detection yet')
        happy = host.at(3)
        self.assertEqual(happy, f'happy {100*float(track.scores[3]):.0f}% · mouthSmileLeft 0.70 · mouthSmileRight 0.70')
        self.assertEqual(host.at(5), 'held from 5 · ' + host.at(4))
        self.assertEqual(host.at(9), 'no label · mouthSmileLeft 0.70 · mouthSmileRight 0.70')
        self.assertTrue(host.at(11).startswith('surprised '))
        tip = host.face_readout.toolTip()
        self.assertIn(READOUT_LEAD.strip(), tip)
        self.assertIn('two times in three', tip)
        self.assertNotIn('rule-of-thumb', tip)
        self.assertEqual(host.face_readout.method, MODEL_NAME)

    def test_rule_capture_keeps_its_note(self):
        host = self.host(project(self.tmp/'p'))
        self.assertEqual(host.at(3), 'happy · mouthSmileLeft 0.70 · mouthSmileRight 0.70')
        self.assertIn('rule-of-thumb estimate', host.face_readout.toolTip())
        self.assertEqual(host.face_readout.method, NAME)

    def test_same_text_of_another_method_renews_the_tooltip(self):
        root = project(self.tmp/'p')
        host = self.host(root)
        host.face_readout.show_text('Face: no detection yet', NAME)
        self.assertIn(ESTIMATE_NOTE[:40], host.face_readout.toolTip().replace('\n', ' '))
        host.face_readout.show_text('Face: no detection yet', MODEL_NAME)
        self.assertIn('two times in three', host.face_readout.toolTip())


class TimelineTest(Temporary):
    RUNS = ((10, 30, 'fearful', False), (30, 40, 'fearful', True), (45, 60, 'contemptuous', False),
            (60, 75, 'happy', False))

    def slider(self):
        slider = TimelineSlider()
        slider.resize(900, 400)
        slider.setRange(0, 99)
        self.addCleanup(slider.deleteLater)
        return slider

    def test_tooltips_follow_the_method(self):
        slider = self.slider()
        slider.set_expressions(self.RUNS, MODEL_NAME)
        y = slider.face_row_y() + 8
        tip = lambda frame: slider.expression_tooltip(QPointF(slider.frame_x(frame), y))
        self.assertEqual(slider.expression_tooltip(QPointF(8, y)), MODEL_ROW_TIP)
        self.assertEqual(tip(20), 'fearful · frames 11–30\n' + MODEL_NOTE)
        self.assertEqual(tip(35), 'fearful · frames 31–40 · held\n' + MODEL_NOTE)
        revision = slider.expression_revision
        slider.set_expressions(self.RUNS)        # same runs from a rule-of-thumb capture: notes change, no repaint
        self.assertEqual(slider.expression_revision, revision)
        self.assertEqual(slider.expression_tooltip(QPointF(8, y)), FACE_ROW_TIP)
        self.assertEqual(tip(20), 'fearful · frames 11–30\n' + ESTIMATE_NOTE)

    def test_extra_labels_are_hatched_twins(self):
        slider = self.slider()
        slider.set_expressions(self.RUNS, MODEL_NAME)
        image = slider.grab()
        ratio = image.devicePixelRatio()
        picture = image.toImage()
        middle = slider.face_row_y() + 2 + (slider.TRACK_HEIGHT - 5)/2
        styles = {label: QColor(theme_color(dark, light)).name() for label, dark, light, _ in face_timeline.EXPRESSION_STYLES}

        def share(frame, colour):
            """Fraction of a small patch just inside a run that has exactly this colour (grid lines included)."""
            pixels = [picture.pixelColor(round((slider.frame_x(frame) + dx)*ratio), round((middle + dy)*ratio)).name()
                      for dx in range(8) for dy in range(-2, 3)]
            return pixels.count(colour)/len(pixels)
        self.assertEqual(styles['fearful'], styles['surprised'])
        self.assertEqual(styles['contemptuous'], styles['happy'])
        # Hatch lines of the shared hue over a tint: some pixels have the colour, most do not.
        for frame, colour in ((11, styles['surprised']), (46, styles['happy'])):
            self.assertTrue(0 < share(frame, colour) <= .5, (frame, share(frame, colour)))
        self.assertGreater(share(61, styles['happy']), .8)  # the solid label of the same hue


class AgreementTest(Temporary):
    """Readout, Face row and TXT export show the same Expression Model label on every frame."""

    def setUp(self):
        super().setUp()
        self.root = model_project(self.tmp/'p')
        self.host = Host(prepare_archive(self.root), self.root)
        self.host.slider = TimelineSlider()
        self.host.slider.setRange(0, 11)
        self.host.source_offset, self.host.info = 0., {'fps': 30.}
        self.addCleanup(self.host.slider.deleteLater)
        self.addCleanup(self.host.face_readout.deleteLater)

    def export_rows(self):
        from mocap.face_export import write_txt
        stream = io.StringIO()
        write_txt(stream, FaceArchive(self.root), self.root, manifest(self.root), 0, False, 'Ana', None, emotion=True)
        lines = stream.getvalue().split('\n')
        self.assertTrue(lines[6].startswith('# emotion=hsemotion_enet_b0_8_va_mtl;'))
        return [line.split('\t') for line in lines[8:-1]]

    def test_export_matches_the_readout_frame_by_frame(self):
        rows = self.export_rows()
        self.assertEqual(len(rows), 12)
        labels = set()
        for frame, row in enumerate(rows):
            shown = head(self.host.at(frame))
            with self.subTest(frame=frame, readout=self.host.face_readout.full, row=row[-2:]):
                if shown is None or shown[0] is None:
                    self.assertEqual(row[-2:], ['', ''])
                    continue
                label, percent, held = shown
                self.assertEqual(row[-2], label)
                self.assertLessEqual(abs(100*float(row[-1]) - percent), .5 + 1e-3)
                self.assertEqual(held, row[4] == 'held')
                labels.add(label)
        self.assertEqual(labels, {'happy', 'surprised'})

    def test_face_row_matches_the_readout(self):
        host, slider = self.host, self.host.slider
        host.update_face_timeline()
        self.assertEqual(slider.expression_method, MODEL_NAME)
        self.assertTrue({label for _, _, label, _ in slider.expressions} <= set(MODEL_LABELS))
        for frame in range(12):
            shown = head(host.at(frame))
            run = slider.expression_at(frame)
            with self.subTest(frame=frame):
                if shown is None or shown[0] is None:
                    self.assertIsNone(run)                      # no detection yet, or detected but not classified
                else:
                    self.assertEqual((run[2], run[3]), (shown[0], shown[2]))


if __name__ == '__main__':
    unittest.main()
