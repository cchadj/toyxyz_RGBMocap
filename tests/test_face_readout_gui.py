"""Expression readout beside Face Overlay and the Emotion labels export option; offscreen Qt, no capture."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox

from mocap import paths
from mocap.character_export_dialog import CharacterExportDialog
from mocap.face_data import manifest
from mocap.face_export_ui import FaceExportControls
from mocap.face_smoothing import prepare_archive
from mocap.face_ui import FaceReadout, FaceWorkspace
from mocap.source_export_dialog import SourceExportDialog
from test_face_emotion import project

APP = QApplication.instance() or QApplication([])


class Temporary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        home = patch.object(paths, 'HOME', self.tmp/'home')
        home.start()
        self.addCleanup(home.stop)
        self.settings = self.tmp/'home/config/local.json'


class EmotionOptionTest(Temporary):
    def dialog(self, cls=SourceExportDialog, *args):
        dialog = cls(*args)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_checkbox_follows_txt_face_export(self):
        controls = FaceExportControls(emotion=True)
        self.addCleanup(controls.deleteLater)
        self.assertTrue(controls.emotion.isHidden())
        self.assertNotIn('face_emotion', controls.options())
        controls.checkbox.setChecked(True)
        self.assertFalse(controls.emotion.isHidden())
        controls.emotion.setChecked(True)
        self.assertIs(controls.options()['face_emotion'], True)
        controls.format.setCurrentIndex(controls.format.findData('livelink_csv'))
        self.assertTrue(controls.emotion.isHidden())
        self.assertNotIn('face_emotion', controls.options())
        controls.format.setCurrentIndex(controls.format.findData('txt'))
        controls.checkbox.setChecked(False)
        self.assertNotIn('face_emotion', controls.options())

    def test_source_dialog_resets_and_does_not_remember(self):
        dialog = self.dialog()
        self.assertNotIn('face_emotion', dialog.options())
        dialog.face_export.checkbox.setChecked(True)
        dialog.face_export.emotion.setChecked(True)
        self.assertIs(dialog.options()['face_emotion'], True)
        dialog.accept()
        saved = json.loads(self.settings.read_text(encoding='utf-8'))['source_export']
        self.assertNotIn('face_emotion', saved)
        self.assertTrue(saved['export_face'])
        reopened = self.dialog()
        self.assertTrue(reopened.face_export.checkbox.isChecked())
        self.assertFalse(reopened.face_export.emotion.isChecked())
        self.assertNotIn('face_emotion', reopened.options())
        reopened.face_export.emotion.setChecked(True)
        reopened.defaults_button.click()
        self.assertFalse(reopened.face_export.emotion.isChecked())
        self.assertNotIn('face_emotion', reopened.options())

    def test_character_export_is_unchanged(self):
        dialog = self.dialog(CharacterExportDialog, 'fbx')
        self.assertIsNone(dialog.face_export.emotion)
        dialog.face_export.checkbox.setChecked(True)
        self.assertNotIn('face_emotion', dialog.options())


class Host(FaceWorkspace):
    """The attributes the readout reads from the main window."""

    def __init__(self, archive, root):
        self.motion_view = SimpleNamespace(face_archive=archive, index=0, scene_time=0.)
        self.face_overlay = QCheckBox()
        self.face_overlay.setChecked(True)
        self.model_choice = QComboBox()
        self.model_choice.addItem('ExMR', 'exmr')
        self.model_choice.addItem('ViDiHand2', 'vidihand2')
        self.people_state, self.scene_data, self.project = None, None, root
        self._face_readout_project, self._face_readout_state = root, manifest(root)
        self.face_readout = FaceReadout()
        self.face_readout.resize(900, 20)
        self.person = 1

    def neutral_face_person(self):
        return {'id': self.person}

    def at(self, frame):
        self.motion_view.index, self.motion_view.scene_time = frame, frame/30.
        self.update_face_readout()
        return self.face_readout.full if not self.face_readout.isHidden() else None


class ReadoutTest(Temporary):
    def host(self):
        root = project(self.tmp/'p')
        host = Host(prepare_archive(root), root)
        self.addCleanup(host.face_readout.deleteLater)
        return host

    def test_text_follows_the_frame(self):
        host = self.host()
        smile = 'happy · mouthSmileLeft 0.70 · mouthSmileRight 0.70'
        self.assertEqual(host.at(0), 'Face: no detection yet')
        self.assertEqual(host.at(3), smile)
        self.assertEqual(host.at(5), 'held from 5 · ' + smile)
        self.assertEqual(host.at(6), smile)
        self.assertIn('not a measurement of what the person feels', host.face_readout.toolTip())

    def test_people_scene_uses_the_selected_take(self):
        host = self.host()
        root = host.project
        host.people_state = {'people': [{'id': 1}]}
        host.scene_data = SimpleNamespace(take_at=lambda ident, seconds, preferred: (
            SimpleNamespace(project=root, start=0., fps=30.), round(seconds*30)))
        self.assertTrue(host.at(4).startswith('happy'))
        host.scene_data = SimpleNamespace(take_at=lambda *args: None)
        self.assertIsNone(host.at(4))

    def test_hidden_without_overlay_data_or_person(self):
        host = self.host()
        self.assertIsNotNone(host.at(3))
        host.face_overlay.setChecked(False)
        self.assertIsNone(host.at(3))
        host.face_overlay.setChecked(True)
        host.model_choice.setCurrentIndex(1)  # ViDiHand2
        self.assertIsNone(host.at(3))
        host.model_choice.setCurrentIndex(0)
        host.person = 2
        self.assertIsNone(host.at(3))
        host.person = 1
        host.motion_view.face_archive = None
        self.assertIsNone(host.at(3))

    def test_narrow_header_elides(self):
        host = self.host()
        host.at(3)
        host.face_readout.resize(60, 20)
        self.assertTrue(host.face_readout.text().endswith('…'))
        self.assertTrue(host.face_readout.full.startswith('happy · '))


class WindowTest(Temporary):
    def test_readout_sits_left_of_the_overlay_toggles_and_follows_frames(self):
        from PySide6.QtCore import Qt
        from mocap.gui import MainWindow
        window = MainWindow()
        window.setAttribute(Qt.WA_DontShowOnScreen, True)

        def close():
            window.close_face_playback()
            window.close()
            window.deleteLater()
            APP.processEvents()
        self.addCleanup(close)
        header = window.face_overlay.parentWidget().layout()
        position = header.indexOf(window.bone_overlay)
        self.assertIs(header.itemAt(position - 1).widget(), window.face_readout)
        self.assertLess(position, header.indexOf(window.face_overlay))
        self.assertTrue(window.face_readout.isHidden())
        self.assertEqual(window.face_readout.minimumWidth(), 0)
        # Showing the readout takes free header space only: no toggle moves, with or without the fps label.
        # Font metrics differ between platforms and test orders, so widen until the header has free space.
        bar = window.face_overlay.parentWidget()
        for width in (1900, 2700, 3500, 4300):
            window.resize(width, 1000)
            window.show()
            APP.processEvents()
            if bar.width() - header.minimumSize().width() >= 300:
                break
        else:
            self.fail('The 3D Viewport header has no free space at any tested window width.')
        label, unlimited = window.viewport_fps_label, window.viewport_fps_label.maximumWidth()
        for fps in ('', 'Motion 30 fps'):
            label.setText(fps)
            label.setVisible(bool(fps))
            with patch.object(window, 'face_readout_text', return_value=''):
                window.update_face_readout()
            APP.processEvents()
            self.assertEqual(label.maximumWidth(), unlimited)
            before = [box.geometry() for box in (window.bone_overlay, window.face_overlay, window.view_choice)]
            with patch.object(window, 'face_readout_text',
                              return_value='surprised · browInnerUp 0.72 · mouthPucker 0.66'):
                window.update_face_readout()
            APP.processEvents()
            self.assertFalse(window.face_readout.isHidden())
            self.assertGreater(window.face_readout.width(), 0)
            self.assertEqual([box.geometry() for box in (window.bone_overlay, window.face_overlay,
                                                         window.view_choice)], before)
            # With room for both, the fps label keeps what it needs and the readout takes the rest.
            self.assertEqual(label.maximumWidth(), label.sizeHint().width())
            if fps:
                self.assertEqual(label.width(), label.sizeHint().width())
                self.assertGreater(window.face_readout.width(), window.face_readout.wanted())
        # In a cramped header the readout's label word comes before the fps label.
        window.face_readout.resize(window.face_readout.wanted() + 10, window.face_readout.height())
        label.resize(20, label.height())
        window.fit_face_readout()
        self.assertEqual(label.maximumWidth(), 30)
        with patch.object(window, 'face_readout_text', return_value=''):
            window.update_face_readout()
        self.assertEqual(label.maximumWidth(), unlimited)
        with patch.object(window, 'update_face_readout') as update:
            window.present_frame(0)
        update.assert_called_once()


if __name__ == '__main__':
    unittest.main()
