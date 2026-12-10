"""Use all cameras in the Track Face options panel; no capture, models or inference."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication

from mocap import face_cameras, paths
from mocap.face_data import FACE_OPTIONS, FILE
from mocap.face_ui import FACE_OPTION_BOXES
from mocap.gui import MainWindow
from mocap.people_store import load_people
from test_face_multiview import build_scene

APP = QApplication.instance() or QApplication([])


class FaceCamerasPanelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        home = patch.object(paths, 'HOME', self.tmp/'home')
        home.start()
        self.addCleanup(home.stop)

    def window(self):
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

    def scene(self, model='mamma', cameras=('camA', 'camB', 'camC')):
        group = build_scene(self.tmp/model, cameras=cameras, videos=False)
        work = group.parents[1]/'inference/gen'
        for name in cameras:
            (work/'videos').mkdir(parents=True, exist_ok=True)
            (work/'videos'/(name + '.mp4')).write_bytes(b'video')
        if model != 'mamma':
            state = json.loads((group/'project.json').read_text(encoding='utf-8'))
            state['pipeline']['model'] = model
            (group/'project.json').write_text(json.dumps(state), encoding='utf-8')
        return group

    def open(self, window, group, track_face=False):
        window.project = group/'actors/person_0001/take_000'
        window.people_root = group
        window.people_state = load_people(group)
        window.restore_track_face(track_face)
        window.update_readiness()

    def shown(self, window):
        return not window.face_all_cameras.isHidden() and window.face_all_cameras.parentWidget() is window.face_options_panel

    def test_box_is_a_project_setting_outside_the_option_list(self):
        window = self.window()
        self.assertTrue(window.face_all_cameras.isHidden())
        self.assertNotIn('face_all_cameras', [name for _, name in FACE_OPTION_BOXES])
        self.assertEqual(set(window.selected_face_options()), set(FACE_OPTIONS))

    def test_new_mamma_capture_defaults_on_without_writing(self):
        window = self.window()
        group = self.scene()
        self.open(window, group)
        self.assertTrue(self.shown(window))
        self.assertTrue(window.face_all_cameras.isChecked())
        self.assertFalse((group/face_cameras.FILE).exists())
        self.assertEqual(self.jobs, [])
        # Toggling saves the choice; Track Face is off, so nothing starts.
        window.face_all_cameras.setChecked(False)
        self.assertIs(face_cameras.saved(group), False)
        self.assertEqual(self.jobs, [])
        # Restoring blocks the signal: no job and no write.
        before = (group/face_cameras.FILE).read_bytes()
        window.restore_track_face(True)
        self.assertFalse(window.face_all_cameras.isChecked())
        self.assertEqual(self.jobs, [])
        self.assertEqual((group/face_cameras.FILE).read_bytes(), before)
        # With Track Face on and the app idle, a change tracks faces again.
        window.face_all_cameras.setChecked(True)
        self.assertIs(face_cameras.saved(group), True)
        self.assertEqual([jobs[0][0] for jobs in self.jobs], ['face_track'])

    def test_face_job_saves_the_shown_default(self):
        window = self.window()
        group = self.scene()
        self.open(window, group)
        stage, arguments = window.face_job()
        self.assertEqual(stage, 'face_track')
        self.assertIs(face_cameras.saved(group), True)
        stamp = (group/face_cameras.FILE).stat().st_mtime_ns
        window.face_job()  # An unchanged choice is not rewritten.
        self.assertEqual((group/face_cameras.FILE).stat().st_mtime_ns, stamp)

    def test_existing_capture_keeps_one_camera(self):
        window = self.window()
        group = self.scene()
        (group/FILE).write_bytes(b'archive')
        self.open(window, group)
        self.assertTrue(self.shown(window))
        self.assertFalse(window.face_all_cameras.isChecked())
        self.assertFalse((group/face_cameras.FILE).exists())

    def test_busy_disables_with_the_panel(self):
        window = self.window()
        self.open(window, self.scene())
        for busy in (True, False):
            window.busy = busy
            window.update_readiness()
            self.assertEqual(window.face_all_cameras.isEnabled(), not busy)
            self.assertTrue(self.shown(window))

    def test_other_projects_never_show_or_write(self):
        for model, cameras in (('exmr', ('camA', 'camB')), ('vidihand2', ('camA', 'camB')), ('mamma', ('camA',))):
            with self.subTest(model=model, cameras=len(cameras)):
                window = self.window()
                group = self.scene(model, cameras)
                self.open(window, group, track_face=True)
                self.assertTrue(window.face_all_cameras.isHidden())
                self.assertFalse(window.face_all_cameras.isChecked())
                window.face_all_cameras.setChecked(True)
                window.persist_face_cameras(group)
                self.assertFalse((group/face_cameras.FILE).exists())
                self.assertEqual(self.jobs, [])


if __name__ == '__main__':
    unittest.main()
