"""Export Boxes in the source export dialog: request rows, Defaults and config/local.json."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication

from mocap import paths
from mocap.face_export_ui import BoxExportControls
from mocap.source_export_dialog import SourceExportDialog
from mocap.workflow_jobs import export_row

APP = QApplication.instance() or QApplication([])


class BoxExportChoicesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = patch.object(paths, 'HOME', Path(tmp.name))
        home.start()
        self.addCleanup(home.stop)
        self.settings = Path(tmp.name)/'config/local.json'

    def dialog(self, **kwargs):
        dialog = SourceExportDialog(**kwargs)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_unchecked_adds_nothing_to_the_request(self):
        controls = BoxExportControls()
        self.addCleanup(controls.deleteLater)
        self.assertEqual(controls.options(), {})
        self.assertTrue(controls.format.isHidden())
        controls.checkbox.setChecked(True)
        self.assertFalse(controls.format.isHidden())
        self.assertEqual(controls.options(), dict(export_boxes=True, boxes_format='json'))
        controls.format.setCurrentIndex(controls.format.findData('json_csv'))
        self.assertEqual(controls.options(), dict(export_boxes=True, boxes_format='json_csv'))
        dialog = self.dialog()
        self.assertFalse({'export_boxes', 'boxes_format'} & set(dialog.options()))

    def test_export_rows_carry_boxes_only_when_checked(self):
        plain = export_row('p', 'initial', 's', 't.fbx', 'Ana', dict(format='fbx'))
        self.assertFalse({'export_boxes', 'boxes_format'} & set(plain))
        checked = export_row('p', 'initial', 's', 't.fbx', 'Ana', dict(format='fbx', export_boxes=True,
                                                                     boxes_format='json_csv'))
        self.assertEqual((checked['export_boxes'], checked['boxes_format']), (True, 'json_csv'))
        self.assertEqual({key: value for key, value in checked.items() if key not in ('export_boxes', 'boxes_format')},
                         plain)
        self.assertNotIn('export_boxes', export_row('p', 'initial', 's', 't.fbx', 'Ana',
                                                    dict(format='fbx', export_boxes=False, boxes_format='json')))

    def test_boxes_are_not_remembered_but_are_reset_by_defaults(self):
        dialog = self.dialog()
        dialog.box_export.checkbox.setChecked(True)
        dialog.box_export.format.setCurrentIndex(dialog.box_export.format.findData('json_csv'))
        self.assertEqual(dialog.options()['boxes_format'], 'json_csv')
        dialog.accept()
        saved = json.loads(self.settings.read_text(encoding='utf-8'))['source_export']
        self.assertFalse({'export_boxes', 'boxes_format'} & set(saved))
        reopened = self.dialog()
        self.assertFalse(reopened.box_export.checkbox.isChecked())
        self.assertEqual(reopened.box_export.format.currentData(), 'json')
        self.assertFalse({'export_boxes', 'boxes_format'} & set(reopened.options()))
        reopened.box_export.checkbox.setChecked(True)
        reopened.box_export.format.setCurrentIndex(reopened.box_export.format.findData('json_csv'))
        reopened.defaults_button.click()
        self.assertFalse(reopened.box_export.checkbox.isChecked())
        self.assertEqual(reopened.box_export.format.currentData(), 'json')
        self.assertTrue(reopened.box_export.format.isHidden())


if __name__ == '__main__':
    unittest.main()
