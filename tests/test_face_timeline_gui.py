"""Face timeline row: placement, painting, seeking, tooltips and readout equivalence; offscreen Qt."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication

from mocap import face_timeline
from mocap.face_emotion import ESTIMATE_NOTE, LABELS
from mocap.face_smoothing import prepare_archive
from mocap.footlock_editor import CONTACT_LABELS, FIXED_CONTACT_ROWS, OPTION_ROW
from mocap.scene_data import PeopleScene, SceneTake
from mocap.theme import theme_color
from mocap.timeline_editor import FACE_ROW_TIP, TimelineSlider
from test_face_emotion import project
from test_face_readout_gui import Host, Temporary

APP = QApplication.instance() or QApplication([])
RUNS = ((10, 30, 'happy', False), (30, 40, 'happy', True), (45, 60, 'neutral', False),
        (60, 75, 'disgusted', False), (75, 80, 'surprised', True))


def timeline(rows=(True,) * len(CONTACT_LABELS), frames=100):
    slider = TimelineSlider()
    slider.resize(900, 400)
    slider.setRange(0, frames - 1)
    slider.set_correction_tracks(rows)
    tracks = [[] for _ in CONTACT_LABELS]
    tracks[0], tracks[OPTION_ROW] = [(5, 20)], [(0, frames)]
    slider.set_contacts(tracks, tracks, editable=True)
    return slider


def geometry(slider):
    return dict(rows=[slider._row_y(row) for row in range(len(CONTACT_LABELS))],
                options=slider.options_summary_y(), summary=slider.contact_summary_y(),
                detail=slider.contact_detail_y(), minimum=slider.minimumHeight(),
                toggles=(slider.contacts_toggle.geometry().top(), slider.options_toggle.geometry().top()),
                scroll=slider.contact_scroll.geometry().top())


class Pointer:
    def __init__(self, x, y):
        self.point = QPointF(x, y)

    def position(self):
        return self.point


class RowTests(unittest.TestCase):
    def slider(self, **options):
        slider = timeline(**options)
        self.addCleanup(slider.deleteLater)
        return slider

    def pixel(self, slider, x, y):
        image = slider.grab()
        ratio = image.devicePixelRatio()
        return image.toImage().pixelColor(round(x * ratio), round(y * ratio))

    def test_hidden_row_leaves_layout_and_pixels_as_before(self):
        plain, toggled = self.slider(), self.slider()
        toggled.set_expressions(RUNS)
        toggled.set_expressions(None)
        self.assertIsNone(toggled.expressions)
        self.assertEqual(geometry(toggled), geometry(plain))
        self.assertEqual(plain.grab().toImage(), toggled.grab().toImage())

    def test_visible_row_moves_every_contact_row_down_one_row(self):
        slider = self.slider()
        slider.options_toggle.setChecked(True)
        slider.contacts_toggle.setChecked(True)
        before = geometry(slider)
        spy = QSignalSpy(slider.contact_height_changed)
        slider.set_expressions(RUNS)
        after, track = geometry(slider), slider.TRACK_HEIGHT
        self.assertEqual(slider.face_row_y(), before['rows'][0])
        self.assertEqual(after['rows'], [y + track for y in before['rows']])
        for key in ('options', 'summary', 'detail', 'minimum', 'scroll'):
            self.assertEqual(after[key], before[key] + track, key)
        self.assertEqual(after['toggles'], tuple(y + track for y in before['toggles']))
        self.assertEqual(spy.count(), 1)
        self.assertEqual(list(spy.at(0)), [before['minimum'], before['minimum'] + track])
        # Hit tests land on the same rows at their new heights; the Face row is no contact row.
        for row in (0, 1, FIXED_CONTACT_ROWS, OPTION_ROW):
            y = slider._row_y(row) + track / 2
            self.assertEqual(slider._contact_row(Pointer(slider.frame_x(50), y)), row)
        self.assertIsNone(slider._contact_row(Pointer(slider.frame_x(50), slider.face_row_y() + track / 2)))
        # A double click on the moved L foot row still adds a lock there.
        QTest.mouseDClick(slider, Qt.LeftButton, pos=QPoint(round(slider.frame_x(50)), slider._row_y(0) + 8))
        self.assertEqual(slider.overrides[0], [(5, 20), (50, 59)])

    def test_cache_repaints_only_when_the_data_change(self):
        slider = self.slider()
        slider.set_expressions(RUNS)
        slider.grab()
        key, cache, revision = slider._cache_key, slider._cache, slider.expression_revision
        slider.set_expressions([list(run) for run in RUNS])  # Same data, other container types.
        slider.setValue(55)
        slider.grab()
        self.assertEqual((slider.expression_revision, slider._cache_key), (revision, key))
        self.assertIs(slider._cache, cache)
        slider.set_expressions(RUNS[:-1])
        slider.grab()
        self.assertNotEqual(slider._cache_key, key)

    def test_click_seeks_and_nothing_is_edited(self):
        slider = self.slider()
        slider.set_expressions(RUNS)
        contacts = [list(track) for track in slider.contacts]
        QTest.mouseClick(slider, Qt.LeftButton, pos=QPoint(round(slider.frame_x(64)), slider.face_row_y() + 8))
        self.assertEqual(slider.value(), 64)
        QTest.mouseClick(slider, Qt.LeftButton, pos=QPoint(round(slider.frame_x(42)), slider.face_row_y() + 8))
        self.assertEqual(slider.value(), 42)  # A gap still seeks.
        self.assertEqual([list(track) for track in slider.contacts], contacts)
        self.assertIsNone(slider._selected_contact)

    def test_tooltips(self):
        slider = self.slider()
        slider.set_expressions(RUNS)
        y = slider.face_row_y() + 8
        tip = lambda frame: slider.expression_tooltip(QPointF(slider.frame_x(frame), y))
        self.assertEqual(tip(20), 'happy · frames 11–30\n' + ESTIMATE_NOTE)
        self.assertEqual(tip(35), 'happy · frames 31–40 · held\n' + ESTIMATE_NOTE)
        self.assertEqual(tip(42), 'No face data on this frame')
        self.assertEqual(slider.expression_tooltip(QPointF(8, y)), FACE_ROW_TIP)
        self.assertEqual(slider.expression_tooltip(QPointF(slider.frame_x(20), slider._row_y(0) + 8)), '')
        slider.set_expressions(None)
        self.assertEqual(tip(20), '')

    def test_bars_held_thin_bars_hatch_and_empty_gaps(self):
        slider = self.slider()
        slider.set_expressions(RUNS)
        y, track = slider.face_row_y(), slider.TRACK_HEIGHT
        middle, edge = y + 2 + (track - 5) / 2, y + 3
        styles = {label: QColor(theme_color(dark, light)) for label, dark, light, _ in face_timeline.EXPRESSION_STYLES}
        background = self.pixel(slider, slider.frame_x(42.5), middle)
        # Detected: full height, opaque label colour. Held: a thin centred bar only.
        self.assertEqual(self.pixel(slider, slider.frame_x(12.3), edge), styles['happy'])
        self.assertEqual(self.pixel(slider, slider.frame_x(36.3), middle), styles['happy'])
        self.assertEqual(self.pixel(slider, slider.frame_x(36.3), edge), background)
        # Disgusted: angry's red as a hatch over a light tint of the same red, never a solid fill.
        hatch = {self.pixel(slider, slider.frame_x(61) + dx, middle + dy).name() for dx in range(8) for dy in range(-2, 3)}
        self.assertIn(styles['disgusted'].name(), hatch)
        self.assertEqual(len(hatch), 2)
        tint = QColor((hatch - {styles['disgusted'].name()}).pop())
        self.assertNotEqual(tint, background)
        self.assertGreater(tint.red(), tint.green() + 20)
        self.assertLess(tint.red(), styles['disgusted'].red() - 60)
        # Neutral is translucent gray, not opaque.
        neutral = self.pixel(slider, slider.frame_x(51.3), middle)
        self.assertNotEqual(neutral, styles['neutral'])
        self.assertNotEqual(neutral, background)

    def test_short_runs_stay_visible_and_cost_follows_the_width(self):
        slider = self.slider(frames=20000)
        slider.set_expressions([(5300, 5301, 'sad', False)])  # Away from the grid lines.
        slider.grab()
        sad = QColor(theme_color('#338ced', '#257de0'))
        row = slider.face_row_y() + 2 + (slider.TRACK_HEIGHT - 5) / 2
        self.assertIn(sad, [self.pixel(slider, x, row) for x in range(round(slider.frame_x(5290)),
                                                                     round(slider.frame_x(5310)) + 2)])
        many = [(frame, frame + 1, LABELS[1 + frame % 5], bool(frame % 2)) for frame in range(0, 20000, 2)]
        slider.set_expressions(many)
        slider.grab()
        self.assertLessEqual(slider.expression_draw_count, slider.width() - slider.LEFT - slider.RIGHT)
        self.assertGreater(slider.expression_draw_count, 0)


class Take:
    """The SceneTake fields PeopleScene and the readout use."""
    frame_at = SceneTake.frame_at

    def __init__(self, project, start, frames, ident=1, fps=30.):
        self.project, self.ident, self.start, self.fps, self.frames = project, ident, start, fps, frames
        self.end = start + frames / fps
        self.summary, self.transform = dict(center=[0., 0., 0.], span=1., height=1.), np.eye(4)

    def close(self):
        pass


def scene(root, takes):
    people = PeopleScene(root, dict(floor=0.))
    for take in takes:
        people.takes.setdefault(take.ident, []).append(take)
    people.finish()
    return people


class EquivalenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = project(Path(directory.name).resolve()/'p')

    def host(self, count=16):
        host = Host(prepare_archive(self.root), self.root)
        host.slider = TimelineSlider()
        host.slider.setRange(0, count - 1)
        host.source_offset, host.info = 0., {'fps': 30.}
        self.addCleanup(host.slider.deleteLater)
        self.addCleanup(host.face_readout.deleteLater)
        return host

    def readout(self, host, frame):
        # As present_frame does: the scene time includes the timeline's source offset.
        host.motion_view.index, host.motion_view.scene_time = frame, host.source_offset + frame/host.info['fps']
        host.update_face_readout()
        text = host.face_readout.full if not host.face_readout.isHidden() else None
        if not text:
            return None
        if text == 'Face: no detection yet':
            return -1, False
        held = text.startswith('held from ')
        word = text.split(' · ')[1 if held else 0]
        return LABELS.index(word), held

    def timeline(self, host):
        archive = host.motion_view.face_archive
        count = host.slider.maximum() + 1
        if host.people_state:
            preferred = host.scene_data.by_project.get(host.project)
            return face_timeline.scene_labels(archive.expressions[0], archive.held[0], count, host.source_offset,
                                              host.info['fps'], host.scene_data.spans.get(1, []), archive.info,
                                              preferred if preferred is not None and preferred.ident == 1 else None)
        return face_timeline.single_video_labels(archive.expressions[0], archive.held[0], count,
                                                 host._face_readout_state, archive.info)

    def assert_same(self, host, frames):
        labels, held = self.timeline(host)
        for frame in frames:
            shown = self.readout(host, frame)
            expected = (-1, False) if labels[frame] < 0 else (labels[frame], bool(held[frame]))
            if shown is None:   # Readout hidden: no take or outside the capture.
                self.assertEqual(labels[frame], -1, frame)
            else:
                self.assertEqual(shown, expected, frame)

    def test_single_video(self):
        host = self.host(count=16)
        self.assert_same(host, range(16))

    def test_people_scene_takes_gaps_overlap_and_preferred_take(self):
        host = self.host(count=40)
        other = Take(Path('elsewhere'), 0., 10, ident=2)
        first, second, overlap = Take(self.root, 0., 5), Take(self.root, 7/30, 4), Take(self.root, 9/30, 3)
        host.scene_data = scene(Path('.'), [first, second, overlap, other])
        host.people_state = {'people': [{'id': 1}, {'id': 2}]}
        host.source_offset = -2/30
        for preferred in (None, second, other):
            host.project = preferred.project if preferred is not None else None
            host.scene_data.by_project = {take.project: take for take in (first, second, overlap, other)}
            if preferred is not None:
                host.scene_data.by_project[preferred.project] = preferred
            seconds = host.source_offset + np.arange(40)/30
            owner, frames, takes = face_timeline.scene_take_frames(
                seconds, host.scene_data.spans[1], preferred if preferred is not None and preferred.ident == 1 else None)
            for index, time in enumerate(seconds):
                found = host.scene_data.take_at(1, time, host.project)
                if found is None:
                    self.assertEqual(owner[index], -1, (preferred, index))
                else:
                    self.assertIs(takes[owner[index]], found[0])
                    self.assertEqual(frames[index], found[1])
            self.assert_same(host, range(40))


class WiringTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = project(Path(directory.name).resolve()/'p')
        self.host = Host(prepare_archive(root), root)
        self.host.slider = TimelineSlider()
        self.host.slider.setRange(0, 11)
        self.host.source_offset, self.host.info = 0., {'fps': 30.}
        self.addCleanup(self.host.slider.deleteLater)
        self.addCleanup(self.host.face_readout.deleteLater)

    def test_row_follows_face_data_not_the_overlay_toggle(self):
        host, slider = self.host, self.host.slider
        host.update_face_timeline()
        self.assertEqual(slider.expressions[0][:2], (1, 5))
        self.assertEqual(slider.expressions[0][2], 'happy')
        host.face_overlay.setChecked(False)
        host.update_face_timeline()
        self.assertIsNotNone(slider.expressions)
        host.model_choice.setCurrentIndex(1)  # ViDiHand2
        host.update_face_timeline()
        self.assertIsNone(slider.expressions)
        host.model_choice.setCurrentIndex(0)
        host.person = 2
        host.update_face_timeline()
        self.assertIsNone(slider.expressions)
        host.person = 1
        host.motion_view.face_archive = None  # Track Face off or no capture loaded.
        host.update_face_timeline()
        self.assertIsNone(slider.expressions)

    def test_computed_once_per_input(self):
        host = self.host
        first = host.face_timeline_segments()
        self.assertIs(host.face_timeline_segments(), first)
        host.slider.setRange(0, 7)
        self.assertIsNot(host.face_timeline_segments(), first)
        self.assertLessEqual(host.face_timeline_segments()[-1][1], 8)


class WindowWiringTests(Temporary):
    def test_a_new_frame_range_renews_the_row(self):
        from mocap.gui import MainWindow
        window = MainWindow()

        def close():
            window.close_face_playback()
            window.close()
            window.deleteLater()
            APP.processEvents()
        self.addCleanup(close)
        self.assertIsNone(window.slider.expressions)
        runs = lambda: ((0, window.slider.maximum() + 1, 'happy', False),)
        with patch.object(window, 'face_timeline_segments', side_effect=runs):
            window.slider.setRange(0, 49)
            self.assertEqual(window.slider.expressions, ((0, 50, 'happy', False),))
            window.slider.setRange(0, 9)
            self.assertEqual(window.slider.expressions, ((0, 10, 'happy', False),))
        window.slider.setRange(0, 0)  # Without face data the row hides again.
        self.assertIsNone(window.slider.expressions)


if __name__ == '__main__':
    unittest.main()
