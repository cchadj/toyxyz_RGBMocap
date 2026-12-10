"""Expandable Face row channel band: toggle, layout, scrolling, painting, seeking, tooltips and wiring; offscreen Qt."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QHelpEvent, QWheelEvent
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication

from mocap import face_emotion, face_timeline
from mocap.face_data import CHANNELS
from mocap.face_smoothing import prepare_archive
from mocap.footlock_editor import FIXED_CONTACT_ROWS, OPTION_ROW
from mocap.theme import theme_color, ui_px
from mocap.timeline_editor import FACE_CHANNEL_PAD, FACE_CHANNEL_ROWS, FACE_CHANNEL_TIP, FACE_ROW_LABEL
from test_face_emotion import project
from test_face_readout_gui import Host
from test_face_timeline_gui import RUNS, Pointer, Take, geometry, scene, timeline

APP = QApplication.instance() or QApplication([])
LINE = QColor(theme_color(*face_timeline.CHANNEL_LINE))


def stretches(frames=100):
    """Channels 0-3 at .3, .8, 1.2 and -.1: frames 10-29 detected, 30-49 held from 29, 50-69 without data,
    70-99 detected; frames 0-9 without data."""
    values = np.zeros((frames, len(CHANNELS)), np.float32)
    values[:, :4] = .3, .8, 1.2, -.1
    samples = np.arange(frames, dtype=np.int64)
    held = np.zeros(frames, bool)
    samples[:10] = samples[50:70] = -1
    samples[30:50], held[30:50] = 29, True
    return CHANNELS, values, samples, held


def full(frames):
    generator = np.random.default_rng(3)
    return CHANNELS, generator.random((frames, len(CHANNELS))).astype(np.float32), np.arange(frames), np.zeros(frames, bool)


def wheel(slider, x, y, delta=-120, modifiers=Qt.NoModifier):
    point = QPointF(x, y)
    event = QWheelEvent(point, slider.mapToGlobal(point), QPoint(), QPoint(0, delta), Qt.NoButton, modifiers,
                        Qt.NoScrollPhase, False)
    slider.wheelEvent(event)
    return event.isAccepted()


def layout(slider):
    return dict(geometry(slider), contact_scroll=slider.contact_scroll.value(), fixed=slider._fixed_contact_y(),
                face_toggle=slider.face_channels_toggle.geometry())


class BandCase(unittest.TestCase):
    def slider(self, data=None, frames=100, expanded=True, size=(900, 900)):
        slider = timeline(frames=frames)
        self.addCleanup(slider.deleteLater)
        slider.resize(*size)
        slider.set_expressions(RUNS)
        slider.set_face_channels(*(data or stretches(frames)))
        slider.face_channels_toggle.setChecked(expanded)
        return slider

    def image(self, slider):
        return slider.grab().toImage()

    def pixel(self, image, x, y):
        ratio = image.devicePixelRatio()
        return image.pixelColor(round(x * ratio), round(y * ratio))

    def row_top(self, slider, row):
        return slider.face_band_y() + row * slider.TRACK_HEIGHT

    def value_y(self, slider, row, value):
        pad = ui_px(FACE_CHANNEL_PAD)
        return self.row_top(slider, row) + slider.TRACK_HEIGHT - pad - value * (slider.TRACK_HEIGHT - 2 * pad)

    def reference(self, slider):
        """The same band without any face data: labels, gridlines and separators only."""
        names, values, samples, held = slider.face_channels
        slider.set_face_channels(names, values, np.full(len(samples), -1), np.zeros(len(samples), bool))
        image = self.image(slider)
        self.assertEqual(slider.face_channel_draw_count, 0)
        slider.set_face_channels(names, values, samples, held)
        return image


class SetterTests(BandCase):
    def test_setter_keeps_the_array_and_bumps_the_revision_only_on_change(self):
        slider = self.slider(expanded=False)
        names, values, samples, held = stretches()
        revision = slider.face_channel_revision
        slider.set_face_channels(names, values, samples, held)
        self.assertIs(slider.face_channels[1], values)
        self.assertEqual(slider.face_channels[0], tuple(CHANNELS))
        self.assertEqual(slider.face_channel_revision, revision)  # Same contents as the fixture's arrays.
        slider.grab()
        key, cache = slider._cache_key, slider._cache
        copies = (list(names), values.copy(), samples.copy(), held.copy())
        slider.set_face_channels(*copies)
        self.assertEqual(slider.face_channel_revision, revision)
        self.assertIs(slider.face_channels[1], copies[1])  # Equal data: the newest arrays, no repaint.
        slider.grab()
        self.assertIs(slider._cache, cache)
        changed = samples.copy()
        changed[5] = 3
        slider.set_face_channels(names, values, changed, held)
        self.assertEqual(slider.face_channel_revision, revision + 1)
        slider.grab()
        self.assertNotEqual(slider._cache_key, key)
        slider.set_face_channels(None)
        self.assertIsNone(slider.face_channels)
        slider.set_face_channels(None)
        self.assertEqual(slider.face_channel_revision, revision + 2)
        with self.assertRaises(ValueError):
            slider.set_face_channels(names, values[:, :3], samples, held)
        with self.assertRaises(ValueError):
            slider.set_face_channels(names, values, samples, held[:-1])

    def test_toggle_shows_only_with_the_face_row_and_channel_data(self):
        slider = timeline()
        self.addCleanup(slider.deleteLater)
        toggle = slider.face_channels_toggle
        self.assertTrue(toggle.isHidden())
        self.assertFalse(toggle.isChecked())  # Collapsed by default.
        slider.set_face_channels(*stretches())
        self.assertTrue(toggle.isHidden())
        slider.set_expressions(RUNS)
        self.assertFalse(toggle.isHidden())
        self.assertEqual((toggle.toolTip(), toggle.arrowType()), ('Expand face channels', Qt.RightArrow))
        self.assertEqual(toggle.geometry().topLeft(), QPoint(
            ui_px(12) + slider.fontMetrics().horizontalAdvance(FACE_ROW_LABEL), slider.face_row_y()))
        self.assertEqual(toggle.height(), slider.TRACK_HEIGHT)
        self.assertLessEqual(toggle.geometry().right(), slider.LEFT)
        toggle.setChecked(True)
        self.assertEqual((toggle.toolTip(), toggle.arrowType()), ('Collapse face channels', Qt.DownArrow))
        self.assertEqual(slider.face_band_rows(), FACE_CHANNEL_ROWS)
        slider.set_face_channels(None)
        self.assertTrue(toggle.isHidden())
        self.assertEqual(slider.face_band_rows(), 0)
        slider.set_face_channels(*stretches())
        slider.set_expressions(None)
        self.assertTrue(toggle.isHidden())
        self.assertEqual(slider.face_band_rows(), 0)
        slider.set_expressions(RUNS)
        self.assertTrue(toggle.isChecked())  # Kept in memory while the row was hidden.
        self.assertEqual(slider.face_band_rows(), FACE_CHANNEL_ROWS)


class LayoutTests(BandCase):
    def test_band_moves_contact_rows_by_its_height_and_collapsing_restores_them(self):
        slider = self.slider(expanded=False)
        slider.options_toggle.setChecked(True)
        slider.contacts_toggle.setChecked(True)
        slider.resize(900, 560)
        slider.grab()  # Delivers the pending resize, so the contact scroll range follows the new height.
        self.assertGreater(slider.contact_scroll.maximum(), 0)
        slider.contact_scroll.setValue(slider.contact_scroll.maximum())
        before, picture = layout(slider), self.image(slider)
        spy = QSignalSpy(slider.contact_height_changed)
        band = FACE_CHANNEL_ROWS * slider.TRACK_HEIGHT
        slider.face_channels_toggle.setChecked(True)
        after = geometry(slider)
        self.assertEqual(slider.face_band_y(), slider.face_row_y() + slider.TRACK_HEIGHT)
        self.assertEqual(slider._fixed_contact_y(), before['fixed'] + band)
        self.assertEqual(after['rows'], [y + band for y in before['rows']])
        for key in ('options', 'summary', 'detail', 'minimum', 'scroll'):
            self.assertEqual(after[key], before[key] + band, key)
        self.assertEqual(after['toggles'], tuple(y + band for y in before['toggles']))
        self.assertEqual((spy.count(), list(spy.at(0))), (1, [before['minimum'], before['minimum'] + band]))
        scroll = slider.face_channel_scroll
        self.assertFalse(scroll.isHidden())
        self.assertEqual(scroll.geometry().getRect(),
                         (slider.width() - slider.RIGHT, slider.face_band_y(), slider.RIGHT, band))
        self.assertEqual((scroll.minimum(), scroll.maximum(), scroll.pageStep()),
                         (0, len(CHANNELS) - FACE_CHANNEL_ROWS, FACE_CHANNEL_ROWS))
        # Hit tests land on the same contact rows at their new heights; the band holds none.
        body = slider._contact_clip(body=True)
        scrolled = [row for row in range(FIXED_CONTACT_ROWS, OPTION_ROW)
                    if body.top() <= slider._row_y(row) and slider._row_y(row) + slider.TRACK_HEIGHT <= body.bottom()]
        self.assertTrue(scrolled)
        for row in (0, 1, OPTION_ROW, *scrolled):
            y = slider._row_y(row) + slider.TRACK_HEIGHT / 2
            self.assertEqual(slider._contact_row(Pointer(slider.frame_x(50), y)), row)
        for y in range(slider.face_band_y(), slider.face_band_y() + band, 7):
            self.assertIsNone(slider._contact_row(Pointer(slider.frame_x(50), y)))
        slider.face_channels_toggle.setChecked(False)
        self.assertEqual(layout(slider), before)
        self.assertTrue(scroll.isHidden())
        self.assertEqual(list(spy.at(1)), [before['minimum'] + band, before['minimum']])
        self.assertEqual(self.image(slider), picture)

    def test_double_click_adds_a_lock_on_the_moved_row(self):
        slider = self.slider()
        y = slider._row_y(0) + 8
        self.assertGreaterEqual(y, slider.face_band_y() + FACE_CHANNEL_ROWS * slider.TRACK_HEIGHT)
        QTest.mouseDClick(slider, Qt.LeftButton, pos=QPoint(round(slider.frame_x(50)), y))
        self.assertEqual(slider.overrides[0], [(5, 20), (50, 59)])

    def test_fewer_channels_than_the_band_rows(self):
        names, values, samples, held = stretches()
        slider = self.slider((names[:4], values[:, :4], samples, held))
        self.assertEqual(slider.face_band_rows(), 4)
        self.assertTrue(slider.face_channel_scroll.isHidden())
        self.assertEqual(slider._row_y(0), slider.face_band_y() + 4 * slider.TRACK_HEIGHT)
        span = slider.span()
        wheel(slider, slider.frame_x(50), slider.face_band_y() + 5, delta=120)  # Nothing to scroll: zooms.
        self.assertEqual(slider.face_channel_scroll.value(), 0)
        self.assertLess(slider.span(), span)


class ScrollTests(BandCase):
    def test_wheel_scrolls_one_row_per_notch_and_the_scrollbar_follows(self):
        slider = self.slider()
        scroll, y = slider.face_channel_scroll, slider.face_band_y() + 30
        tip = lambda: slider.face_channel_tooltip(QPointF(10, slider.face_band_y() + 5)).split('\n')[0]
        self.assertEqual(tip(), CHANNELS[0])
        span = slider.span()
        self.assertTrue(wheel(slider, slider.frame_x(40), y))
        self.assertEqual(scroll.value(), 1)
        self.assertEqual(tip(), CHANNELS[1])
        wheel(slider, 20, y, delta=-360)  # Over the names too.
        self.assertEqual(scroll.value(), 4)
        wheel(slider, slider.frame_x(40), y, delta=60)
        self.assertEqual(scroll.value(), 4)  # Half a notch waits for the other half.
        wheel(slider, slider.frame_x(40), y, delta=60)
        self.assertEqual(scroll.value(), 3)
        self.assertEqual(slider.span(), span)  # No zoom while scrolling the band.
        slider.grab()
        key = slider._cache_key
        scroll.setValue(len(CHANNELS) - FACE_CHANNEL_ROWS)
        wheel(slider, slider.frame_x(40), y, delta=-1200)
        self.assertEqual(scroll.value(), len(CHANNELS) - FACE_CHANNEL_ROWS)
        self.assertEqual(tip(), CHANNELS[-FACE_CHANNEL_ROWS])
        last = slider.face_band_y() + (FACE_CHANNEL_ROWS - 1) * slider.TRACK_HEIGHT + 5
        self.assertEqual(slider.face_channel_tooltip(QPointF(10, last)).split('\n')[0], CHANNELS[-1])
        slider.grab()
        self.assertNotEqual(slider._cache_key, key)

    def test_shift_pans_and_ctrl_zooms_time_over_the_band(self):
        slider = self.slider()
        slider.view_start, slider.view_span = 20., 40.
        y = slider.face_band_y() + 30
        wheel(slider, slider.frame_x(40), y, modifiers=Qt.ShiftModifier)
        self.assertNotEqual(slider.view_start, 20.)
        self.assertEqual((slider.view_span, slider.face_channel_scroll.value()), (40., 0))
        wheel(slider, slider.frame_x(40), y, modifiers=Qt.ControlModifier)
        self.assertNotEqual(slider.view_span, 40.)
        self.assertEqual(slider.face_channel_scroll.value(), 0)
        span = slider.span()
        wheel(slider, slider.frame_x(40), slider.face_row_y() + 8, delta=120)  # The Face row itself still zooms.
        self.assertLess(slider.span(), span)
        self.assertEqual(slider.face_channel_scroll.value(), 0)


class PaintTests(BandCase):
    def test_lines_held_dashes_gaps_and_area_fill(self):
        slider = self.slider()
        image, empty = self.image(slider), self.reference(slider)
        base = self.row_top(slider, 0) + slider.TRACK_HEIGHT - ui_px(FACE_CHANNEL_PAD)
        changed = lambda x, y: self.pixel(image, x, y) != self.pixel(empty, x, y)
        # The line at the value's height: the closest pixel to the line colour within a pixel of it.
        for row, value in ((0, .3), (1, .8), (2, 1.), (3, 0.)):  # 1.2 and -.1 are drawn clamped.
            expected = self.value_y(slider, row, value)
            for frame in (15.3, 80.6):
                x = slider.frame_x(frame)
                top = self.row_top(slider, row)
                distance = {y: sum(abs(a - b) for a, b in zip(self.pixel(image, x, y).getRgb()[:3], LINE.getRgb()[:3]))
                            for y in range(top, top + slider.TRACK_HEIGHT)}
                nearest = min(distance, key=distance.get)
                self.assertLessEqual(abs(nearest + .5 - expected), 1, (row, frame))  # Pixel row y spans y to y + 1.
                self.assertLess(distance[nearest], 140, (row, frame))
        line = [round(self.value_y(slider, 0, .3) + offset) for offset in (-1, 0)]
        solid = range(round(slider.frame_x(11)), round(slider.frame_x(28)))
        held = range(round(slider.frame_x(31)), round(slider.frame_x(48)))
        self.assertTrue(all(any(changed(x, y) for y in line) for x in solid))
        marks = [any(changed(x, y) for y in line) for x in held]
        self.assertIn(True, marks)
        self.assertIn(False, marks)  # Dashed.
        # Area fill under detected frames only.
        self.assertTrue(all(changed(x, base - 2) for x in solid))
        self.assertFalse(any(changed(x, base - 2) for x in held))
        # No face data: the line breaks and the row stays empty.
        for x in range(round(slider.frame_x(51)), round(slider.frame_x(68))):
            for y in range(self.row_top(slider, 0), self.row_top(slider, FACE_CHANNEL_ROWS)):
                self.assertFalse(changed(x, y), (x, y))
                self.assertNotEqual(self.pixel(image, x, y).blue(), LINE.blue(), (x, y))

    def test_cost_follows_the_width_and_the_band_rows(self):
        slider = self.slider(full(100))
        slider.grab()
        width = slider.width() - slider.LEFT - slider.RIGHT
        self.assertEqual(slider.face_channel_draw_count, FACE_CHANNEL_ROWS * 100)  # Only the band's rows.
        names, values, samples, held = full(20000)
        values[:] = 0
        values[5300, 0] = 1.
        alternating = np.arange(20000) % 2 == 1
        slider = self.slider((names, values, samples, alternating), frames=20000)
        slider.grab()
        self.assertGreater(slider.face_channel_draw_count, 0)
        self.assertLessEqual(slider.face_channel_draw_count, FACE_CHANNEL_ROWS * width)
        # A one-frame peak still reaches the top of its pixel column.
        top = self.value_y(slider, 0, 1.) + 1
        image = self.image(slider)
        self.assertIn(LINE, [self.pixel(image, x, top) for x in range(round(slider.frame_x(5290)),
                                                                      round(slider.frame_x(5310)) + 2)])
        # Zoomed in to fewer frames than pixels: a polyline, still bounded with every other frame held.
        slider.view_start, slider.view_span = 1000., width / 2
        slider.grab()
        self.assertGreater(slider.face_channel_draw_count, FACE_CHANNEL_ROWS * width / 2)
        self.assertLessEqual(slider.face_channel_draw_count, FACE_CHANNEL_ROWS * 2 * (width + 4))


class InteractionTests(BandCase):
    def test_click_seeks_and_nothing_is_edited(self):
        slider = self.slider()
        contacts = [list(track) for track in slider.contacts]
        y = slider.face_band_y() + 2 * slider.TRACK_HEIGHT + 8
        QTest.mouseClick(slider, Qt.LeftButton, pos=QPoint(round(slider.frame_x(64)), y))
        self.assertEqual(slider.value(), 64)
        QTest.mouseClick(slider, Qt.LeftButton, pos=QPoint(round(slider.frame_x(17)), y))
        self.assertEqual(slider.value(), 17)
        QTest.mouseClick(slider, Qt.LeftButton, pos=QPoint(20, y))  # The names column does not seek.
        self.assertEqual(slider.value(), 17)
        self.assertEqual([list(track) for track in slider.contacts], contacts)
        self.assertIsNone(slider._selected_contact)

    def test_tooltips(self):
        slider = self.slider()
        y = slider.face_band_y() + 8
        tip = lambda frame, row=0: slider.face_channel_tooltip(
            QPointF(slider.frame_x(frame), y + row * slider.TRACK_HEIGHT))
        self.assertEqual(tip(20), 'browDownLeft · frame 21 · 0.30')
        self.assertEqual(tip(35), 'browDownLeft · frame 36 · 0.30 · held')
        self.assertEqual(tip(55), 'browDownLeft · no face data on this frame')
        self.assertEqual(tip(5), 'browDownLeft · no face data on this frame')
        self.assertEqual(tip(20, 2), 'browInnerUp · frame 21 · 1.20')  # The actual value, not the clamped one.
        self.assertEqual(tip(20, 3), 'browOuterUpLeft · frame 21 · -0.10')
        self.assertEqual(slider.face_channel_tooltip(QPointF(10, y)), 'browDownLeft\n' + FACE_CHANNEL_TIP)
        shown = []
        with patch('mocap.timeline_editor.QToolTip.showText', side_effect=lambda pos, text, *_: shown.append(text)):
            point = QPoint(round(slider.frame_x(35)), y)
            slider.event(QHelpEvent(QEvent.ToolTip, point, slider.mapToGlobal(point)))
        self.assertEqual(shown, ['browDownLeft · frame 36 · 0.30 · held'])
        self.assertEqual(slider.face_channel_tooltip(QPointF(slider.frame_x(20), slider.face_row_y() + 8)), '')
        slider.face_channels_toggle.setChecked(False)
        self.assertEqual(slider.face_channel_tooltip(QPointF(slider.frame_x(20), y)), '')


class WiringTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = project(Path(directory.name).resolve()/'p')

    def host(self, count):
        host = Host(prepare_archive(self.root), self.root)
        host.slider = timeline(frames=count)
        host.source_offset, host.info = 0., {'fps': 30.}
        self.addCleanup(host.slider.deleteLater)
        self.addCleanup(host.face_readout.deleteLater)
        return host

    def readout_sample(self, host, frame):
        """The capture sample and held state behind the readout on a frame, or (-1, False)."""
        seen, real = [], face_emotion.readout
        host.motion_view.index, host.motion_view.scene_time = frame, host.source_offset + frame/host.info['fps']
        with patch.object(face_emotion, 'readout', side_effect=lambda track, sample, names: seen.append(sample)
                          or real(track, sample, names)):
            text = host.face_readout_text()
        if not seen:
            return -1, False
        return seen[0], text.startswith('held from ')

    def assert_same(self, host, count):
        host.update_face_timeline()
        names, values, samples, held = host.slider.face_channels
        archive = host.motion_view.face_archive
        self.assertEqual(names, tuple(archive.channels))
        self.assertTrue(np.shares_memory(values, archive.values))
        np.testing.assert_array_equal(values, archive.values[0])
        self.assertEqual(len(samples), count)
        for frame in range(count):
            self.assertEqual((samples[frame], held[frame]), self.readout_sample(host, frame), frame)

    def test_single_video(self):
        host = self.host(16)
        self.assert_same(host, 16)
        self.assertIn(-1, host.slider.face_channels[2].tolist())
        self.assertTrue(host.slider.face_channels[3].any())

    def test_people_scene(self):
        host = self.host(40)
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
            self.assert_same(host, 40)

    def test_computed_with_the_segments_once_per_input(self):
        host = self.host(12)
        with patch.object(face_timeline, 'single_video_samples', wraps=face_timeline.single_video_samples) as mapped:
            host.update_face_timeline()
            channels, revision = host.slider.face_channels, host.slider.face_channel_revision
            for frame in range(12):
                host.motion_view.index = frame
                host.update_face_readout()
            host.update_face_timeline()
        self.assertEqual(mapped.call_count, 1)
        self.assertIs(host.face_timeline_channels(), host._face_timeline_memo[1][1])
        self.assertIs(host.slider.face_channels[2], channels[2])
        self.assertEqual(host.slider.face_channel_revision, revision)
        host.model_choice.setCurrentIndex(1)  # ViDiHand2 hides the row and clears the channels.
        host.update_face_timeline()
        self.assertIsNone(host.slider.expressions)
        self.assertIsNone(host.slider.face_channels)
        self.assertTrue(host.slider.face_channels_toggle.isHidden())


if __name__ == '__main__':
    unittest.main()
