"""Frame ruler with bounded cached tracks and direct seeking."""
import math
from bisect import bisect_right
from PySide6.QtCore import QEvent, Qt, QLineF, QRectF, QPointF, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QScrollBar, QSlider, QSizePolicy, QStyle, QToolButton, QToolTip
import numpy as np
from .theme import current_appearance, theme_color, ui_px
from .footlock_editor import BODY_SUMMARY_LABEL, CONTACT_LABELS, OPTIONS_SUMMARY_LABEL, FootLockEditor
from .face_emotion import ESTIMATE_NOTE, MODEL_NAME, MODEL_NOTE, estimate_note
from .face_timeline import (CHANNEL_FILL_ALPHA, CHANNEL_GRID, CHANNEL_LINE, EXPRESSION_STYLES, HATCH_TINT_ALPHA,
                            NEUTRAL_ALPHA, SOLID_INK, channel_region, column_extents)
FACE_ROW_LABEL = 'Face'
FACE_ROW_TIP = 'Rule-of-thumb expression label of the selected person on each frame. ' + ESTIMATE_NOTE
MODEL_ROW_TIP = 'Expression Model label of the selected person on each frame. ' + MODEL_NOTE
# The expanded Face row shows its channel graphs in a band of this many rows, scrolled through the rest.
FACE_CHANNEL_ROWS = 6
FACE_CHANNEL_PAD = 3  # Pixels (before UI scale) between a channel row's edges and its graph's 1 and 0.
FACE_CHANNEL_TIP = 'ARKit blendshape weight from 0 to 1, smoothed and neutral-calibrated like Face Overlay.'


class TimelineSlider(FootLockEditor,QSlider):
    clip_changed = Signal(int, int)  # Inclusive in, exclusive out, in media frames.
    trim_started = Signal()
    contacts_changed=Signal(object,object)
    contacts_edit_started=Signal()
    contacts_reset=Signal()
    contacts_preview_changed=Signal()
    contact_height_changed = Signal(int, int)

    def __init__(self, orientation=Qt.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self.init_contacts()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.fps = 30.0
        self.has_motion = False
        self.person_color = self.person_name = None
        self.video_track_label = 'Source clip'
        self.view_start = 0.0
        self.view_span = None
        self._cache = None
        self._cache_key = None
        self._pan_origin = None
        self._playhead_drag = None
        self.clip_in, self.clip_out = 0, 1
        self.trim_enabled = True
        self._trim_drag = None
        # Face row: None hides it; otherwise (first, end, label, held) runs, see set_expressions.
        self.expressions = None
        self.expression_method = None  # Labelling method of the runs, for the tooltips.
        self.expression_revision = 0
        self._expression_starts, self._expression_ends = [], []
        # Channel band under the Face row: None, or (names, values, samples, held), see set_face_channels.
        # Its expanded state lives only here, never in projects or settings.
        self.face_channels = None
        self.face_channel_revision = 0
        self.face_channel_draw_count = 0
        self._face_wheel = 0
        self.face_channels_toggle = QToolButton(self)
        self.face_channels_toggle.setAccessibleName('Face channels')
        self.face_channels_toggle.setCheckable(True)
        self.face_channels_toggle.setAutoRaise(True)
        self.face_channels_toggle.toggled.connect(self._toggle_face_channels)
        self.face_channel_scroll = QScrollBar(Qt.Vertical, self)
        self.face_channel_scroll.setAccessibleName('Scroll face channels')
        self.face_channel_scroll.valueChanged.connect(self.update)
        self.setMouseTracking(True)
        self.rangeChanged.connect(self.frame_all)
        self.rangeChanged.connect(self.reset_trim)
        self.valueChanged.connect(self._follow)
        self.refresh_appearance()

    def refresh_appearance(self):
        metrics=self.fontMetrics()
        self.LEFT=max(ui_px(95),max(map(metrics.horizontalAdvance,CONTACT_LABELS))+ui_px(16),
                      metrics.horizontalAdvance(BODY_SUMMARY_LABEL)+ui_px(34),metrics.horizontalAdvance(OPTIONS_SUMMARY_LABEL)+ui_px(34))
        self.RIGHT= max(ui_px(14), self.contact_scroll.style().pixelMetric(QStyle.PM_ScrollBarExtent))
        self.TRACK_TOP, self.TRACK_HEIGHT = ui_px(28), ui_px(26)
        self.RULER_HEIGHT = ui_px(25)
        self._cache_key = None
        self._layout_contacts()
        self.update()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self._layout_contacts()

    def frame_all(self, *_):
        self.view_start = float(self.minimum())
        self.view_span = None
        self.update()

    def set_media(self, fps, has_motion=None):
        self.fps = fps
        if has_motion is not None:
            self.has_motion = has_motion
        self.update()

    def minimum_clip_frames(self):
        # Reconstruction prepares at 30 fps and requires at least four frames.
        return min(self.maximum() + 1, max(1, math.ceil(self.fps * 4 / 30)))

    def reset_trim(self, *_):
        self.set_clip(0, self.maximum() + 1)

    def set_clip(self, first, end):
        total, minimum = self.maximum() + 1, self.minimum_clip_frames()
        first = max(0, min(total - minimum, int(first)))
        end = max(first + minimum, min(total, int(end)))
        if (first, end) != (self.clip_in, self.clip_out):
            self.clip_in, self.clip_out = first, end
            self.clip_changed.emit(first, end)
            self.update()

    def clip_edges(self):
        return self.frame_x(self.clip_in), self.frame_x(self.clip_out - 1)

    def _trim_handle(self, event):
        if not self.trim_enabled or not ui_px(29) <= event.position().y() <= ui_px(52):
            return None
        x = event.position().x()
        edges = [(abs(x - edge), name) for edge, name in zip(self.clip_edges(), ("in", "out"))
                 if self.LEFT - 1 <= edge <= self.width() - self.RIGHT + 1]
        distance, name = min(edges, default=(float("inf"), None))
        return name if distance <= ui_px(8) else None

    def set_trim_edge(self, edge, frame):
        if edge == "in":
            self.set_clip(min(frame, self.clip_out - self.minimum_clip_frames()), self.clip_out)
        else:
            self.set_clip(self.clip_in, max(frame + 1, self.clip_in + self.minimum_clip_frames()))

    def _drag_trim(self, event):
        self.set_trim_edge(self._trim_drag, self._position(event))
        self.setValue(self.clip_in if self._trim_drag == "in" else self.clip_out - 1)

    def span(self):
        return self.view_span if self.view_span is not None else max(1, self.maximum() - self.minimum())

    def frame_x(self, frame):
        return self.LEFT + (frame - self.view_start) / self.span() * max(1, self.width() - self.LEFT - self.RIGHT)

    def _position(self, event):
        width = max(1, self.width() - self.LEFT - self.RIGHT)
        value = self.view_start + (event.position().x() - self.LEFT) / width * self.span()
        return max(self.minimum(), min(self.maximum(), round(value)))

    def playhead_rect(self):
        """Share painted and clickable geometry; the line and pointer are inert."""
        width = max(ui_px(25), self.fontMetrics().horizontalAdvance(str(self.value() + 1)) + ui_px(12))
        return QRectF(self.frame_x(self.value()) - width / 2, ui_px(1), width, ui_px(21))

    def _in_ruler(self,event):
        point=event.position()
        return 0 <= point.y() < self.RULER_HEIGHT and self.LEFT <= point.x() <= self.width()-self.RIGHT

    def _drag_playhead(self, event):
        pixel, frame, scale = self._playhead_drag
        value = round(frame + (event.position().x() - pixel) * scale)
        self.setValue(max(self.minimum(), min(self.maximum(), value)))

    def _clamp_view(self):
        self.view_start = max(self.minimum(), min(max(self.minimum(), self.maximum() - self.span()), self.view_start))

    def _follow(self, value):
        if self.view_span is not None and not self.view_start <= value <= self.view_start + self.span():
            self.view_start = value - self.span() * .2
            self._clamp_view()
        self.update()

    def set_expressions(self, segments, method=None):
        """Show the Face row with these runs, or hide it with None.

        ``segments`` is an iterable of (first, end_exclusive, label, held) on this
        timeline's frames, sorted and not overlapping; ``label`` is a label of
        face_timeline.EXPRESSION_STYLES and ``held`` marks frames that repeat an
        earlier detection. Frames outside every run are drawn empty. An empty
        iterable shows the row without runs. ``method`` (ExpressionTrack.method,
        the rule of thumb by default) chooses the tooltips' note. Repaints only
        when the data change.
        """
        self.expression_method = method
        value = None if segments is None else tuple(
            (int(first), int(end), str(label), bool(held)) for first, end, label, held in segments)
        if value == self.expressions:
            return
        toggled = (value is None) != (self.expressions is None)
        self.expressions = value
        self._expression_starts = [first for first, *_ in value or ()]
        self._expression_ends = [end for _, end, *_ in value or ()]
        self.expression_revision += 1
        if toggled:
            self._foot_drag = self._foot_draft = None
            self._layout_contacts()
        self.update()

    def set_face_channels(self, names, values=None, samples=None, held=None):
        """Give the Face row's expandable band its channel graphs, or clear them with None.

        ``names`` are the channel names in display order; ``values`` the
        (capture frames, channels) array they index, kept rather than copied;
        ``samples`` per timeline frame the capture frame shown there (-1
        without face data) and ``held`` whether that frame repeats an earlier
        detection. Lays out and repaints only when the data change.
        """
        if names is None:
            data = None
        else:
            names, values = tuple(map(str, names)), np.asarray(values)
            samples, held = np.asarray(samples, np.int64), np.asarray(held, bool)
            if (values.ndim != 2 or values.shape[1] != len(names) or samples.ndim != 1
                    or held.shape != samples.shape):
                raise ValueError('Face channels need (frames, channels) values and a sample and held flag per frame.')
            data = (names, values, samples, held)
        unchanged = self._same_face_channels(data)
        rows = self.face_band_rows()
        self.face_channels = data  # Equal contents keep the newest arrays without a repaint.
        if unchanged:
            return
        self.face_channel_revision += 1
        if self.face_band_rows() != rows:
            self._foot_drag = self._foot_draft = None
        self._layout_contacts()
        self.update()

    def _same_face_channels(self, data):
        old = self.face_channels
        if old is None or data is None:
            return old is data
        if old[0] != data[0]:
            return False
        return all(a is b or (a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == 'f' == b.dtype.kind))
                   for a, b in zip(old[1:], data[1:]))

    def face_band_rows(self):
        """Rows of the channel band under the Face row; 0 while it is hidden, collapsed or without data."""
        channels = getattr(self, 'face_channels', None)
        if channels is None or getattr(self, 'expressions', None) is None or not self.face_channels_toggle.isChecked():
            return 0
        return min(FACE_CHANNEL_ROWS, len(channels[0]))

    def face_band_y(self):
        return self.face_row_y() + self.TRACK_HEIGHT

    def _toggle_face_channels(self, _expanded):
        self._foot_drag = self._foot_draft = None
        self._face_wheel = 0
        self._layout_contacts()
        self.update()

    def _layout_contacts(self):
        if hasattr(self, 'face_channel_scroll'):
            self._layout_face_channels()
        super()._layout_contacts()

    def _layout_face_channels(self):
        toggle, scroll = self.face_channels_toggle, self.face_channel_scroll
        expanded = toggle.isChecked()
        toggle.setVisible(self.expressions is not None and self.face_channels is not None)
        toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        toggle.setToolTip('Collapse face channels' if expanded else 'Expand face channels')
        toggle_x = ui_px(12) + self.fontMetrics().horizontalAdvance(FACE_ROW_LABEL)
        toggle.setGeometry(toggle_x, self.face_row_y(), ui_px(22), self.TRACK_HEIGHT)
        # The range is in rows and kept while collapsed, so expanding again shows the same rows.
        rows = self.face_band_rows()
        maximum = max(0, len(self.face_channels[0]) - FACE_CHANNEL_ROWS) if self.face_channels is not None else 0
        scroll.setRange(0, maximum)
        scroll.setSingleStep(1)
        scroll.setPageStep(FACE_CHANNEL_ROWS)
        scroll.setGeometry(self.width() - self.RIGHT, self.face_band_y(), self.RIGHT, rows * self.TRACK_HEIGHT)
        scroll.setVisible(rows > 0 and maximum > 0)

    def _fixed_contact_y(self):
        # A shown Face row sits under Motion and moves every contact row down by one row,
        # and its expanded channel band by the band's height.
        shown = getattr(self, 'expressions', None) is not None
        band = self.face_band_rows() * self.TRACK_HEIGHT
        return super()._fixed_contact_y() + (self.TRACK_HEIGHT + band if shown else 0)

    def face_row_y(self):
        return self.TRACK_TOP + 2 * self.TRACK_HEIGHT

    def face_channel_at(self, point):
        """Channel index of the band row under a point, or None outside the band."""
        rows, top = self.face_band_rows(), self.face_band_y()
        if not rows or not top <= point.y() < top + rows * self.TRACK_HEIGHT or not 0 <= point.x() <= self.width() - self.RIGHT:
            return None
        return self.face_channel_scroll.value() + int((point.y() - top) // self.TRACK_HEIGHT)

    def face_channel_value(self, channel, frame):
        """(value, held) of a channel on a timeline frame, or None without face data there."""
        _, values, samples, held = self.face_channels
        sample = int(samples[frame]) if 0 <= frame < len(samples) else -1
        if not 0 <= sample < len(values):
            return None
        value = float(values[sample, channel])
        return (value, bool(held[frame])) if math.isfinite(value) else None

    def face_channel_tooltip(self, point):
        channel = self.face_channel_at(point)
        if channel is None:
            return ''
        name = self.face_channels[0][channel]
        if point.x() < self.LEFT:
            return name + '\n' + FACE_CHANNEL_TIP
        frame = self._frame_at_x(point.x())
        found = self.face_channel_value(channel, frame)
        if found is None:
            return f'{name} · no face data on this frame'
        value, held = found
        return f'{name} · frame {frame + 1} · {round(value, 2) + 0.:.2f}' + (' · held' if held else '')

    def _in_face_seek_area(self, point):
        return point.x() >= self.LEFT and (self._in_face_row(point) or self.face_channel_at(point) is not None)

    def paint_face_channels(self, p):
        """One line graph per band row: 0 at the row's inner bottom, 1 at its inner top.

        Held frames are dashed without an area fill and frames without face data
        break the line. Only the rows in the band and the frames in view are
        read; with more frames than pixel columns each column draws its min-max
        stroke, so the cost follows the width rather than the clip's duration.
        """
        names, values, samples, held = self.face_channels
        rows, top, height = self.face_band_rows(), self.face_band_y(), self.TRACK_HEIGHT
        first_row = self.face_channel_scroll.value()
        shown = list(range(first_row, min(len(names), first_row + rows)))
        self.face_channel_draw_count = 0  # Line vertices or pixel columns, bounded by the visible width.
        right = self.width() - self.RIGHT
        width = max(1, right - self.LEFT)
        pad = ui_px(FACE_CHANNEL_PAD)
        inner = max(1, height - 2 * pad)
        line = QColor(theme_color(*CHANNEL_LINE))
        fill = QColor(line)
        fill.setAlpha(CHANNEL_FILL_ALPHA)
        separator = QColor(theme_color('#454545', '#c5cbd1'))
        metrics = self.fontMetrics()
        p.save()
        p.setClipRect(QRectF(0, top, right, rows * height))
        for index, channel in enumerate(shown):
            y = top + index * height
            p.setPen(QColor(theme_color('#aaaaaa')))
            p.drawText(QRectF(ui_px(8), y, self.LEFT - ui_px(12), height), Qt.AlignVCenter,
                       metrics.elidedText(names[channel], Qt.ElideRight, self.LEFT - ui_px(12)))
            p.fillRect(QRectF(self.LEFT, math.floor(y + height - pad - inner / 2), width, 1), QColor(theme_color(*CHANNEL_GRID)))
            if index and channel_region(names[channel]) != channel_region(names[channel - 1]):
                p.fillRect(QRectF(0, y, right, 1), separator)
        span, start = self.span(), self.view_start
        lo, hi = max(0, math.floor(start) - 1), min(len(samples) - 1, math.ceil(start + span) + 1)
        if shown and lo <= hi:
            p.setClipRect(QRectF(self.LEFT, top, width, rows * height))
            frames = np.arange(lo, hi + 1)
            picked, frame_held = samples[lo:hi + 1], held[lo:hi + 1]
            known = (picked >= 0) & (picked < len(values))
            graph = np.full((len(frames), len(shown)), np.nan)
            graph[known] = values[picked[known][:, None], np.asarray(shown)[None, :]]
            present = np.isfinite(graph)
            graph = np.clip(np.nan_to_num(graph), 0., 1.)
            xs = self.LEFT + (frames - start) / span * width
            bases = [top + index * height + height - pad for index in range(len(shown))]
            if math.floor(start + span) - math.ceil(start) + 1 > width:
                self._paint_channel_columns(p, xs, graph, present, frame_held, bases, inner, width, line, fill)
            else:
                self._paint_channel_lines(p, xs, graph, present, frame_held, bases, inner, width / span, line, fill)
        p.restore()
        p.fillRect(QRectF(0, top - 1, right, 1), separator)
        p.fillRect(QRectF(0, top + rows * height - 1, right, 1), separator)

    def _paint_channel_columns(self, p, xs, graph, present, frame_held, bases, inner, width, line, fill):
        # More frames than pixels: one min-max stroke per pixel column; held-only columns form dashes.
        columns = np.floor(xs - self.LEFT).astype(np.int64)
        inside = (columns >= 0) & (columns < width)
        for row, base in enumerate(bases):
            chosen = inside & present[:, row]
            column, low, high, all_held = column_extents(columns[chosen], graph[chosen, row], frame_held[chosen])
            upper, lower = base - high * inner, base - low * inner
            middle, half = (upper + lower) / 2, np.maximum((lower - upper) / 2, .75)
            x = self.LEFT + column + .5
            drawn = ~all_held | (column // 3 % 2 == 0)
            areas = [QLineF(a, b, a, base) for a, b, held in zip(x, upper, all_held) if not held]
            strokes = [QLineF(a, m - h, a, m + h) for a, m, h, keep in zip(x, middle, half, drawn) if keep]
            if areas:
                p.setPen(QPen(fill, 1, Qt.SolidLine, Qt.FlatCap))
                p.drawLines(areas)
            if strokes:
                p.setPen(QPen(line, 1, Qt.SolidLine, Qt.FlatCap))
                p.drawLines(strokes)
            self.face_channel_draw_count += len(strokes)

    def _paint_channel_lines(self, p, xs, graph, present, frame_held, bases, inner, frame_width, line, fill):
        # A polyline through frame centres; each step takes the style of the frame it reaches.
        p.setRenderHint(QPainter.Antialiasing)
        solid = QPen(line, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        dashed = QPen(line, 1.5, Qt.DashLine, Qt.FlatCap, Qt.RoundJoin)
        for row, base in enumerate(bases):
            ok, ys = present[:, row], base - graph[:, row] * inner
            step = np.where(ok[:-1] & ok[1:], frame_held[1:].astype(np.int8), -1)
            bounds = np.r_[0, np.flatnonzero(step[1:] != step[:-1]) + 1, len(step)] if len(step) else ()
            for a, b in zip(bounds[:-1], bounds[1:]):
                if step[a] < 0:
                    continue
                points = [QPointF(x, y) for x, y in zip(xs[a:b + 1], ys[a:b + 1])]
                if not step[a]:
                    p.setPen(Qt.NoPen)
                    p.setBrush(fill)
                    p.drawPolygon(QPolygonF(points + [QPointF(xs[b], base), QPointF(xs[a], base)]))
                p.setPen(dashed if step[a] else solid)
                p.setBrush(Qt.NoBrush)
                p.drawPolyline(QPolygonF(points))
                self.face_channel_draw_count += len(points)
            joined = step >= 0
            half = max(1., .35 * frame_width)
            for index in np.flatnonzero(ok & ~np.r_[False, joined] & ~np.r_[joined, False]):
                # A frame with data between gaps: a short level mark at its value.
                p.setPen(dashed if frame_held[index] else solid)
                p.drawLine(QPointF(xs[index] - half, ys[index]), QPointF(xs[index] + half, ys[index]))
                self.face_channel_draw_count += 1

    def _in_face_row(self, point):
        top = self.face_row_y()
        return (self.expressions is not None and top <= point.y() < top + self.TRACK_HEIGHT
                and 0 <= point.x() <= self.width() - self.RIGHT)

    def _frame_at_x(self, x):
        width = max(1, self.width() - self.LEFT - self.RIGHT)
        return max(self.minimum(), min(self.maximum(), round(self.view_start + (x - self.LEFT) / width * self.span())))

    def expression_at(self, frame):
        index = bisect_right(self._expression_starts, frame) - 1
        if index >= 0 and frame < self._expression_ends[index]:
            return self.expressions[index]
        return None

    def expression_tooltip(self, point):
        if not self._in_face_row(point):
            return ''
        if point.x() < self.LEFT:
            return MODEL_ROW_TIP if self.expression_method == MODEL_NAME else FACE_ROW_TIP
        segment = self.expression_at(self._frame_at_x(point.x()))
        if segment is None:
            return 'No face data on this frame'
        first, end, label, held = segment
        return f'{label} · frames {first + 1}–{end}' + (' · held' if held else '') + '\n' + estimate_note(self.expression_method)

    def _expression_brush(self, label):
        _, dark, light, hatched = next(style for style in EXPRESSION_STYLES if style[0] == label)
        color = QColor(theme_color(dark, light))
        if label == 'neutral':
            color.setAlpha(NEUTRAL_ALPHA)
        return QBrush(color, Qt.BDiagPattern if hatched else Qt.SolidPattern), label != 'neutral' and not hatched

    def paint_expression_row(self, p):
        """Runs as opaque bars; held runs as thin bars. Bounded by the visible width."""
        y, height = self.face_row_y(), self.TRACK_HEIGHT
        self.expression_draw_count = 0  # Filled rectangles, bounded by the visible width.
        p.setPen(QColor(theme_color('#aaaaaa')))
        p.drawText(QRectF(ui_px(8), y, self.LEFT - ui_px(12), height), Qt.AlignVCenter, FACE_ROW_LABEL)
        if not self.expressions:
            return
        width = max(1, self.width() - self.LEFT - self.RIGHT)
        full = height - 5
        thin = max(1., round(full / 3))
        bars = {False: (y + 2, full), True: (y + 2 + (full - thin) / 2, thin)}
        brushes = {}

        def brush(label):
            if label not in brushes:
                brushes[label] = self._expression_brush(label)
            return brushes[label]

        def fill_run(rect, fill):
            if fill.style() != Qt.SolidPattern:
                tint = QColor(fill.color())
                tint.setAlpha(HATCH_TINT_ALPHA)
                p.fillRect(rect, tint)
            p.fillRect(rect, fill)
        p.save()
        p.setClipRect(QRectF(self.LEFT, y, width, height))
        per_pixel = self.span() / width
        lo = bisect_right(self._expression_ends, self.view_start)
        hi = bisect_right(self._expression_starts, self.view_start + self.span() + 1)
        if hi - lo > width:
            # More runs than pixels: one column per pixel, from the first run that reaches into it.
            for column in range(width):
                low = self.view_start + column * per_pixel
                index = bisect_right(self._expression_ends, low + .5)
                if index < len(self.expressions) and self._expression_starts[index] - .5 < low + per_pixel:
                    _, _, label, held = self.expressions[index]
                    top, bar = bars[held]
                    fill_run(QRectF(self.LEFT + column, top, 1, bar), brush(label)[0])
                    self.expression_draw_count += 1
        else:
            metrics = self.fontMetrics()
            for first, end, label, held in self.expressions[lo:hi]:
                left = max(self.LEFT, self.frame_x(first - .5))
                right = min(self.width() - self.RIGHT, self.frame_x(end - .5))
                top, bar = bars[held]
                rect = QRectF(left, top, max(1., right - left), bar)
                fill, solid = brush(label)
                fill_run(rect, fill)
                self.expression_draw_count += 1
                if not held and rect.width() >= metrics.horizontalAdvance(label) + ui_px(10):
                    p.setPen(QColor(SOLID_INK if solid else theme_color('#aaaaaa')))
                    p.drawText(rect, Qt.AlignCenter, label)
        p.restore()

    def mousePressEvent(self, event):
        if self._foot_press(event):return
        pos=event.position()
        if event.button()==Qt.LeftButton and self._in_face_seek_area(pos):
            self.setFocus(Qt.MouseFocusReason)
            self.setValue(self._position(event))
            event.accept()
            return
        if (self.object_contact_bounds is None and getattr(self,"contacts_supported",True) and event.button()==Qt.LeftButton and self.contact_summary_y()<=pos.y()<self.contact_detail_y()
                and self.LEFT<=pos.x()<=self.width()-self.RIGHT):
            self.setFocus(Qt.MouseFocusReason)
            self.setValue(self._position(event))
            event.accept()
            return
        if event.button() == Qt.MiddleButton:
            self._pan_origin = (event.position().x(), self.view_start)
            event.accept()
        elif event.button() == Qt.LeftButton:
            self._trim_drag = self._trim_handle(event)
            if self._trim_drag:
                self.trim_started.emit()
                self.setCursor(Qt.SizeHorCursor)
            elif self.playhead_rect().contains(event.position()):
                self.setFocus(Qt.MouseFocusReason)
                self._playhead_drag = (event.position().x(), self.value(),
                    self.span() / max(1, self.width() - self.LEFT - self.RIGHT))
                self.setSliderDown(True)
                self.setCursor(Qt.ClosedHandCursor)
            elif self._in_ruler(event):
                self.setFocus(Qt.MouseFocusReason)
                self.setValue(self._position(event))
                self._playhead_drag = (event.position().x(), self.value(),
                    self.span() / max(1, self.width() - self.LEFT - self.RIGHT))
                self.setSliderDown(True)
                self.setCursor(Qt.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._foot_move(event):return
        if self._pan_origin is not None:
            pixel, start = self._pan_origin
            self.view_start = start - (event.position().x() - pixel) * self.span() / max(1, self.width() - self.LEFT - self.RIGHT)
            self._clamp_view()
            self.update()
            event.accept()
        elif self._trim_drag:
            self._drag_trim(event)
            event.accept()
        elif self._playhead_drag is not None:
            self._drag_playhead(event)
            event.accept()
        else:
            foot=self._contact_row(event)
            if foot is not None and self.contact_edit_enabled and event.position().x()>=self.LEFT:
                _,mode=self._contact_hit(foot,event)
                self.setCursor(Qt.SizeHorCursor if mode in ('left','right') else Qt.OpenHandCursor if mode=='move' else Qt.CrossCursor)
            else:self.setCursor(Qt.OpenHandCursor if self.playhead_rect().contains(event.position())
                else Qt.PointingHandCursor if self._in_ruler(event) or self._in_face_seek_area(event.position())
                else Qt.SizeHorCursor if self._trim_handle(event) else Qt.ArrowCursor)
            event.accept()

    def mouseReleaseEvent(self, event):
        if self._foot_release(event):return
        if event.button() == Qt.MiddleButton:
            self._pan_origin = None
            event.accept()
        elif event.button() == Qt.LeftButton:
            if self._trim_drag:
                self._drag_trim(event)
                self._trim_drag = None
            elif self._playhead_drag is not None:
                self._drag_playhead(event)
                self._playhead_drag = None
                self.setSliderDown(False)
            self.setCursor(Qt.ArrowCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def event(self, event):
        if event.type()==QEvent.ToolTip:  # the Options group's words on its name and on each row's name
            point=QPointF(event.pos())
            text=self.expression_tooltip(point) or self.face_channel_tooltip(point) or self.contact_tooltip(point)
            if text:QToolTip.showText(event.globalPos(),text,self)
            else:QToolTip.hideText();event.ignore()
            return True
        return super().event(event)

    def wheelEvent(self, event):
        if (self.face_channel_scroll.maximum() > 0 and self.face_channel_at(event.position()) is not None
                and not event.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier)):
            # One band row per wheel notch; finer touchpad deltas add up to a row.
            self._face_wheel += event.angleDelta().y()
            rows = int(self._face_wheel / 120)
            self._face_wheel -= rows * 120
            self.face_channel_scroll.setValue(self.face_channel_scroll.value() - rows)
            event.accept()
            return
        if (self.contact_scroll.isVisible() and event.position().y()>=self.contact_detail_y()
                and not event.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier)):
            delta=event.pixelDelta().y() or round(event.angleDelta().y()*self.TRACK_HEIGHT/120)
            self.contact_scroll.setValue(self.contact_scroll.value()-delta)
            event.accept()
            return
        old_span = self.span()
        if event.modifiers() & Qt.ShiftModifier:
            self.view_start -= event.angleDelta().y() / 120 * old_span * .12
        else:
            fraction = max(0, min(1, (event.position().x() - self.LEFT) / max(1, self.width() - self.LEFT - self.RIGHT)))
            anchor = self.view_start + fraction * old_span
            total = max(1, self.maximum() - self.minimum())
            self.view_span = max(min(12, total), min(total, old_span * math.exp(-event.angleDelta().y() / 120 * .22)))
            self.view_start = anchor - fraction * self.view_span
        self._clamp_view()
        self.update()
        event.accept()

    def paintEvent(self, _):
        key = (current_appearance(), self.size(), self.devicePixelRatioF(), self.minimum(), self.maximum(), self.view_start,
               self.span(), self.fps, self.has_motion, self.clip_in, self.clip_out,self.contact_revision,self.contact_edit_enabled,self.contact_track_enabled,
               self.person_color,self.person_name,self.video_track_label,self.contacts_toggle.isChecked(),self.contact_scroll.value(),self.object_contact_bounds,
               self.options_toggle.isChecked(),self.contacts_supported,self.correction_tracks_visible,
               (self._foot_drag['foot'],self._foot_drag['index']) if self._foot_drag else None,self._selected_contact,
               self._contact_menu_row,self.expression_revision,self.face_channel_revision,
               self.face_channels_toggle.isChecked(),self.face_channel_scroll.value())
        if key != self._cache_key:
            ratio = self.devicePixelRatioF()
            cache = QPixmap(round(self.width() * ratio), round(self.height() * ratio))
            cache.setDevicePixelRatio(ratio)
            cache.fill(QColor(theme_color("#242424")))
            p = QPainter(cache)
            p.setFont(self.font())
            p.fillRect(0, 0, self.width(), self.RULER_HEIGHT, QColor(theme_color("#303030")))
            target = self.span() / max(1, (self.width() - self.LEFT) / ui_px(85))
            power = 10 ** math.floor(math.log10(max(1, target)))
            step = next((v * power for v in (1, 2, 5, 10) if v * power >= target), power * 10)
            first = math.ceil((self.view_start + 1) / step) * step - 1
            row_height = self.TRACK_HEIGHT
            rows = ((0, "Video", "#6289ad"), (1, "Motion", (self.person_color or "#6aa186") if self.has_motion else "#303030"))
            # Rows keep an editor-like height; extra panel space is available
            # below them for future channels rather than stretching controls.
            for row, label, color in rows:
                y = self.TRACK_TOP + row * row_height
                tint = QColor(color)
                tint.setAlpha(80)
                left, right = self.clip_edges() if row == 0 else (self.LEFT, self.width() - self.RIGHT)
                left, right = max(self.LEFT, left), min(self.width() - self.RIGHT, right)
                p.fillRect(QRectF(left, y + 2, max(0, right - left), row_height - 5), tint)
            if self.expressions is not None:
                self.paint_expression_row(p)
            if self.face_band_rows():
                self.paint_face_channels(p)
            self.paint_contact_tracks(p)
            # Draw the time grid above the translucent tracks. The visible tick
            # count remains bounded by viewport width, independent of duration.
            p.save()
            p.setClipRect(QRectF(self.LEFT, self.RULER_HEIGHT, max(1,self.width()-self.LEFT-self.RIGHT),self.height()-self.RULER_HEIGHT))
            minor_step = max(1,step//5)
            minor_first = math.ceil((self.view_start+1)/minor_step)*minor_step-1
            p.setPen(QPen(QColor(133,133,133,40),1))
            for frame in range(minor_first,math.ceil(self.view_start+self.span())+1,minor_step):
                x = self.frame_x(frame)
                p.drawLine(QPointF(x, self.RULER_HEIGHT),QPointF(x,self.height()))
            p.setPen(QPen(QColor(115,115,115,145),1))
            for frame in range(first,math.ceil(self.view_start+self.span())+1,step):
                x = self.frame_x(frame)
                p.drawLine(QPointF(x, self.RULER_HEIGHT),QPointF(x,self.height()))
            p.restore()
            p.setPen(QColor(theme_color("#999999")))
            p.drawText(ui_px(9), ui_px(17), "Frame")
            for frame in range(first,math.ceil(self.view_start+self.span())+1,step):
                x = self.frame_x(frame)
                p.setPen(QColor(theme_color("#b3b3b3")))
                p.drawText(QRectF(x-ui_px(35), ui_px(2), ui_px(70), ui_px(20)),Qt.AlignCenter,str(frame+1))
            for row,label,color in rows:
                y = self.TRACK_TOP + row * row_height
                p.setPen(QColor(theme_color("#aaaaaa")))
                p.drawText(QRectF(ui_px(8), y, ui_px(53), row_height), Qt.AlignVCenter, label)
                p.setPen(QColor(theme_color("#b1b9c1" if row == 0 else "#aebeb4")))
                text = self.video_track_label if row == 0 else ((self.person_name or "Body animation") if self.has_motion else "No motion data")
                left, right = self.clip_edges() if row == 0 else (self.LEFT, self.width() - self.RIGHT)
                left, right = max(self.LEFT, left), min(self.width() - self.RIGHT, right)
                p.drawText(QRectF(left + 12, y, max(0, right - left - 24), row_height), Qt.AlignVCenter, text)
            # Edge grips belong to the video clip, never to the playhead/ruler.
            p.setPen(QPen(QColor(theme_color("#a6bed5")), 1))
            left, right = self.clip_edges()
            for edge, direction in ((left, 1), (right, -1)):
                if self.LEFT <= edge <= self.width() - self.RIGHT:
                    p.fillRect(QRectF(edge if direction == 1 else edge - ui_px(6), ui_px(30), ui_px(6), ui_px(21)), QColor(139,177,211,150))
                    p.drawLine(QPointF(edge, ui_px(30)), QPointF(edge, ui_px(51)))
            p.end()
            self._cache, self._cache_key = cache, key
        p = QPainter(self)
        p.setFont(self.font())
        p.drawPixmap(0, 0, self._cache)
        self.paint_contact_selection(p)
        x = self.frame_x(self.value())
        p.setPen(QPen(QColor(theme_color("#74a6e0")), 1.4))
        p.drawLine(QPointF(x, ui_px(23)), QPointF(x, self.height()))
        p.setRenderHint(QPainter.Antialiasing)
        text = str(self.value() + 1)
        head = self.playhead_rect()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme_color("#477bb7")))
        p.drawRoundedRect(head, 3, 3)
        p.drawPolygon(QPolygonF([QPointF(x - ui_px(4), ui_px(21)), QPointF(x + ui_px(4), ui_px(21)), QPointF(x, ui_px(26))]))
        p.setPen(QColor("#ffffff"))
        p.drawText(head, Qt.AlignCenter, text)
