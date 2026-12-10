"""Link the optional face worker to the ordinary offline processing queue."""
import json

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QLabel, QSizePolicy
from .face_data import FILE, face_options, manifest, root_for, saved_options
from .face_emotion import ESTIMATE_NOTE, MODEL_LABELS, MODEL_NAME, archive_method, estimate_note

FACE_OPTION_BOXES = (('sensitive_detection', 'face_sensitive'), ('jaw_from_lips', 'face_jaw'),
                     ('expression_model', 'face_expression_model'), ('steady_blinks', 'face_steady_blinks'))
QWIDGETSIZE_MAX = 16777215
READOUT_LEAD = ('Expression readout for the selected person: a rough label and the strongest tracked channels '
                'on this frame. ')
READOUT_TIP = READOUT_LEAD + ESTIMATE_NOTE


class FaceReadout(QLabel):
    """Compact expression text that elides instead of widening the viewport header."""
    resized = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.full = ''
        self.method = None  # Labelling method of the text (ExpressionTrack.method); None for the rule.
        self.setObjectName('muted')
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.hide()

    def show_text(self, text, method=None):
        if text == self.full and method == self.method and (not self.isHidden()) == bool(text):
            return
        from .tooltips import tooltip_text
        self.full, self.method = text, method
        self.setToolTip(tooltip_text(text + '\n\n' + READOUT_LEAD + estimate_note(method)) if text else '')
        self.elide()
        self.setVisible(bool(text))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.elide()
        self.resized.emit()

    def wanted(self):
        # Room for any label word (with the model's percentage); below it the Motion fps label gives way.
        metrics = self.fontMetrics()
        if self.method == MODEL_NAME:
            return max(metrics.horizontalAdvance(name + ' 100% …') for name in MODEL_LABELS)
        return metrics.horizontalAdvance('disgusted …')

    def elide(self):
        self.setText(self.fontMetrics().elidedText(self.full, Qt.ElideRight, max(0, self.width())))


class FaceWorkspace:
    def face_project(self):
        if self.project is None:
            return None
        root = self.people_root if self.people_root is not None else root_for(self.project)
        return root if (root/'input.mp4').is_file() else None

    def face_job(self):
        root = self.face_project()
        if root is None:
            return None
        arguments = ['--project',str(root)]
        if self.people_state is not None:
            selected = self.checked_people()
            if not selected:
                return None
            for person in selected:
                arguments += ['--person',str(person['id'])]
        arguments += ['--face-options',json.dumps(self.selected_face_options())]
        self.persist_face_cameras(root)
        return 'face_track',arguments

    def face_camera_views(self, root):
        """Whether the face project resolves two or more MAMMA camera views.

        Reads only small JSON files and checks that the videos exist; cached
        per project manifest so readiness updates do not repeat the reads.
        """
        if root is None:
            return False
        try:
            stamp = (root/'project.json').stat()
        except OSError:
            return False
        key = (root, stamp.st_size, stamp.st_mtime_ns)
        cached = getattr(self, '_face_views_cache', None)
        if cached is None or cached[0] != key:
            from .face_tracks import camera_views
            try:
                views, _ = camera_views(root, manifest(root))
            except (OSError, ValueError, KeyError, TypeError):
                views = None
            self._face_views_cache = (key, len(views) if views else 0)
        return self._face_views_cache[1] >= 2

    def sync_face_cameras(self, force=False):
        """Show Use all cameras for a multi-camera MAMMA face project and restore it.

        Restoring blocks the signal, so opening a project starts no job and
        writes nothing.
        """
        if not hasattr(self, 'face_all_cameras'):
            return
        try:
            root = self.face_project()
        except (OSError, ValueError, KeyError):
            root = None
        available = self.face_camera_views(root)
        if (force or root != getattr(self, '_face_cameras_root', None)
                or available != getattr(self, '_face_cameras_available', False)):
            from .face_cameras import effective
            with QSignalBlocker(self.face_all_cameras):
                self.face_all_cameras.setChecked(bool(available and effective(root, available)))
        self._face_cameras_root, self._face_cameras_available = root, available
        self.face_all_cameras.setVisible(available)

    def face_cameras_shown(self):
        """Visibility from the last sync only; readiness checks read nothing else."""
        root = getattr(self, '_face_cameras_root', None)
        if root is None or not getattr(self, '_face_cameras_available', False):
            return False
        try:
            return root == self.face_project()
        except (OSError, ValueError, KeyError):
            return False

    def persist_face_cameras(self, root):
        """Save the displayed camera choice before a face job needs it."""
        self.sync_face_cameras()
        if root is None or root != self._face_cameras_root or not self._face_cameras_available:
            return
        from .face_cameras import save, saved
        chosen = self.face_all_cameras.isChecked()
        if saved(root) != chosen:
            save(root, chosen)

    def face_all_cameras_toggled(self, enabled):
        try:
            root = self.face_project()
            if root is None or root != getattr(self, '_face_cameras_root', None) or not self._face_cameras_available:
                return
            from .face_cameras import save
            save(root, enabled)
        except (OSError, ValueError, KeyError) as error:
            with QSignalBlocker(self.face_all_cameras):
                self.face_all_cameras.setChecked(not enabled)
            self.status.setText('Cannot save the face camera option: '+str(error))
            return
        self.update_face_overlay(refresh=True)
        self.face_options_toggled()

    def selected_face_options(self):
        return {key: getattr(self, name).isChecked() for key, name in FACE_OPTION_BOXES}

    def restore_face_options(self, options):
        options = face_options(options)
        for key, name in FACE_OPTION_BOXES:
            box = getattr(self, name)
            with QSignalBlocker(box):
                box.setChecked(options[key])

    def face_options_toggled(self, _checked=False):
        # The face job saves the options; it tracks again only if a capture option changed.
        if self.track_face.isChecked():
            self.track_face_toggled(True)

    def face_playback_archive(self, root):
        from .face_playback import FacePlayback

        if not hasattr(self, '_face_playback'):
            self._face_playback = FacePlayback(self)
            self._face_playback.changed.connect(self.face_playback_ready)
        return self._face_playback.request(root)

    def face_playback_ready(self):
        cache = self._face_playback
        if cache.closed:
            return
        if cache.error:
            self.log.append('Face playback unavailable: ' + cache.error)
        self._stream_frame = None
        self.update_face_overlay(refresh=True)

    def close_face_playback(self):
        if hasattr(self, '_face_playback'):
            self._face_playback.close()

    def neutral_face_person(self):
        item = self.people_list.currentItem()
        if item is not None and isinstance(item.data(Qt.UserRole), str):
            raise ValueError('Select a person in the People list, rather than a character.')
        person = self.current_person()
        if person is None or not isinstance(person.get('id'), int):
            raise ValueError('Select a person in the People list first.')
        return person

    def update_neutral_face_controls(self, archive):
        if not hasattr(self, 'set_neutral_face'):
            return
        ready = archive is not None and not self.busy and not self.contact_saving
        try:
            person = self.neutral_face_person()
            ident = person['id']
            ready = ready and ident in archive.index
        except (ValueError, AttributeError):
            person, ident, ready = None, None, False
        frame = archive.neutral_frames.get(ident) if archive is not None else None
        name = person.get('name', 'Person ' + str(ident)) if person else 'Face'
        self.set_neutral_face.setEnabled(bool(ready))
        self.reset_neutral_face.setEnabled(bool(ready and frame is not None))
        self.neutral_face_note.setText(name + (' · Neutral frame ' + str(frame + 1)
                                               if frame is not None else ' · Neutral: Default'))
        self.update_face_readout()
        self.update_face_timeline()

    def face_timeline_data(self):
        """(segments, channels) of the selected person, or None to hide the Face row; no file access.

        Uses the overlay's prepared archive (so Track Face must be on), the person
        and timing the readout uses, and is memoised on those inputs. ``channels``
        is (names, values, samples, held) for ``TimelineSlider.set_face_channels``:
        the archive's (capture frames, channels) values of that person, not
        copied, and per timeline frame the held capture sample (-1 without face
        data) and whether it is held, the same samples the labels come from.
        """
        archive = self.motion_view.face_archive
        if (archive is None or self.model_choice.currentData() == 'vidihand2'
                or getattr(archive, 'expressions', None) is None):
            return None
        try:
            ident = self.neutral_face_person()['id']
        except (ValueError, AttributeError, KeyError, TypeError):
            return None
        if ident not in archive.index:
            return None
        slot, count = archive.index[ident], self.slider.maximum() + 1
        if self.people_state:
            scene = self.scene_data
            if scene is None:
                return None
            preferred = scene.by_project.get(self.project)
            if preferred is not None and preferred.ident != ident:
                preferred = None
            fps = self.info['fps'] if self.info else 30
            inputs = ('scene', archive, slot, count, scene, preferred, self.source_offset, fps)
        else:
            state = getattr(self, '_face_readout_state', None)
            if state is None or getattr(self, '_face_readout_project', None) != self.project:
                return None
            inputs = ('video', archive, slot, count, state)
        memo = getattr(self, '_face_timeline_memo', None)
        same = lambda a, b: a is b or (isinstance(a, (int, float, str)) and type(a) is type(b) and a == b)
        if memo is not None and len(memo[0]) == len(inputs) and all(map(same, memo[0], inputs)):
            return memo[1]
        from . import face_timeline
        held = archive.held[slot]
        if inputs[0] == 'scene':
            samples, is_held = face_timeline.scene_samples(held, count, self.source_offset, fps,
                                                           scene.spans.get(ident, []), archive.info, preferred)
        else:
            samples, is_held = face_timeline.single_video_samples(held, count, state, archive.info)
        labels = face_timeline.sample_labels(archive.expressions[slot].labels, samples)
        result = (face_timeline.segments(labels, is_held, archive.expressions[slot].names),
                  (tuple(archive.channels), archive.values[slot], samples, is_held))
        self._face_timeline_memo = (inputs, result)
        return result

    def face_timeline_segments(self):
        """Face row runs for the selected person, or None to hide the row; see face_timeline_data."""
        data = self.face_timeline_data()
        return None if data is None else data[0]

    def face_timeline_channels(self):
        """Channel graph data for the Face row's band, or None; see face_timeline_data."""
        data = self.face_timeline_data()
        return None if data is None else data[1]

    def update_face_timeline(self, *_):
        slider = getattr(self, 'slider', None)
        if slider is None or not hasattr(slider, 'set_expressions'):
            return
        try:
            segments = self.face_timeline_segments()
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            segments = None
        slider.set_expressions(segments, self.face_expression_method())
        if not hasattr(slider, 'set_face_channels'):
            return
        try:
            channels = self.face_timeline_channels() if segments is not None else None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            channels = None
        slider.set_face_channels(*(channels or (None,)))

    def face_expression_method(self):
        """Labelling method of the overlay archive's expressions (the rule of thumb without one)."""
        return archive_method(getattr(self.motion_view, 'face_archive', None))

    def face_readout_text(self):
        """Readout for the presented frame from the prepared overlay archive; no file access."""
        archive = self.motion_view.face_archive
        if (archive is None or not self.face_overlay.isChecked() or self.model_choice.currentData() == 'vidihand2'
                or getattr(archive, 'expressions', None) is None):
            return ''
        try:
            ident = self.neutral_face_person()['id']
        except (ValueError, AttributeError, KeyError, TypeError):
            return ''
        if ident not in archive.index:
            return ''
        project, frame = self.project, self.motion_view.index
        if self.people_state:
            if self.scene_data is None:
                return ''
            current = self.scene_data.take_at(ident, self.motion_view.scene_time, self.project)
            if current is None:
                return ''
            take, frame = current
            project, state = take.project, dict(start=take.start, fps=take.fps, person_id=ident)
        else:
            state = getattr(self, '_face_readout_state', None)
            if state is None or getattr(self, '_face_readout_project', None) != self.project:
                return ''
        slot, sample, index = archive.resolve(project, frame, person=ident, state=state)
        if slot < 0:
            return ''
        if sample < 0:
            return 'Face: no detection yet'
        from .face_emotion import readout
        text = readout(archive.expressions[slot], sample, archive.channels)
        return text if sample == index else f'held from {sample + 1} · ' + text

    def update_face_readout(self, *_):
        label = getattr(self, 'face_readout', None)
        if label is None:
            return
        try:
            text = self.face_readout_text()
        except (ValueError, KeyError, IndexError, TypeError):
            text = ''
        label.show_text(text, self.face_expression_method())
        self.fit_face_readout()

    def fit_face_readout(self):
        """Share the header's free space: the readout first gets room for its label word, then the
        Motion fps label keeps the width it needs and the readout takes the rest."""
        label, fps = getattr(self, 'face_readout', None), getattr(self, 'viewport_fps_label', None)
        if label is None or fps is None:
            return
        limit = QWIDGETSIZE_MAX
        if label.full:
            space = label.width() + (fps.width() if not fps.isHidden() else 0)
            limit = max(0, min(fps.sizeHint().width(), space - label.wanted()))
        fps.setMaximumWidth(limit)

    def set_current_neutral_face(self):
        if self.busy or self.contact_saving:
            return
        try:
            from .face_neutral import set_neutral
            root = self.face_project()
            archive = self.face_playback_archive(root)
            if archive is None:
                raise ValueError('Wait for the saved face tracking data to load, or run Track Face first.')
            person = self.neutral_face_person()
            project, frame = self.project, self.motion_view.index
            if self.people_state:
                if self.scene_data is None:
                    raise ValueError('Wait for the people scene to load.')
                current = self.scene_data.take_at(person['id'], self.motion_view.scene_time, self.project)
                if current is None:
                    raise ValueError('This person has no take at the current timeline position.')
                take, frame = current
                project = take.project
            slot, sample, source = archive.resolve(project, frame, person=person['id'])
            if sample < 0 or sample != source:
                raise ValueError('Choose a frame where this person’s face was tracked successfully, rather than a held expression.')
            self.stop_playback()
            set_neutral(archive, person['id'], int(source))
            self._stream_frame = None
            self.update_face_overlay(refresh=True)
            self.status.setText(person.get('name', 'Person') + ' neutral face set at capture frame ' + str(source + 1) + '.')
        except (OSError, ValueError, KeyError, IndexError) as error:
            self.status.setText('Cannot set neutral face: ' + str(error))

    def reset_current_neutral_face(self):
        if self.busy or self.contact_saving:
            return
        try:
            from .face_neutral import reset_neutral
            root = self.face_project()
            if root is None:
                return
            person = self.neutral_face_person()
            reset_neutral(root, person['id'])
            self._stream_frame = None
            self.update_face_overlay(refresh=True)
            self.status.setText(person.get('name', 'Person') + ' neutral face reset.')
        except (OSError, ValueError, KeyError) as error:
            self.status.setText('Cannot reset neutral face: ' + str(error))

    def update_face_overlay(self, refresh=False):
        self.sync_face_cameras()
        enabled = self.track_face.isChecked()
        archive = None
        try:
            # Also let active streaming reuse this preparation when overlay is off.
            root = self.face_project()
            archive = self.face_playback_archive(root)
        except (OSError, ValueError, KeyError):
            root = None
        visible_archive = archive if enabled else None
        key = (root, id(visible_archive)) if enabled and root is not None else None
        if (refresh or key != getattr(self, '_face_overlay_key', None)
                or getattr(self, '_face_readout_project', None) != self.project):
            # Single-video timing for the readout, read here rather than on every frame and renewed
            # whenever the overlay's own per-project manifests are.
            self._face_readout_project, self._face_readout_state = self.project, None
            if self.project is not None and not self.people_state:
                try:
                    self._face_readout_state = manifest(self.project)
                except (OSError, ValueError):
                    pass
        if refresh or key != getattr(self, '_face_overlay_key', None):
            self._face_overlay_key = key
            self.motion_view.face_archive = visible_archive
            self.motion_view.face_surfaces.clear()
            self.motion_view.face_manifests.clear()
            self.motion_view.update()
        self.update_neutral_face_controls(archive)

    def restore_track_face(self, enabled):
        with QSignalBlocker(self.track_face):
            self.track_face.setChecked(enabled is True)
        self.restore_face_options(self.saved_face_options())
        self.sync_face_cameras(force=True)
        self.update_face_overlay()

    def saved_face_options(self):
        # The options of the saved capture; a project without one starts from the defaults.
        root = self.face_project()
        try:
            state = manifest(root) if root is not None else {}
        except (OSError, ValueError):
            state = {}
        if root is not None and ('face_options' in state or (root/FILE).is_file()):
            return saved_options(root, state)
        defaults = self.default_groups()
        return defaults and defaults['face_options']

    def track_face_toggled(self, enabled):
        self.update_face_overlay(refresh=True)
        if enabled and not self.busy and not self.contact_saving:
            try:
                job=self.face_job()
                if job is not None:
                    self.start_jobs([job])
            except (OSError,ValueError) as error:
                self.status.setText('Face tracking unavailable: '+str(error))

    def queue_face_after_reconstruction(self):
        if self.model_choice.currentData()=='vidihand2':
            return
        if (self.jobs or self.failed or self.cancelled or not self.track_face.isChecked()
                or not self._batch_has_motion or self.current_stage not in
                ('export','flow_export','gemx_reconstruct','mamma_publish','prompthmr_publish')):
            return
        try:
            job=self.face_job()
            if job is not None:
                self.jobs.append(job)
        except (OSError,ValueError) as error:
            self.log.append('Face tracking unavailable: '+str(error))
