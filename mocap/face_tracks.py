"""Use saved body and camera results to locate faces in published scenes."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .people_store import safe_child
from .result_artifacts import file_stat


@dataclass(frozen=True)
class FaceTake:
    first: int
    end: int
    project: Path
    trajectory: Path | None

    @property
    def joints(self):
        return self.project / 'initial_joints.npz'

    @property
    def camera(self):
        return self.project / 'scene_camera.json'

    def identity(self, root):
        paths = [self.joints, self.camera]
        if self.trajectory is not None:
            paths.append(self.trajectory)
        return [self.first, self.end, [(p.relative_to(root).as_posix(), file_stat(p)) for p in paths]]


def projected_takes(root, person):
    takes = []
    for row in person['takes']:
        project = safe_child(root, row['project'])
        camera = project / 'scene_camera.json'
        if not camera.is_file() or not (project / 'initial_joints.npz').is_file():
            continue
        record = json.loads(camera.read_text(encoding='utf-8'))
        trajectory = None
        if record.get('camera_track'):
            trajectory = (project / record['camera_track']['path']).resolve()
            if not trajectory.is_relative_to(root) or not trajectory.is_file():
                continue
        takes.append(FaceTake(row['first'], row['end'], project, trajectory))
    return tuple(takes)


def project_boxes(joints, matrices, intrinsics, width, height):
    # SMPL-X joints 0, 12 and 15 are the pelvis, neck and head. Use torso
    # length to size the crop even during crouching or when legs are occluded.
    pelvis, neck, head = joints[:, [0, 12, 15]].transpose(1, 0, 2)
    torso = np.linalg.norm(neck - pelvis, axis=1)
    position = np.einsum('nij,nj->ni', matrices[:, :3, :3], head) + matrices[:, :3, 3]
    depth = position[:, 2]
    pixels = position @ intrinsics.T
    uv = pixels[:, :2] / np.maximum(depth[:, None], .01)
    scale = 3.1 * torso * intrinsics[1, 1] / np.maximum(depth, .01)
    observed = ((depth > .05) & np.isfinite(uv).all(axis=1) & np.isfinite(scale)
                & (scale > 25) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    scale = np.clip(scale, 25., max(width, height) * 2.)
    x, y = uv.T
    boxes = np.stack((x - .19*scale, y - .132*scale, x + .19*scale, y + .868*scale), axis=1)
    return boxes, observed


def read_projected(takes, info, view=None):
    """Per-frame face search boxes from saved joints.

    Without ``view`` this projects through each take's saved scene camera
    (the primary camera). With a ``CameraView`` it projects the same joints
    through that fixed calibrated camera instead; takes are skipped by the
    same rules, so the primary view reproduces the default result.
    """
    from .scene_camera import read_camera

    count = info['frames']
    boxes = np.zeros((count, 4), np.float32)
    observed = np.zeros(count, bool)
    for take in takes:
        first, end = take.first, take.end
        if not 0 <= first < end <= count or observed[first:end].any():
            raise ValueError('Invalid saved actor frame range for face capture.')
        camera = read_camera(take.project)
        if camera is None:
            continue
        if view is not None:
            if take.trajectory is not None:  # Moving cameras have no fixed views.
                continue
            matrices = np.broadcast_to(view.world_to_camera, (end-first, 4, 4))
            intrinsics, width, height = view.K, view.width, view.height
        else:
            intrinsics, width, height = np.asarray(camera['K']), info['width'], info['height']
            if take.trajectory is None:
                matrices = np.broadcast_to(np.asarray(camera['world_to_camera']), (end-first, 4, 4))
            else:
                track = camera['camera_track']
                if (track['stat'] != file_stat(take.trajectory) or track['fps'] != info['fps']
                        or abs(track['start'] - info['start']) > 1e-6):
                    continue
                with np.load(take.trajectory, allow_pickle=False) as archive:
                    matrices = archive['world_to_camera'][first:end]
        with np.load(take.joints, allow_pickle=False) as archive:
            joints = archive['joints']
        if (matrices.shape != (end-first, 4, 4) or joints.shape != (end-first, 22, 3)
                or not np.isfinite(matrices).all()):
            raise ValueError('Saved joints or camera do not cover the face capture range.')
        boxes[first:end], observed[first:end] = project_boxes(joints, matrices, intrinsics, width, height)
    return boxes, observed


def read_bodies(takes, count):
    """Saved joints (count, 22, 3) and global head rotations (count, 3, 3).

    Frames outside the takes are NaN, as are head rotations of takes saved
    without ``rotations``; the flag reports such takes.
    """
    joints = np.full((count, 22, 3), np.nan)
    heads = np.full((count, 3, 3), np.nan)
    missing = False
    for take in takes:
        first, end = take.first, take.end
        if not 0 <= first < end <= count:
            raise ValueError('Invalid saved actor frame range for face capture.')
        with np.load(take.joints, allow_pickle=False) as archive:
            values = archive['joints']
            rotations = archive['rotations'][:, 15] if 'rotations' in archive.files else None
        if values.shape != (end-first, 22, 3):
            raise ValueError('Saved joints do not cover the face capture range.')
        joints[first:end] = values
        if rotations is not None and rotations.shape == (end-first, 3, 3) and np.isfinite(rotations).all():
            heads[first:end] = rotations
        else:
            missing = True
    return joints, heads, missing


# Camera views ------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class CameraView:
    """One calibrated MAMMA camera: working video, pixels and Y-up extrinsics."""
    name: str
    video: Path
    width: int
    height: int
    K: np.ndarray
    world_to_camera: np.ndarray

    @property
    def center(self):
        rotation, translation = self.world_to_camera[:3, :3], self.world_to_camera[:3, 3]
        return -rotation.T @ translation


def camera_views(root, info):
    """Ordered camera views of a MAMMA people group, primary first.

    Returns ``(views, '')`` for two or more usable cameras, otherwise
    ``(None, reason)``. Only small JSON files are read and videos are checked
    for existence; nothing is decoded or written.
    """
    from . import box_export
    from .face_data import view_names

    if (info.get('pipeline', {}).get('model') != 'mamma' or not info.get('mamma_work')
            or info.get('workspace_root') is None):
        return None, 'this is not a multi-camera MAMMA project'
    try:
        work, _ = box_export.mamma_work(Path(root).resolve(), info)
        entries, calibration = box_export.mamma_cameras(work)
        if len(entries) < 2:
            return None, 'the project has only one camera'
        if entries[0]['id'] != view_names(info)[0]:
            return None, 'the first camera does not match the face tracking clip'
        views = []
        for entry in entries:
            (width, height), K, matrix = box_export.mamma_camera(entry, calibration[entry['id']])
            video = work/'videos'/(entry['id'] + '.mp4')
            if not video.is_file():
                return None, f'the working video of camera {entry["id"]} is missing'
            views.append(CameraView(entry['id'], video, width, height, K, matrix))
        if [views[0].width, views[0].height] != [int(info['width']), int(info['height'])]:
            return None, 'the first camera size differs from the face tracking clip'
        return views, ''
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        return None, f'the saved camera data cannot be used ({error})'


def views_identity(views):
    """Fingerprint entry for a multi-camera capture."""
    from .face_multiview import FUSION_VERSION
    work = views[0].video.parent.parent
    return ['all_cameras', FUSION_VERSION, [[view.name, file_stat(view.video)] for view in views],
            file_stat(work/'inputs.json'), file_stat(work/'camera-world.json')]
