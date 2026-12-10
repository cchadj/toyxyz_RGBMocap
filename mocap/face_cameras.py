"""Use all cameras: the MAMMA multi-camera Track Face setting.

``face_cameras.json`` lives in the face project root (the people group). It is
separate from the Track Face options in ``project.json``: it applies only to
MAMMA projects with two or more cameras and defaults on for new captures. The
capture fingerprint reads only the saved value: an absent, unreadable or
false ``all_cameras`` keeps the single-camera capture. The GUI shows an
effective default and saves it before a face job.
"""
import json

FILE = 'face_cameras.json'
VERSION = 1
LIMIT = 64 * 1024


def saved(root):
    """Saved ``all_cameras`` value, or None when absent or unreadable."""
    path = root / FILE
    try:
        if not path.is_file() or path.stat().st_size > LIMIT:
            return None
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if (not isinstance(value, dict) or value.get('version') != VERSION
            or not isinstance(value.get('all_cameras'), bool)):
        return None
    return value['all_cameras']


def all_cameras(root):
    """Whether capture should use every camera; only an explicit true counts."""
    return saved(root) is True


def effective(root, views_available):
    """Value shown in the UI.

    Without a saved choice, a MAMMA project whose camera views resolve
    defaults to all cameras only while it has no face capture yet, so an
    existing single-camera capture stays valid and opens unchanged.
    """
    if not views_available:
        return False
    value = saved(root)
    if value is not None:
        return value
    from .face_data import FILE as CAPTURE
    return not (root / CAPTURE).is_file()


def save(root, all_cameras):
    from .storage import atomic_json
    atomic_json(root / FILE, dict(version=VERSION, all_cameras=bool(all_cameras)))
