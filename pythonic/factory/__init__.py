"""
The factory content shipped with Pythonic, read-only.

- ``presets/``: one JSON preset per drum machine of ``PRESET_MACHINES`` (505,
  606, 626, 707, 727, 808, 909, CR-78: that machine's kit and the patterns written
  for it), then one per genre of ``GENRES`` (House, Techno, Fast, Downtempo:
  up to twelve patterns of that genre on the factory kit that suits them),
  each with every factory kit in programs 1-12 (``MACHINES`` order). Built by
  a local script (not in the repository).
- ``drum_patches.json``: fitted drum patches, as channel sounds: those fitted
  to TR-8 samples (eight of them are the TR-8 kit), then every take fitted to
  the samples of a machine whose fit is done ("808 Kick 01" .. "808 Snare 52").
- ``drum_ratings.json``: the grade by ear of each of those drum patches that has
  one (``ratings()``: 1 awful, 2 weak, 3 good, 4 perfect).
- the factory kits (``kits()``, those programs: the preset machines' kits
  plus the CR-8000, DMX, LM2 and TR-8 kits) and the factory drum patches
  (``patches()``: every channel sound of every kit, then the other drum
  patches of ``drum_patches.json``, by name).
"""

import copy
import functools
import json
import os
from pathlib import Path

PRESETS_DIR = Path(__file__).resolve().parent / 'presets'
PATCHES_FILE = Path(__file__).resolve().parent / 'drum_patches.json'
RATINGS_FILE = Path(__file__).resolve().parent / 'drum_ratings.json'
# The factory kits, in kit (program) order
MACHINES = ('505', '606', '626', '707', '727', '808', '909', 'CR-78', 'CR-8000', 'DMX', 'LM2', 'TR-8')
# The machines the factory drum patches are fitted to, as their names start
PATCH_MACHINES = ('505', '606', '626', '707', '727', '808', '909', 'CR-78', 'CR-8000', 'TR-8', 'DR-55', 'DR-110',
                  'DMX', 'LM2', 'Drumulator', 'SP-12', 'SP-1200', 'RZ-1', 'AirBase 99', 'Minipops')
# The machines with a factory preset, in machine order
PRESET_MACHINES = ('505', '606', '626', '707', '727', '808', '909', 'CR-78')
# The genres with a factory preset, after the machines
GENRES = ('House', 'Techno', 'Fast', 'Downtempo')


def preset_files():
    """The file names of the factory presets: the machines', then the genres'."""
    return [f'{m} Beats.json' for m in PRESET_MACHINES + GENRES if (PRESETS_DIR / f'{m} Beats.json').is_file()]


def preset_path(name):
    """The path of a factory preset given by file name or name ("808 Beats")."""
    name = str(name)
    for file in preset_files():
        if name in (file, file[:-len('.json')]):
            return PRESETS_DIR / file
    raise ValueError(f'not a factory preset: {name!r}')


def is_factory_path(path):
    """Is ``path`` inside the factory presets folder?"""
    if not path:
        return False
    try:
        return os.path.commonpath([os.path.realpath(path), os.path.realpath(PRESETS_DIR)]) == \
            os.path.realpath(PRESETS_DIR)
    except ValueError:  # another drive (Windows)
        return False


def kits():
    """The factory kits: the stored program of each machine, in machine order
    (programs 1-12 of every factory preset)."""
    files = preset_files()
    if not files:
        return []
    with open(PRESETS_DIR / files[0], encoding='utf-8') as f:
        slots = json.load(f)['programs']['slots']
    return [slots[str(i)] for i in range(len(MACHINES))]


def _stamps():
    """When the files the factory drum patches come from last changed."""
    files = preset_files()
    paths = [PATCHES_FILE] + ([PRESETS_DIR / files[0]] if files else [])
    return tuple(p.stat().st_mtime_ns if p.is_file() else None for p in paths)


@functools.lru_cache(maxsize=2)
def _patches(stamps):
    fitted = {}
    if PATCHES_FILE.is_file():
        with open(PATCHES_FILE, encoding='utf-8') as f:
            fitted = {sound['name']: sound for sound in json.load(f)['patches']}
    found, names = [], set()
    for kit in kits():
        for sound in kit['channels']:
            if sound['name'] not in names:
                # its drum patch, not the kit's copy: a kit sets the levels of its mix
                found.append((sound['name'], fitted.get(sound['name'], sound)))
                names.add(sound['name'])
    found += sorted(((name, sound) for name, sound in fitted.items() if name not in names), key=lambda p: p[0])
    return tuple(found), dict(found)


def patches():
    """The factory drum patches: (name, sound) of every channel of every
    factory kit, in machine then channel order ("505 Kick 01", ...; a sound two
    kits share comes once), then the drum patches of drum_patches.json the
    kits leave out, in name order. A sound of drum_patches.json comes at its own level,
    not that of a kit's mix. Read once while the files stay the same:
    the sounds are not to be changed (patch() gives a copy)."""
    return list(_patches(_stamps())[0])


def patch(name):
    """The sound of the factory drum patch called ``name`` (a copy)."""
    try:
        return copy.deepcopy(_patches(_stamps())[1][name])
    except KeyError:
        raise ValueError(f'not a factory drum patch: {name!r}') from None


def patch_machine(name):
    """The machine of ``PATCH_MACHINES`` a factory drum patch is fitted to, or ''."""
    return next((m for m in PATCH_MACHINES if str(name).startswith(m + ' ')), '')


def ratings():
    """The grade by ear of the factory drum patches that have one: {name: 1..4}
    (awful, weak, good, perfect)."""
    if not RATINGS_FILE.is_file():
        return {}
    with open(RATINGS_FILE, encoding='utf-8') as f:
        return json.load(f)
