"""
The factory presets (pythonic/factory/presets): one per machine of
PRESET_MACHINES (its kit and its patterns), then one per genre of GENRES (the
patterns of that genre on one of the factory kits), each loading through the
core with every factory kit in programs 1-12 (MACHINES order), opening on the
kit it plays. The TR-8 kit and the 505, 606, 707, 808, 909, CR-8000, DMX and
LM2 kits are fitted drum patches of drum_patches.json.
"""

import copy
import json

import pytest

from pythonic import factory
from pythonic.app.programs import kit_name
from pythonic.factory import GENRES, MACHINES, PATCHES_FILE, PRESET_MACHINES, PRESETS_DIR
from pythonic.pattern_manager import MAX_PATTERN_LENGTH, PatternManager
from tests.test_preset_io_core import TESTS, make_core, run, sounds  # noqa: F401 (fixture)

FACTORY_PRESETS = [PRESETS_DIR / f'{name} Beats.json' for name in PRESET_MACHINES + GENRES]
# The TR-8 kit, in the 909's channel layout
TR8_KIT = ['TR-8 Kick 01', 'TR-8 Tom 01', 'TR-8 Tom 02', 'TR-8 Clap 01', 'TR-8 Snare 01',
           'TR-8 Tom 05', 'TR-8 Rim 01', 'TR-8 Closed Hat 01']
# The kits made of fitted drum patches (the takes in drum_patches.json)
FITTED_KITS = ('505', '606', '707', '808', '909', 'CR-8000', 'DMX', 'LM2')


def fitted_patches():
    """The drum patches of drum_patches.json, by name."""
    with open(PATCHES_FILE, encoding='utf-8') as f:
        return {sound['name']: sound for sound in json.load(f)['patches']}


def play(core, stored):
    """The channel sounds of stored kit sounds, loaded over the init sound."""
    for channel, sound in zip(core.synth.channels, stored):
        channel.set_parameters({**copy.deepcopy(core.init_sound), **copy.deepcopy(sound)})
    return sounds(core)


@pytest.fixture
def machine_sounds(make_core):
    """The sounds of each factory kit, as the core plays them."""
    core = make_core()
    return {machine: play(core, kit['channels']) for machine, kit in zip(MACHINES, factory.kits())}


def test_the_factory_has_one_preset_per_machine():
    assert sorted(p.name for p in PRESETS_DIR.glob('*.json')) == sorted(p.name for p in FACTORY_PRESETS)


def test_every_factory_kit_has_eight_named_sounds():
    kits = factory.kits()
    assert len(kits) == len(MACHINES)
    for machine, kit in zip(MACHINES, kits):
        assert len(kit['channels']) == 8, machine
        assert all(sound['name'] for sound in kit['channels']), machine


def test_the_tr_8_kit_is_its_fitted_drum_patches(make_core, machine_sounds):
    core = make_core()
    fitted = fitted_patches()
    assert machine_sounds['TR-8'] == play(core, [fitted[name] for name in TR8_KIT])


def test_the_fitted_kits_are_takes_shipped_as_drum_patches():
    fitted = fitted_patches()
    for machine in FITTED_KITS:
        for sound in factory.kits()[MACHINES.index(machine)]['channels']:
            assert sound['name'].startswith(f'{machine} '), (machine, sound['name'])
            # a kit may set the level of a take for its mix, never louder, and nothing else
            assert {**fitted[sound['name']], 'level_db': sound['level_db']} == sound, (machine, sound['name'])
            assert sound['level_db'] <= fitted[sound['name']]['level_db'], (machine, sound['name'])


def test_the_909_kit_is_mixed_and_its_drum_patches_keep_their_own_level():
    kit = {s['name']: s['level_db'] for s in factory.kits()[MACHINES.index('909')]['channels']}
    assert list(kit) == ['909 Kick 39', '909 Snare 97', '909 Low Tom 58', '909 Rim 01', '909 Clap 52 Dry',
                         '909 Closed Hat 14', '909 Open Hat 12', '909 Ride 14']
    fitted = fitted_patches()
    down = {name: fitted[name]['level_db'] - level for name, level in kit.items()}
    assert down['909 Kick 39'] == 0.0 and down['909 Ride 14'] == pytest.approx(11.0, abs=0.01)
    for name in kit:
        assert factory.patch(name) == fitted[name]


def test_the_808_kit_is_its_chosen_fitted_takes_and_every_take_is_a_drum_patch():
    kit = [sound['name'] for sound in factory.kits()[MACHINES.index('808')]['channels']]
    assert kit == ['808 Kick 28', '808 Snare 03', '808 Mid Tom 01', '808 Rim 02', '808 Clap 24',
                   '808 Cowbell 06', '808 Closed Hat 01', '808 Open Hat 18']
    fitted = fitted_patches()
    takes = [name for name in fitted if name.startswith('808 ')]
    assert set(kit) <= set(takes) and len(takes) == 294
    for name in kit:
        assert fitted[name] == factory.kits()[MACHINES.index('808')]['channels'][kit.index(name)]


def test_the_505_and_cr_8000_kits_are_the_takes_approved_by_ear():
    kits = {m: [s['name'] for s in kit['channels']] for m, kit in zip(MACHINES, factory.kits())}
    assert kits['505'] == ['505 Kick 01', '505 High Conga 01', '505 Rim 01', '505 Clap 01', '505 Snare 01',
                           '505 Low Conga 01', '505 High Tom 01', '505 Closed Hat 01']
    assert kits['CR-8000'] == ['CR-8000 Kick 04', 'CR-8000 Snare 02', 'CR-8000 High Tom 02', 'CR-8000 Rim 01',
                               'CR-8000 Clap 03', 'CR-8000 Cowbell 01', 'CR-8000 Closed Hat 04',
                               'CR-8000 Open Hat 01']
    fitted = fitted_patches()
    assert sum(name.startswith('505 ') for name in fitted) == 35
    assert sum(name.startswith('CR-8000 ') for name in fitted) == 37


def kit_of(name):
    """The factory kit a factory preset plays: a machine preset its machine's."""
    with open(PRESETS_DIR / f'{name} Beats.json', encoding='utf-8') as f:
        return json.load(f)['kit'][len('factory:'):]


def test_a_machine_preset_plays_its_machine_and_a_genre_preset_a_factory_kit():
    assert [kit_of(m) for m in PRESET_MACHINES] == list(PRESET_MACHINES)
    assert all(kit_of(g) in MACHINES for g in GENRES)


@pytest.mark.parametrize('name', PRESET_MACHINES + GENRES)
def test_a_factory_preset_plays_its_kit_and_patterns(make_core, machine_sounds, name):
    core = make_core()
    machine = kit_of(name)

    result = run(core, 'preset.load', path=str(PRESETS_DIR / f'{name} Beats.json'))

    assert result['format'] == 'json' and result['name'] == f'{name} Beats'
    assert sounds(core) == machine_sounds[machine]
    assert core.get('program.current') == MACHINES.index(machine) + 1
    assert core.get('kit.current') == f'factory:{machine}'
    patterns = core.pattern_manager.patterns
    assert [p.name for p in patterns] == PatternManager.PATTERN_NAMES
    played = [any(step.trigger for lane in p.channels for step in lane.steps) for p in patterns]
    assert played[0] and played == sorted(played, reverse=True)  # the patterns first, then the empty slots
    for pattern, used in zip(patterns, played):
        if used:
            assert pattern.length % 16 == 0 and pattern.length <= MAX_PATTERN_LENGTH, pattern.name


def test_the_factory_presets_hold_every_groove_once():
    # the 64 grooves are shared out among the presets, none left out; the 505's
    # preset holds twelve patterns of its own
    used = 0
    for path in FACTORY_PRESETS:
        with open(path, encoding='utf-8') as f:
            document = json.load(f)
        used += sum(any(step['trigger'] for lane in p['channels'] for step in lane['steps'])
                    for p in document['patterns']['patterns'])
    assert used == 64 + 12


@pytest.mark.parametrize('machine', PRESET_MACHINES)
def test_programs_1_to_12_are_the_factory_kits(make_core, machine_sounds, machine):
    core = make_core()
    run(core, 'preset.load', path=str(PRESETS_DIR / f'{machine} Beats.json'))

    assert core.get('program.occupied') == [True] * len(MACHINES) + [False] * (16 - len(MACHINES))
    for program, kit in enumerate(MACHINES, start=1):
        run(core, 'program.select', program=program)
        assert sounds(core) == machine_sounds[kit], (program, kit)


# ---------------------------------------------------------------------------
# the core's factory addresses and verbs
# ---------------------------------------------------------------------------

def act(core, verb, **args):
    action_id = core.act(verb, **args)
    return core.wait(action_id)


def test_the_core_lists_the_factory_presets_in_machine_order(make_core):
    core = make_core()
    assert core.get('factory.presets') == [f'{m} Beats.json' for m in PRESET_MACHINES + GENRES]


@pytest.mark.parametrize('name', ['808 Beats', '808 Beats.json'])
def test_a_factory_preset_loads_by_name(make_core, machine_sounds, name):
    core = make_core()
    assert core.get('preset.factory') is False
    version = core.poll()['version']

    result = run(core, 'preset.load', factory=name)

    assert result == {'path': str(PRESETS_DIR / '808 Beats.json'), 'name': '808 Beats', 'format': 'json'}
    assert sounds(core) == machine_sounds['808']
    assert core.get('preset.factory') is True
    assert core.poll(version)['changes']['preset.factory'] is True
    run(core, 'preset.load', path=str(TESTS / '909.mtpreset'))
    assert core.get('preset.factory') is False


def test_a_load_needs_a_path_or_a_known_factory_preset(make_core):
    core = make_core()
    assert 'not a factory preset' in act(core, 'preset.load', factory='DMX Beats')['error']
    assert act(core, 'preset.load')['status'] == 'error'
    both = act(core, 'preset.load', path=str(TESTS / '808.mtpreset'), factory='808 Beats')
    assert both['status'] == 'error'


def test_the_factory_presets_are_read_only(make_core):
    core = make_core()
    run(core, 'preset.load', factory='909 Beats')
    path = PRESETS_DIR / '909 Beats.json'
    before = path.read_bytes()

    for target in (path, PRESETS_DIR / 'mine.json'):
        event = act(core, 'preset.save', path=str(target), overwrite=True)
        assert event['status'] == 'error' and 'read-only' in event['error']
    assert path.read_bytes() == before
    assert not (PRESETS_DIR / 'mine.json').exists()


def test_program_names_are_the_kits_and_follow_the_channel_names(make_core, tmp_path):
    core = make_core()
    assert core.get('program.names') == [''] * 16
    run(core, 'preset.load', factory='626 Beats')
    # the machine's name once its channels are all its own (no stand-ins)
    named = [kit_name(sound['name'] for sound in kit['channels']) for kit in factory.kits()]
    assert core.get('program.names') == named + [''] * (16 - len(MACHINES))
    assert named[MACHINES.index('808')] == '808' and named[MACHINES.index('505')] == '505'

    # a drum patch from another machine: the current program's channels have nothing in common
    run(core, 'preset.load', path=str(TESTS / '808.mtpreset'))
    run(core, 'drum_patch.save', path=str(tmp_path / 'bd'), channel=1)
    run(core, 'preset.load', factory='626 Beats')
    version = core.poll()['version']
    run(core, 'drum_patch.load', path=str(tmp_path / 'bd.mtdrum'), channel=1)

    current = MACHINES.index('626')
    assert core.get('program.names')[current] == ''
    assert core.poll(version)['changes']['program.names'][current] == ''


def test_restoring_the_factory_kits_refills_programs_1_to_12(make_core, machine_sounds):
    core = make_core()
    run(core, 'preset.load', path=str(TESTS / 'LM2.mtpreset'))  # an empty bank
    run(core, 'program.select', program=14)  # a program of the user's own
    lm2 = sounds(core)

    assert run(core, 'program.restore_factory') == {'programs': list(range(1, len(MACHINES) + 1))}

    assert sounds(core) == lm2  # program 14 plays on
    assert core.get('program.occupied')[:len(MACHINES)] == [True] * len(MACHINES)
    run(core, 'program.select', program=MACHINES.index('909') + 1)
    assert sounds(core) == machine_sounds['909']


def test_restoring_brings_back_the_current_kit_in_one_undo_step(make_core, machine_sounds):
    core = make_core()
    run(core, 'preset.load', factory='808 Beats')  # opens on the 808's program
    core.set('ch1.osc.decay', 900.0)
    edited = sounds(core)

    run(core, 'program.restore_factory')
    assert sounds(core) == machine_sounds['808']

    assert run(core, 'undo') == {'done': True, 'label': 'restore factory kits'}
    assert sounds(core) == edited


def test_the_factory_drum_patches_are_every_kit_sound_then_the_fitted_ones(make_core):
    core = make_core()
    names = core.get('factory.patches')
    kit_names = list(dict.fromkeys(sound['name'] for kit in factory.kits() for sound in kit['channels']))
    others = sorted(set(fitted_patches()) - set(kit_names))
    assert names == kit_names + others
    assert len(names) == len(set(names))
    assert names[0] == '505 Kick 01' and set(TR8_KIT) <= set(names)


def test_a_fitted_drum_patch_outside_the_kits_loads_by_name(make_core):
    core = make_core()
    fitted = fitted_patches()['TR-8 Rachet']

    assert run(core, 'drum_patch.load', factory='TR-8 Rachet', channel=6)['name'] == 'TR-8 Rachet'
    assert sounds(core)[5] == {**core.init_sound, **fitted}


def test_a_factory_drum_patch_loads_into_a_channel_in_one_undo_step(make_core, machine_sounds):
    core = make_core()
    run(core, 'preset.load', factory='808 Beats')
    before = sounds(core)
    version = core.poll()['version']
    kick = factory.kits()[MACHINES.index('909')]['channels'][0]['name']

    result = run(core, 'drum_patch.load', factory=kick, channel=2)

    assert result == {'channel': 2, 'name': kick, 'path': None}
    assert sounds(core)[1] == machine_sounds['909'][0]
    assert sounds(core)[0] == before[0]
    changes = core.poll(version)['changes']
    assert changes['ch2.name'] == kick and changes['program.names'][MACHINES.index('808')] == ''
    assert run(core, 'undo') == {'done': True, 'label': 'load drum patch'}
    assert sounds(core) == before


def test_a_drum_patch_load_needs_a_path_or_a_known_factory_patch(make_core):
    core = make_core()
    assert 'not a factory drum patch' in act(core, 'drum_patch.load', factory='nope BD')['error']
    assert act(core, 'drum_patch.load', channel=1)['status'] == 'error'
