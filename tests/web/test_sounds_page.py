"""Page tests of the sounds page over the fake core (sounds.js): the library
by machine and drum type, the good sounds first, a click or an arrow key
loading into the selected channel."""

import json

from PySide6.QtCore import Qt

from tests.web.test_menus_page import acts, display, wait_act

LIBRARY = [['factory:808 Kick 01', '808 Kick 01', 'BD', '808', 4], ['factory:909 Kick 01', '909 Kick 01', 'BD', '909', 3],
           ['factory:909 Kick 02', '909 Kick 02', 'BD', '909', 2], ['user:Kick 1.mtdrum', 'Kick 1', 'BD', '', 0],
           ['factory:909 Snare 01', '909 Snare 01', 'SD', '909', 3], ['factory:SP-12 Snare 01', 'SP-12 Snare 01', 'SD', 'SP-12', 0]]


def open_sounds(panel, channel=1, name='909 Kick 01'):
    core = panel.core
    core.post_change('drum_patch.library', LIBRARY)
    core.post_change(f'ch{channel}.name', name)
    core.post_change('global.channel', channel)
    panel.wait_js(f"pythonic.store.value('ch{channel}.name') === {name!r}"
                  " && (pythonic.store.value('drum_patch.library') || []).length === 6"
                  f" && pythonic.store.value('global.channel') === {channel}")
    panel.click('#sounds-button')
    panel.wait_js("pythonic.panel.drawer.current === 'sounds'")


def wait_sounds(panel, *names):
    """Wait until the list shows these sounds (a click reaches the page a little later)."""
    panel.wait_js("JSON.stringify([...document.querySelectorAll('.snd')].map((b) => b.dataset.sound.split(':')[1]))"
                  f" === {json.dumps(json.dumps(names, separators=(',', ':')))}")


def buttons(panel, box):
    return panel.js(f"[...document.querySelectorAll('{box} .btn')].map((b) => b.textContent)")


def test_it_opens_on_the_good_sounds_of_the_channels_drum_type(panel):
    open_sounds(panel)
    wait_sounds(panel, '808 Kick 01', '909 Kick 01', 'Kick 1.mtdrum')
    assert panel.js("document.querySelector('.snd.on').dataset.sound") == 'factory:909 Kick 01'
    assert buttons(panel, '.so-machines') == ['all3', '8081', '9091', 'SP-120', 'my folder1']
    assert buttons(panel, '.so-types') == ['all4', 'BD3', 'SD1']
    assert panel.js("document.querySelector('#sounds-button').classList.contains('on')")
    panel.click('#sounds-button')
    panel.wait_js("pythonic.panel.drawer.current === null")
    assert not panel.js("document.querySelector('#sounds-button').classList.contains('on')")


def test_a_machine_and_a_type_narrow_the_list_and_all_adds_the_others(panel):
    open_sounds(panel)
    panel.click('.so-machines [data-machine="909"]')
    wait_sounds(panel, '909 Kick 01')
    panel.click('#sounds-all')
    wait_sounds(panel, '909 Kick 01', '909 Kick 02')
    assert panel.js("[...document.querySelectorAll('.snd')].map((b) => b.classList.contains('low'))") == [False, True]
    panel.click('.so-types [data-category="SD"]')
    wait_sounds(panel, '909 Snare 01')
    panel.click('#sounds-good')
    panel.click('.so-machines [data-machine="SP-12"]')  # none graded: it says so and offers them
    wait_sounds(panel)
    panel.click('#sounds-show-all')
    wait_sounds(panel, 'SP-12 Snare 01')


def test_a_click_loads_the_sound_and_hits_it_while_stopped(panel):
    core = panel.core
    open_sounds(panel, channel=2)
    panel.click('[data-sound="factory:808 Kick 01"]')
    assert wait_act(panel, 'drum_patch.load') == [{'library': 'factory:808 Kick 01', 'channel': 2, 'browse': True}]
    panel.qtbot.waitUntil(lambda: ('trigger', 1, 100) in core.calls)  # the core counts channels from 0
    assert display(panel) == ['CH2 BD', '808 KICK 01']
    core.post_change('ch2.name', '808 Kick 01')
    panel.wait_js("document.querySelector('.snd.on').dataset.sound === 'factory:808 Kick 01'")
    # The sound playing again: a hit, nothing loads
    hits = core.calls.count(('trigger', 1, 100))
    panel.click('[data-sound="factory:808 Kick 01"]')
    panel.qtbot.waitUntil(lambda: core.calls.count(('trigger', 1, 100)) == hits + 1)
    assert len(acts(core, 'drum_patch.load')) == 1


def test_the_arrow_keys_step_through_the_list_and_escape_closes(panel):
    open_sounds(panel)
    panel.press_key(Qt.Key.Key_Right)
    assert wait_act(panel, 'drum_patch.load') == [{'library': 'user:Kick 1.mtdrum', 'channel': 1, 'browse': True}]
    panel.press_key(Qt.Key.Key_Escape)
    panel.wait_js("pythonic.panel.drawer.current === null")
    panel.press_key(Qt.Key.Key_Left)
    assert len(acts(panel.core, 'drum_patch.load')) == 1


def test_another_channel_shows_its_own_drum_type(panel):
    open_sounds(panel)
    panel.core.post_change('ch3.name', '909 Snare 01')
    panel.wait_js("pythonic.store.value('ch3.name') === '909 Snare 01'")
    panel.click('.strip[data-channel="3"] .chb')
    panel.wait_js("document.querySelector('.so-types .on').dataset.category === 'SD'")
    wait_sounds(panel, '909 Snare 01')
