"""
Playing in time with an external MIDI clock: a simulated master and sound card
(midi_rig.py) measure when each hit is heard against the master's beat.
"""

import time

import pytest

from pythonic.app import AppCore
from pythonic.app.clock import MidiClock
from tests.fake_audio import FakeAudioBackend, FakeStream
from tests.fake_midi import FakeMidiBackend
from tests.midi_rig import PPQN, SyncRig


def finish(core, stream, verb, **args):
    action_id = core.act(verb, **args)
    end = time.monotonic() + 10.0
    while time.monotonic() < end:
        stream.pull()
        try:
            event = core.wait(action_id, timeout=0.005)
        except TimeoutError:
            continue
        assert event['status'] == 'done', event
        return
    raise AssertionError(f'{verb} did not finish')


@pytest.fixture
def make_rig(prefs, monkeypatch):
    cores = []

    def make(steps=range(1, 17), **kwargs):
        rig = SyncRig(**kwargs)
        monkeypatch.setattr(FakeStream, 'latency', rig.latency, raising=False)
        backend, midi = FakeAudioBackend(), FakeMidiBackend()
        core = AppCore(preferences=prefs, audio_backend=backend, midi_backend=midi,
                       clock=rig.clock, stall_timeout=None)
        cores.append(core)
        assert core.wait(core.start())['status'] == 'done'
        finish(core, backend.stream, 'midi.open')
        finish(core, backend.stream, 'pattern.clear', pattern='A')
        core.set('pattern.A.ch1.trig', [s in steps for s in range(1, 17)])
        backend.stream.pull()
        return rig.attach(core, backend, midi)

    yield make
    for core in cores:
        core.close()


def start_master(rig, bpm, seconds, lead_clocks=48):
    """Clocks, a start, and clocks for `seconds`; returns (downbeat, end)."""
    downbeat = rig.clocks(rig.clock.t + 0.1, bpm, lead_clocks)
    rig.send_at(downbeat - 0.25 * 60.0 / bpm / PPQN, 'start')
    return downbeat, rig.clocks(downbeat, bpm, int(seconds * bpm / 60.0 * PPQN))


def worst(errors):
    assert errors
    return max(abs(ms) for _step, ms in errors)


# ---------------------------------------------------------------------------
# locked to the beat
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('bpm', [93.5, 120.4, 174.3])
@pytest.mark.parametrize('lead_clocks', [0, 48])  # does the master send clock while stopped?
def test_every_step_stays_on_the_beat_of_a_fractional_tempo(make_rig, bpm, lead_clocks):
    rig = make_rig()
    downbeat, end = start_master(rig, bpm, 20, lead_clocks)
    rig.run(end - 0.05)
    errors = rig.errors_ms(downbeat, bpm)
    assert [step for step, _ in errors] == list(range(len(errors)))  # none lost or doubled
    # Without a clock to foresee it, the start waits for the next audio block
    assert worst(errors[:1]) < (3.0 if lead_clocks else 25.0)
    assert worst(errors[1:]) < 1.0
    assert abs(rig.core.get('global.tempo') - bpm) <= 0.6


def test_jitter_and_output_latency_are_evened_out(make_rig):
    rig = make_rig(latency=0.03, midi_jitter=0.001, audio_jitter=0.005)
    downbeat, end = start_master(rig, 120.4, 20)
    rig.run(end - 0.05)
    errors = rig.errors_ms(downbeat, 120.4)
    assert [step for step, _ in errors] == list(range(len(errors)))
    assert worst(errors[1:]) < 4.0  # the first cannot be heard before the latency
    gaps = [b - a for (_, a), (_, b) in zip(errors[8:], errors[9:])]
    assert max(abs(g) for g in gaps) < 1.0  # an even groove


def test_a_tempo_change_of_the_master_is_followed(make_rig):
    rig = make_rig()
    _, change = start_master(rig, 120, 8)
    end = rig.clocks(change, 131.7, int(10 * 131.7 / 60 * PPQN))
    rig.run(end - 0.05)
    assert worst(rig.errors_ms(change, 131.7, since=change, until=change + 1.0)) < 45.0
    late = rig.errors_ms(change, 131.7, since=change + 1.5)
    assert worst(late) < 1.5
    assert rig.core.get('global.tempo') == 132


def test_swing_is_kept(make_rig):
    rig = make_rig()
    rig.core.set('global.swing', 0.5)
    downbeat, end = start_master(rig, 120, 6)
    rig.run(end - 0.05)
    step = 0.125
    late = [(t - downbeat - i * step) * 1000 for i, (t, _, _) in enumerate(rig.hits)][4:]
    assert max(abs(ms) for ms in late[0::2]) < 1.0
    assert max(abs(ms - 0.25 * step * 1000) for ms in late[1::2]) < 1.0


# ---------------------------------------------------------------------------
# disturbances
# ---------------------------------------------------------------------------

def test_audio_blocks_lost_do_not_leave_the_drums_behind(make_rig):
    rig = make_rig()
    downbeat, end = start_master(rig, 126, 12)
    rig.run(downbeat + 4.0)
    rig.stream_t += 0.3  # the sound card stops for 300 ms
    rig.run(end - 0.05)
    assert worst(rig.errors_ms(downbeat, 126, since=downbeat + 5.0)) < 1.0
    # and the pattern is on the right step, not only on some step
    last = rig.core.pattern_manager.play_position
    assert last == int((rig.stream_t - downbeat) / (60 / 126 / 4)) % 16


def test_a_preset_tempo_does_not_replace_the_masters(make_rig):
    rig = make_rig()
    downbeat, end = start_master(rig, 120, 8)
    rig.run(downbeat + 3.0)
    rig.core.set('global.tempo', 90)
    rig.run(end - 0.05)
    assert rig.core.get('global.tempo') == 120
    assert worst(rig.errors_ms(downbeat, 120)[4:]) < 1.0


def test_the_tempo_holds_when_the_clock_goes_away(make_rig):
    rig = make_rig()
    downbeat, end = start_master(rig, 120.4, 6)
    rig.run(end + 6.0)
    assert worst(rig.errors_ms(downbeat, 120.4)[4:]) < 3.0


def test_the_tempo_is_free_again_when_the_clock_goes_away(make_rig):
    rig = make_rig()
    _, end = start_master(rig, 120.4, 3)
    rig.run(end + 1.0)
    rig.core.set('global.tempo', 100)
    rig.run(end + 1.2)
    rig.hits.clear()
    rig.run(end + 4.0)
    gaps = [b[0] - a[0] for a, b in zip(rig.hits, rig.hits[1:])]
    assert gaps == pytest.approx([0.15] * len(gaps), abs=0.001)


def test_clock_sync_off_runs_free(make_rig):
    rig = make_rig()
    rig.core.set('midi.clock_sync', False)
    rig.core.set('global.tempo', 100)
    downbeat, end = start_master(rig, 120, 6)
    rig.run(end)
    assert rig.core.get('global.tempo') == 100
    gaps = [b[0] - a[0] for a, b in zip(rig.hits, rig.hits[1:])]
    assert gaps == pytest.approx([0.15] * len(gaps), abs=0.001)


# ---------------------------------------------------------------------------
# transport
# ---------------------------------------------------------------------------

def test_continue_goes_on_where_the_master_stopped(make_rig):
    rig = make_rig(steps=[1])  # one hit per bar tells the place in the bar
    downbeat, stop = start_master(rig, 120, 5)  # stops in the middle of bar 3
    rig.send_at(stop - 0.002, 'stop')
    again = rig.clocks(stop, 120, 40)
    rig.send_at(again - 0.002, 'continue')
    end = rig.clocks(again, 120, 24 * 14)
    rig.run(end - 0.05)
    heard = [t for t, _, _ in rig.hits]
    paused = again - stop
    assert heard == pytest.approx(
        [downbeat, downbeat + 2, downbeat + 4,
         downbeat + 6 + paused, downbeat + 8 + paused, downbeat + 10 + paused], abs=0.006)


def test_song_position_then_continue_starts_there(make_rig):
    rig = make_rig(steps=[1])
    start = rig.clocks(rig.clock.t + 0.1, 120, 48)
    rig.send_at(start - 0.01, 'songpos', pos=16 * 3 + 12)  # beat 4 of bar 4
    rig.send_at(start - 0.002, 'continue')
    end = rig.clocks(start, 120, 24 * 6)
    rig.run(end - 0.05)
    assert [t for t, _, _ in rig.hits] == pytest.approx([start + 0.5, start + 2.5], abs=0.003)


def test_song_position_finds_the_pattern_of_a_chain(make_rig):
    rig = make_rig(steps=[1])
    core = rig.core
    core.set('pattern.A.chained', True)
    core.set('pattern.B.ch1.trig', [False] * 16)
    core.set('pattern.B.ch2.trig', [i == 8 for i in range(16)])
    start = rig.clocks(rig.clock.t + 0.1, 120, 48)
    rig.send_at(start - 0.01, 'songpos', pos=16 * 3)  # bar 4: A B A [B]
    rig.send_at(start - 0.002, 'continue')
    rig.run(rig.clocks(start, 120, 24 * 6) - 0.05)
    assert [ch for _, ch, _ in rig.hits] == [1, 0]
    assert [t for t, _, _ in rig.hits] == pytest.approx([start + 1.0, start + 2.0], abs=0.003)


def test_play_pressed_here_joins_on_the_next_step_of_the_master(make_rig):
    rig = make_rig()
    downbeat, end = start_master(rig, 120, 10)
    rig.run(downbeat + 2.0)
    rig.core.audio.submit_call(lambda _: rig.core.patterns._apply_stop())
    rig.run(downbeat + 3.04)
    rig.hits.clear()
    rig.core.audio.submit_call(lambda _: rig.core.patterns._apply_play())
    rig.run(end - 0.05)
    assert rig.hits[0][0] == pytest.approx(downbeat + 3.125, abs=0.002)
    assert worst(rig.errors_ms(downbeat, 120)) < 1.5


def test_the_beat_survives_a_change_of_synth_rate(make_rig):
    from pythonic.sequencer import StepSequencer
    rig = make_rig()
    downbeat, end = start_master(rig, 120, 8)
    rig.run(downbeat + 3.01)
    core = rig.core
    new = core._rebuild_synth(core.synth, 22050)
    core.audio.submit_call(core._install_synth, (new, StepSequencer(core.pattern_manager, 22050)))
    rig.run(rig.stream_t + 0.01)
    rig._wrap()
    rig.run(end - 0.05)
    assert worst(rig.errors_ms(downbeat, 120, since=downbeat + 3.1)) < 1.5
    assert core.pattern_manager.play_position == int((rig.stream_t - downbeat) / 0.125) % 16


def test_a_stop_after_the_clock_went_silent_stops(make_rig):
    rig = make_rig()
    _, end = start_master(rig, 120, 3)
    back = rig.clocks(end + 2.0, 120, 4)  # silent, back for a moment, then stopped
    rig.send_at(back, 'stop')
    rig.run(back + 0.1)
    assert rig.core.pattern_manager.is_playing is False


# ---------------------------------------------------------------------------
# the clock tracker
# ---------------------------------------------------------------------------

def feed(clock, t, bpm, count):
    for _ in range(count):
        clock.tick(t)
        t += 60.0 / (bpm * PPQN)
    return t


def test_the_shown_tempo_does_not_flicker_between_two_whole_bpm():
    clock = MidiClock()
    shown, t = set(), 0.0
    for i in range(40):  # wavers around 120.5
        t = feed(clock, t, 120.45 if i % 2 else 120.55, 24)
        shown.add(clock.reported)
    assert len(shown - {0}) == 1


def test_a_burst_of_late_clocks_does_not_bend_the_grid():
    clock, period = MidiClock(), 60.0 / (120 * PPQN)
    for i in range(200):
        late = {100: 0.05, 101: 0.03, 102: 0.01}.get(i, 0.0)
        clock.tick(i * period + late)
        if i > 10:
            assert clock.grid.time == pytest.approx(i * period, abs=0.001)


def test_the_count_restarts_after_a_silence():
    clock = MidiClock()
    t = feed(clock, 0.0, 120, 48)
    epoch = clock.epoch
    feed(clock, t + 2.0, 120, 1)
    assert clock.epoch == epoch + 1
