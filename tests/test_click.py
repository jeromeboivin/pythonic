"""
The click of the voice: a short burst of its own band-passed white noise at the hit, over the
body the oscillator and noise make, as the stick on a tom's head. With its level at 0 it is
off, a voice renders exactly as without it, and a drum patch that leaves it off loads, sounds
and saves as before.
"""

import numpy as np
import pytest

from pythonic.drum_channel import DrumChannel
from pythonic.lfo import ModTarget
from pythonic.preset_manager import (DrumPatchParser, DrumPatchWriter, apply_drum_patch_to_channel,
                                     convert_drum_patch_data)
from pythonic.voice import CLICK_DEFAULTS, DrumVoice, VoiceParams, click_on

SR = 44100


def render(params, n=SR // 2, seed=1, velocity=127, chunk=None):
    voice = DrumVoice(SR, seed=seed)
    voice.set_params(params)
    voice.trigger(velocity)
    if chunk is None:
        return voice.process(n).mean(axis=1)
    return np.concatenate([voice.process(min(chunk, n - i)) for i in range(0, n, chunk)]).mean(axis=1)


def body(**kw):
    """A low sine alone: no noise."""
    return VoiceParams(**{**dict(osc_freq=100.0, osc_mix=1.0, mod_amount=0.0, osc_decay_ms=400.0), **kw})


def only(**kw):
    """The click over a silent body: noise alone, through a closed low-pass."""
    return VoiceParams(**{**dict(osc_mix=0.0, noise_filter=0, noise_freq=20.0, noise_decay_ms=10.0,
                                 click_level=1.0, click_freq=4000.0, click_q=2.0, click_decay_ms=20.0), **kw})


def db(x, t0, t1):
    return 10.0 * np.log10(np.mean(x[int(t0 * SR):int(t1 * SR)] ** 2) + 1e-30)


# ---------------------------------------------------------------- the sound
def test_off_renders_exactly_as_without_it():
    assert np.array_equal(render(body(click_freq=900.0, click_q=5.0, click_decay_ms=50.0)), render(body()))
    assert not click_on(body()) and click_on(body(click_level=0.1))


def test_it_adds_a_short_burst_over_the_body():
    added = render(body(click_level=0.5, click_decay_ms=10.0)) - render(body())
    # -60 dB over 10 ms; the body is the same after it
    assert db(added, 0.0, 0.002) > -40.0
    assert db(added, 0.0, 0.002) - db(added, 0.015, 0.03) > 60.0


def test_it_goes_through_its_own_band_pass():
    for freq in (2000.0, 6000.0):
        x = render(only(click_freq=freq, click_q=5.0, click_decay_ms=100.0))[:4096]
        power = np.abs(np.fft.rfft(x)) ** 2
        hz = np.fft.rfftfreq(len(x), 1.0 / SR)
        near = (hz > freq / 1.5) & (hz < freq * 1.5)
        assert power[near].sum() > 0.7 * power[hz > 300.0].sum()


def test_its_level_scales_it():
    quiet, loud = (render(only(click_level=v, distortion=0.0)) for v in (0.25, 0.5))
    assert db(loud, 0.0, 0.005) - db(quiet, 0.0, 0.005) == pytest.approx(6.0, abs=0.5)


def test_it_scales_with_velocity_like_the_noise():
    p = only(noise_vel=1.0)
    assert db(render(p), 0.0, 0.005) - db(render(p, velocity=40), 0.0, 0.005) > 6.0


def test_it_ends_on_a_choke():
    voice = DrumVoice(SR, seed=1)
    voice.set_params(only(click_decay_ms=100.0))
    voice.trigger(127)
    voice.process(256)
    voice.choke()
    voice.process(int(0.012 * SR))
    assert np.abs(voice.process(256)).max() < 1e-6


def test_the_render_does_not_depend_on_the_buffer_size():
    p = body(click_level=0.6, click_decay_ms=30.0)
    whole = render(p)
    for chunk in (64, 333):
        assert np.allclose(render(p, chunk=chunk), whole, atol=1e-7)


# ---------------------------------------------------------------- drum patches and presets
def plain_text():
    return DrumPatchWriter.format_patch(DrumPatchWriter.patch_from_channel(DrumChannel(1)))


def load(channel, text):
    apply_drum_patch_to_channel(channel, convert_drum_patch_data(DrumPatchParser().parse_string(text)))


def test_a_patch_without_it_saves_as_before():
    assert 'Click' not in plain_text()


def test_it_round_trips_through_a_drum_patch():
    channel = DrumChannel(0)
    for name, value in (('click_level', 0.75), ('click_freq', 2500.0), ('click_q', 1.2), ('click_decay_ms', 25.0)):
        channel.set_click(name, value)
    text = DrumPatchWriter.format_patch(DrumPatchWriter.patch_from_channel(channel))
    assert 'ClickLvl: "75.0%"' in text
    other = DrumChannel(1)
    load(other, text)
    assert other.click == pytest.approx(channel.click)
    assert other._voice_params() == channel._voice_params()


def test_loading_a_plain_patch_turns_it_off():
    channel = DrumChannel(0)
    channel.set_click('click_level', 1.0)
    load(channel, plain_text())
    assert channel.click == CLICK_DEFAULTS


def test_a_saved_sound_without_it_leaves_it_off():
    from pythonic.synthesizer import PythonicSynthesizer
    old = {k: v for k, v in DrumChannel(1).get_parameters().items() if not k.startswith('click_')}
    synth = PythonicSynthesizer(SR)
    synth.channels[0].set_click('click_level', 1.0)
    synth.load_preset_data({'channels': [old]})
    assert synth.channels[0].click == CLICK_DEFAULTS


def test_the_channel_clamps_it_to_its_ranges():
    channel = DrumChannel(0)
    for name, value in (('click_level', 9.0), ('click_freq', 1.0), ('click_q', 99.0), ('click_decay_ms', 0.0)):
        channel.set_click(name, value)
    assert channel.click == {'click_level': 4.0, 'click_freq': 200.0, 'click_q': 10.0, 'click_decay_ms': 1.0}


# ---------------------------------------------------------------- modulation
def test_an_lfo_moves_its_level():
    channel = DrumChannel(0)
    channel.set_click('click_level', 0.2)
    assert channel._voice_params({ModTarget.CLICK_LEVEL: 0.3}).click_level == pytest.approx(0.5)
    assert channel.click['click_level'] == 0.2       # the base stays
