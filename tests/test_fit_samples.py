"""
The sample fitter's metal analysis: the square-wave bank behind a metallic
sample is found from its partials, shared across the samples of a machine,
and never found in a drum without one.
"""

import math

import numpy as np
import pytest

from pythonic.voice import DrumVoice, VoiceParams

F = pytest.importorskip('tools.fit_samples')

SR = F.SR
BANK_606 = (286.8, 401.5, 480.7, 553.4, 679.8, 971.8)


def render(params, seconds):
    voice = DrumVoice(SR, seed=5)
    voice.set_params(params)
    voice.trigger(127)
    return voice.process(int(seconds * SR))[:, 0].astype(np.float64)


def cymbal(seconds=1.5, bank=BANK_606):
    return render(VoiceParams(osc_mix=0.0, noise_decay_ms=10.0, osc_decay_ms=10.0,
                              **{f'metal_freq{i}': f for i, f in enumerate(bank, 1)},
                              metal_band1_freq=7000.0, metal_band1_decay_ms=1500.0, metal_band1_level=1.0,
                              metal_band2_freq=3500.0, metal_band2_decay_ms=800.0, metal_band2_level=0.5,
                              metal_band1_q=1.5, metal_band2_q=1.5, metal_hp_freq=2000.0), seconds)


def test_the_bank_of_a_metal_sound_is_found():
    found = F.metal_fundamentals(cymbal())
    assert found == pytest.approx(BANK_606, rel=0.002)


def test_a_cowbell_of_two_squares_gets_two_notes_without_near_copies():
    from scipy import signal
    t = np.arange(int(0.5 * SR)) / SR
    bell = (signal.square(2 * np.pi * 552.0 * t) + signal.square(2 * np.pi * 816.0 * t)) * np.exp(-t / 0.15)
    found = F.metal_fundamentals(bell)
    assert sorted(set(round(f) for f in found)) == [552, 816]



def test_a_cowbells_two_pitches_leave_out_the_octaves_of_its_bank():
    from scipy import signal
    t = np.arange(int(0.5 * SR)) / SR
    bell = (signal.square(2 * np.pi * 541.0 * t) + signal.square(2 * np.pi * 801.0 * t)) * np.exp(-t / 0.15)
    lo, hi = F.cowbell_pitches(bell, banks=[(541.0, 801.0, 1082.0)])
    assert (lo, hi) == (pytest.approx(541.0, rel=0.01), pytest.approx(801.0, rel=0.01))


def test_a_two_square_cowbell_fit_has_two_squares_and_the_oscillator_under_its_upper_octave(tmp_path):
    import soundfile as sf
    from scipy import signal
    t = np.arange(int(0.4 * SR)) / SR
    bell = (signal.square(2 * np.pi * 545.0 * t) + signal.square(2 * np.pi * 633.0 * t)) * np.exp(-t / 0.1)
    path = tmp_path / 'Cowbell 01.wav'
    sf.write(path, bell * 0.5, SR)
    r = F.fit_one({'path': str(path), 'name': 'Cowbell 01', 'cats': ['cowbell'], 'library': [], 'prior': '',
                   'screen': 1, 'screen_evals': 20, 'starts': 1, 'evals': 40, 'restarts': 0, 'sigma': 0.2,
                   'max_seconds': 1.0, 'peak_db': -1.0, 'seed': 0, 'cowbell_squares': True})
    freqs = sorted(getattr(r['params'], f) for f in F.METAL_FREQS)
    assert freqs[:4] == [0.0] * 4 and freqs[4:] == [pytest.approx(545.0, rel=0.01), pytest.approx(633.0, rel=0.01)]
    assert r['params'].osc_freq <= 2.0 * 633.0 * 1.01

def test_the_decay_of_each_of_two_notes_is_measured():
    from scipy import signal
    t = np.arange(int(0.6 * SR)) / SR
    # -60 dB in 100 ms and in 400 ms
    bell = (signal.square(2 * np.pi * 545.0 * t) * 1000.0 ** (-t / 0.1)
            + signal.square(2 * np.pi * 633.0 * t) * 1000.0 ** (-t / 0.4))
    short, long = F.note_decays(bell, 545.0, 633.0)
    assert short == pytest.approx(100.0, rel=0.25) and long == pytest.approx(400.0, rel=0.25)


def test_a_cowbell_whose_notes_die_apart_is_fitted_with_the_split(tmp_path):
    import soundfile as sf
    from scipy import signal
    t = np.arange(int(0.4 * SR)) / SR
    bell = (signal.square(2 * np.pi * 545.0 * t) * 1000.0 ** (-t / 0.4)
            + signal.square(2 * np.pi * 633.0 * t) * 1000.0 ** (-t / 0.06))
    path = tmp_path / 'Cowbell 01.wav'
    sf.write(path, bell * 0.4, SR)
    r = F.fit_one({'path': str(path), 'name': 'Cowbell 01', 'cats': ['cowbell'], 'library': [], 'prior': '',
                   'screen': 1, 'screen_evals': 20, 'starts': 1, 'evals': 1500, 'restarts': 1, 'sigma': 0.12,
                   'max_seconds': 1.0, 'peak_db': -1.0, 'seed': 0, 'cowbell_squares': True})
    p = r['params']
    assert (p.metal_freq1, p.metal_freq4) == (pytest.approx(545.0, rel=0.01), pytest.approx(633.0, rel=0.01))
    assert p.metal_split > 0.5
    # the upper note dies first, as in the sample (without the split both died in 420 ms)
    y = render(p, 0.4)
    lo, hi = F.note_decays(y, 545.0, 633.0)
    assert hi < 0.7 * lo


def test_a_cowbell_keeps_its_own_notes_over_a_cymbal_bank_that_holds_them():
    from scipy import signal
    t = np.arange(int(0.5 * SR)) / SR
    bell = (signal.square(2 * np.pi * 552.0 * t) + signal.square(2 * np.pi * 816.0 * t)) * np.exp(-t / 0.15)
    cymbal_bank = (205.3, 304.4, 369.6, 552.0, 640.0, 816.0)
    assert sorted(set(round(f) for f in F.metal_fundamentals(bell, banks=[cymbal_bank]))) == [552, 816]


def test_a_short_hit_takes_the_bank_of_its_machine():
    other = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)
    hit = cymbal(seconds=0.12)
    assert F.metal_fundamentals(hit, banks=[other, BANK_606]) == BANK_606


def test_drums_without_a_bank_have_none():
    kick = render(VoiceParams(osc_freq=55.0, osc_decay_ms=400.0, osc_mix=1.0), 0.6)
    snare = render(VoiceParams(osc_freq=180.0, osc_mix=0.4, noise_filter=2, noise_freq=2000.0,
                               noise_decay_ms=200.0), 0.4)
    assert F.metal_fundamentals(kick) == () and F.metal_fundamentals(snare) == ()


def test_the_metal_controls_ride_on_the_vector():
    p = F.metal_starts(VoiceParams(), cymbal(), BANK_606)[0]
    u = F.encode(p, metal=True)
    assert len(u) == len(F.CONTINUOUS) + len(F.METAL_CONTINUOUS)
    q = F.decode(u, F.switches_of(p), BANK_606)
    assert q.metal_freq6 == BANK_606[5]
    for name, *_ in F.METAL_CONTINUOUS:
        assert getattr(q, name) == pytest.approx(getattr(p, name), rel=1e-6)
    assert F.decode(u[:len(F.CONTINUOUS)], F.switches_of(p)).metal_band1_level == 0.0


def test_partials_above_2_khz_count_only_where_there_is_energy_there():
    t = np.arange(int(0.5 * SR)) / SR
    kick = np.sin(2 * np.pi * 55.0 * t) * np.exp(-t / 0.12)
    target = F.Target(kick)
    y = np.concatenate([np.sin(2 * np.pi * 60.0 * t) * np.exp(-t / 0.1), np.zeros(target.n - len(t))])
    _, _, _, high_err, tonal_err, *_ = target.loss(y, parts=True)
    assert target.high_share < 1e-3
    assert F.HIGH_WEIGHT * high_err + F.TONAL_WEIGHT * tonal_err < 1e-2


def test_a_patch_ringing_past_a_cut_short_sample_is_penalised():
    t = np.arange(int(1.0 * SR)) / SR
    tom = np.sin(2 * np.pi * 120.0 * t) * np.exp(-t / 0.4)
    cut = tom[:int(0.15 * SR)]                     # a ROM sample stopping 3 dB under its peak
    target = F.Target(cut)
    assert target.n >= len(cut) + int(F.TAIL_SECONDS * SR)
    stops = np.concatenate([cut, np.zeros(target.n - len(cut))])
    assert target.loss(tom[:target.n]) > target.loss(stops) + 1.0
    # cut by --max-seconds, the sample goes on: compared only up to the cut
    assert F.Target(cut, ended=False).n == len(cut)


def test_a_band_passed_noise_is_never_narrow_enough_to_ring():
    from pythonic.voice import FILT_BP, FILT_LP
    u = F.encode(VoiceParams(noise_q=20.0, noise_filter=FILT_BP))
    assert F.decode(u, F.switches_of(VoiceParams(noise_filter=FILT_BP))).noise_q == F.NOISE_BP_Q_MAX
    assert F.decode(u, F.switches_of(VoiceParams(noise_filter=FILT_LP))).noise_q == pytest.approx(20.0)
    # toms keep the full range: their narrow noise is their note
    assert F.decode(u, F.switches_of(VoiceParams(noise_filter=FILT_BP)), bp_q_max=math.inf).noise_q == pytest.approx(20.0)


def test_a_recording_off_zero_is_brought_back(tmp_path):
    import soundfile as sf
    t = np.arange(int(0.2 * SR)) / SR
    hat = np.random.default_rng(1).standard_normal(len(t)) * np.exp(-t / 0.02) * 0.5
    sf.write(tmp_path / 'hat.wav', hat - 0.03, SR, subtype='FLOAT')
    x = F.load_target(str(tmp_path / 'hat.wav'), 2.5)
    assert abs(np.median(x[-200:])) < 1e-4
    # a lopsided hit ending on zero keeps its shape
    kick = np.sin(2 * np.pi * 50.0 * t) * np.exp(-t / 0.03) + 0.2 * np.exp(-t / 0.01)
    assert abs(F.dc_offset(kick)) < 0.002          # its ring, far under a capture's offset


def test_a_tom_is_never_distorted_past_its_cap():
    u = F.encode(VoiceParams(distortion=0.6))
    sw = F.switches_of(VoiceParams())
    assert F.decode(u, sw, dist_max=F.TOM_DIST_MAX).distortion == F.TOM_DIST_MAX
    assert F.decode(u, sw).distortion == pytest.approx(0.6)


def test_hand_drums_wood_and_rims_get_the_partials_section_but_not_plain_toms():
    assert F.gets_section(['tom', 'perc']) and F.gets_section(['wood', 'perc']) and F.gets_section(['shaker'])
    assert F.gets_section(['perc', 'sd'])
    assert not F.gets_section(['tom']) and not F.gets_section(['perc']) and not F.gets_section(['cowbell'])


def test_wood_hand_drums_and_rims_get_quieter_noise_bands():
    assert F.bands_db(['wood', 'perc']) == F.WOOD_BANDS_DB < F.bands_db(['tom', 'perc']) == F.HAND_DRUM_BANDS_DB < 0.0
    assert F.bands_db(['perc', 'sd']) == F.HAND_DRUM_BANDS_DB
    assert F.bands_db(['cy']) == F.bands_db(['oh']) == F.METAL_BANDS_DB < 0.0
    assert F.bands_db(['ch']) == F.bands_db(['shaker']) == F.bands_db(['tom']) == 0.0


def test_an_analog_conga_keeps_the_classic_voice_but_a_sampled_one_does_not():
    t = np.arange(int(0.4 * SR)) / SR
    # one tone slowly swept down 5 % to its note, like a bridged-T conga: a row of tones
    swept = np.sin(2 * np.pi * np.cumsum(375.0 * (1.0 + 0.05 * np.exp(-t / 0.1))) / SR) * np.exp(-t / 0.1)
    assert F.swept_tone(swept)
    assert not F.wants_section(['tom', 'perc'], swept) and F.wants_section(['shaker'], swept)
    # a skin's modes, spread over more than an octave
    modes = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t / d)
                for f, a, d in ((300.0, 1.0, 0.12), (459.0, 0.8, 0.08), (690.0, 0.7, 0.06), (900.0, 0.6, 0.05)))
    assert not F.swept_tone(modes) and F.wants_section(['tom', 'perc'], modes)


def test_noise_through_one_resonance_is_fitted_by_the_noise_of_the_voice(tmp_path):
    import scipy.signal
    rng = np.random.default_rng(7)
    t = np.arange(int(0.25 * SR)) / SR
    noise = rng.standard_normal(len(t)) * np.maximum(1.0 - t / 0.25, 0.0)
    b, a = scipy.signal.iirpeak(4700.0, 30.0, fs=SR)
    path = tmp_path / 'tambourine.wav'
    tank = scipy.signal.lfilter(b, a, noise)
    F.sf.write(str(path), 0.5 * tank / np.abs(tank).max(), SR)
    target = F.Target(F.load_target(str(path), 2.0), ended=True)
    p, how = F.fit_tank(str(path), target, -10.0)
    assert p.noise_filter == F.FILT_BP and p.noise_freq == pytest.approx(4700.0, rel=0.03) and p.noise_q > 10.0
    assert p.osc_mix == 0.0 and not F.partials_on(p) and 'one resonance' in how
    # a wide noise has the partials section
    F.sf.write(str(path), 0.1 * noise, SR)
    assert F.fit_tank(str(path), target, -10.0) is None


def test_a_shaker_fades_in_over_its_time_to_peak():
    rng = np.random.default_rng(4)
    t = np.arange(int(0.15 * SR)) / SR
    shake = rng.standard_normal(len(t)) * np.minimum(t / 0.035, 1.0) * np.exp(-np.maximum(t - 0.035, 0.0) / 0.02)
    assert F.time_to_peak(shake) == pytest.approx(35.0, abs=5.0)


def test_a_maraca_holds_to_its_top_then_falls_as_fast_as_it():
    rng = np.random.default_rng(5)
    t = np.arange(int(0.1 * SR)) / SR
    noise = rng.standard_normal(len(t))
    maraca = noise * np.minimum(t / 0.018, 1.0) * np.exp(-np.maximum(t - 0.018, 0.0) / 0.003)
    assert F.swells(maraca, {'partials': ''})
    assert F.fall_ms(maraca) == pytest.approx(2.0 * 3.0 * 1.5 * math.log(10.0), rel=0.2)    # -30 dB, doubled
    # a shake loud from its first millisecond, or one with tones (a tambourine's jingles), does not hold
    assert not F.swells(noise * np.exp(-t / 0.03), {'partials': ''})
    assert not F.swells(maraca, {'partials': '5000.0 -20.0 50 0.0'})


def test_the_fitter_scores_what_the_preview_plays(tmp_path):
    from pythonic.preset_manager import DrumPatchParser, DrumPatchWriter
    from pythonic.voice import params_from_patch
    patches = {
        'kick': VoiceParams(osc_freq=55.0, osc_decay_ms=300.0, mod_amount=24.0, osc_mix=0.8, noise_decay_ms=30.0),
        # a cowbell's two notes repeated over the six squares, and noise in the mix
        'cowbell': VoiceParams(osc_mix=0.3, noise_decay_ms=40.0, metal_band1_level=0.8, metal_band1_freq=800.0,
                               **dict(zip(F.METAL_FREQS, (541.0, 541.0, 541.0, 801.0, 801.0, 801.0)))),
        'hat': VoiceParams(partial_bands=', '.join(['-240.0 5'] * 24 + ['-20.0 80'] * 8),
                           partials='7000.0 -20.0 120 0.0, 9300.0 -24.0 90 1.0'),
    }
    n = int(0.3 * SR)
    for name, p in patches.items():
        path = tmp_path / f'{name}.mtdrum'
        path.write_text(DrumPatchWriter.format_patch(F.patch_dict(p, name, False)), encoding='utf-8')
        heard = F.preview_audio(path)[:n].mean(axis=1)
        scored = F.render(params_from_patch(DrumPatchParser().parse_file(str(path))), n)
        assert np.abs(heard - scored).max() < 1e-6 * max(np.abs(heard).max(), 1e-9), name


def test_a_metal_fit_leaves_the_eq_flat():
    p = F.metal_starts(VoiceParams(eq_gain_db=12.0), cymbal(), BANK_606)[0]
    assert p.eq_gain_db == 0.0
    u = F.encode(VoiceParams(eq_gain_db=20.0, metal_band1_level=0.5), metal=True)
    assert F.decode(u, (0, 0, 0, 0), BANK_606).eq_gain_db == 0.0
    assert F.decode(u[:len(F.CONTINUOUS)], (0, 0, 0, 0)).eq_gain_db == pytest.approx(20.0)


def test_an_acoustic_cymbal_gets_no_bank():
    # the modes of a real cymbal: many partials at unrelated frequencies, some noise
    rng = np.random.default_rng(3)
    t = np.arange(int(1.5 * SR)) / SR
    modes = rng.uniform(2000.0, 14000.0, 80)
    x = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3)) * rng.uniform(0.2, 1.0) for f in modes)
    x = (x + 2.0 * rng.standard_normal(len(t))) * np.exp(-t / 0.6)
    assert F.tonality(F.spectra(x)[1]) > 0.3  # tonal enough to be looked at
    assert F.metal_fundamentals(x) == ()


def test_the_patches_mirror_the_sample_folders(tmp_path, monkeypatch):
    import soundfile as sf
    samples, out = tmp_path / 'samples', tmp_path / 'patches'
    kick = render(VoiceParams(osc_freq=60.0, osc_decay_ms=150.0, osc_mix=1.0), 0.25)
    for sub in ('Kicks', 'Kicks/Deep', 'Other'):
        (samples / sub).mkdir(parents=True)
        sf.write(samples / sub / 'Hit.wav', kick, SR)
    monkeypatch.setattr('sys.argv', ['fit_samples.py', str(samples), str(out), '--wav', '--prior', '',
                                     '--screen', '1', '--screen-evals', '4', '--starts', '1',
                                     '--evals', '8', '--restarts', '0', '--jobs', '1'])
    F.main()
    for sub in ('Kicks', 'Kicks/Deep', 'Other'):
        assert (out / sub / 'Hit.mtdrum').is_file() and (out / sub / 'Hit.fit.wav').is_file()
    report = (out / 'fit_report.csv').read_text()
    assert 'Kicks/Deep/Hit.mtdrum' in report.replace('\\', '/')


def test_a_fit_keeps_to_the_waves_it_is_given(tmp_path, monkeypatch):
    import soundfile as sf
    from pythonic.preset_manager import DrumPatchParser
    samples, out = tmp_path / 'samples', tmp_path / 'patches'
    samples.mkdir()
    tom = render(VoiceParams(wave=1, osc_freq=120.0, osc_decay_ms=250.0, osc_mix=1.0), 0.4)
    sf.write(samples / 'Tom.wav', tom, SR)
    monkeypatch.setattr('sys.argv', ['fit_samples.py', str(samples), str(out), '--prior', '', '--waves', 'sine,saw',
                                     '--screen', '1', '--screen-evals', '4', '--starts', '1',
                                     '--evals', '8', '--restarts', '0', '--jobs', '1'])
    F.main()
    assert DrumPatchParser().parse_file(str(out / 'Tom.mtdrum'))['OscWave'] != 'Triangle'


def test_only_snares_and_cymbals_get_a_triangle_by_default():
    triangle = F.WAVE_NAMES.index('triangle')
    assert triangle in F.waves_for(['sd']) and triangle in F.waves_for(['cy'])
    for cats in (['bd'], ['tom'], ['clap'], ['perc', 'sd'], ['cowbell']):
        assert triangle not in F.waves_for(cats)


def test_a_spiky_render_of_a_kick_loses_its_punch():
    # A squared sine with a fast sweep: as loud in its body as at its strike. The same
    # sound with a click on top has nearly its spectra, but its level set by the peak
    # leaves the body some 12 dB quieter, and only the punch term hears it.
    t = np.arange(int(0.4 * SR)) / SR
    phase = 2 * np.pi * np.cumsum(50.0 + 150.0 * np.exp(-t / 0.02)) / SR
    kick = np.tanh(3.0 * np.sin(phase)) * np.exp(-t / 0.3)
    target = F.Target(kick)
    pad = lambda y: np.concatenate([y, np.zeros(target.n - len(y))])
    spiky = kick.copy()
    spiky[200] += 3.0
    same = target.loss(pad(kick), parts=True)
    worse = target.loss(pad(spiky), parts=True)
    assert same[7] < 0.1
    assert worse[7] > 6.0
    spectral = lambda p: p[0] + F.MAG_WEIGHT * p[1]
    assert spectral(worse) - spectral(same) < F.PUNCH_WEIGHT * worse[7]


def test_the_punch_of_a_short_sample_skips_the_windows_past_its_end():
    d = F.density(np.ones(int(0.04 * SR)))
    assert np.allclose(d[:3], 0.0) and np.isnan(d[3:]).all()


def test_the_hiss_under_a_quiet_tail_is_not_asked_of_the_patch():
    # A kick recorded with hiss 70 dB under its peak: a clean render matches its octave
    # balance, so the fit has no reason to add noise to the tail
    t = np.arange(int(0.8 * SR)) / SR
    kick = np.sin(2 * np.pi * np.cumsum(50.0 + 150.0 * np.exp(-t / 0.02)) / SR) * np.exp(-t / 0.08)
    hiss = np.random.default_rng(0).standard_normal(len(t)) * 10.0 ** (-70.0 / 20.0)
    target = F.Target(kick + hiss)
    balance = target.loss(np.concatenate([kick, np.zeros(target.n - len(t))]), parts=True)[5]
    assert balance < 0.5


def test_a_strike_that_starts_too_high_is_heard():
    # A kick holding 240 Hz for 7 ms before its sweep: the same sweep without the hold
    # starts higher and falls sooner, and the strike term scores it worse
    held = render(VoiceParams(wave=0, osc_freq=60.0, osc_decay_ms=400.0, mod_rate=60.0, mod_amount=24.0,
                              mod_hold_ms=7.0, osc_mix=1.0), 0.5)
    target = F.Target(held)
    assert target.strike is not None
    pad = lambda y: np.concatenate([y, np.zeros(target.n - len(y))])
    same = target.loss(pad(held), parts=True)[8]
    swept = render(VoiceParams(wave=0, osc_freq=60.0, osc_decay_ms=400.0, mod_rate=60.0, mod_amount=30.0,
                               osc_mix=1.0), 0.5)
    assert same < 0.1
    assert target.loss(pad(swept), parts=True)[8] > 2.0


def test_a_strike_the_render_comes_in_too_late_for_is_missed():
    # The same kick swelling in over 12 ms has no pitch where the sample strikes: those
    # milliseconds count as missed, not as left out
    kick = dict(wave=0, osc_freq=60.0, osc_decay_ms=400.0, mod_rate=60.0, mod_amount=24.0, osc_mix=1.0)
    target = F.Target(render(VoiceParams(**kick), 0.5))
    late = render(VoiceParams(**kick, osc_attack_ms=12.0), 0.5)
    assert target._strike_err(np.concatenate([late, np.zeros(target.n - len(late))])) > 4.0


def test_one_stray_half_cycle_does_not_unpitch_a_sweep(monkeypatch):
    sweep = np.log2([157.0, 120.0, 97.0, 81.0, 72.0, 48.0, 64.0, 67.0])   # the 707's Kick 01
    monkeypatch.setattr(F, '_half_cycles', lambda x: (np.arange(8.0), sweep))
    assert F.strike_jitter(None) > F.STRIKE_JITTER > F.strike_jitter(None, strays=False)


def test_kicks_and_toms_sweep_their_pitch_but_hand_drums_and_percussion_may_wobble():
    from pythonic.voice import MOD_DECAY
    for cats in (['bd'], ['tom']):
        assert F.mod_modes_for(cats) == (MOD_DECAY,)
    for cats in (['tom', 'perc'], ['perc', 'sd'], ['perc'], ['sd'], ['cowbell']):
        assert len(F.mod_modes_for(cats)) == 3


def test_a_tom_with_a_wobbling_pitch_is_fitted_with_a_sweep(tmp_path, monkeypatch):
    import soundfile as sf
    from pythonic.preset_manager import DrumPatchParser
    from pythonic.voice import MOD_SINE
    samples, out = tmp_path / 'samples', tmp_path / 'patches'
    samples.mkdir()
    tom = render(VoiceParams(osc_freq=120.0, osc_decay_ms=250.0, osc_mix=1.0,
                             mod_mode=MOD_SINE, mod_rate=12.0, mod_amount=6.0), 0.4)
    sf.write(samples / 'Tom.wav', tom, SR)
    monkeypatch.setattr('sys.argv', ['fit_samples.py', str(samples), str(out), '--prior', '',
                                     '--screen', '1', '--screen-evals', '4', '--starts', '1',
                                     '--evals', '8', '--restarts', '0', '--jobs', '1'])
    F.main()
    assert DrumPatchParser().parse_file(str(out / 'Tom.mtdrum'))['ModMode'] == 'Decay'


def bending_tom(**kw):
    from pythonic.voice import MOD_DECAY
    return render(VoiceParams(**{'osc_freq': 100.0, 'osc_decay_ms': 400.0, 'osc_mix': 1.0, 'mod_mode': MOD_DECAY,
                                 'mod_amount': 6.0, 'mod_rate': 500.0, **kw}), 0.5)


def test_the_bend_stops_where_the_body_has_died_into_a_rumble():
    # a tom falling 2 st whose body is gone after 180 ms, under a low rumble: past there its
    # loudest peak near the body is the edge of the search, not a pitch
    t = np.arange(int(0.4 * F.SR)) / F.SR
    f = 150.0 * 2.0 ** (-2.0 / 12.0 * np.minimum(t / 0.3, 1.0))
    body = np.sin(2 * np.pi * np.cumsum(f) / F.SR) * np.exp(-t / 0.06) * (t < 0.18)
    x = body + 0.02 * np.sin(2 * np.pi * 38.0 * t)
    f0, track = F.bend_of(x)
    late = F.BEND_MS >= 220
    assert np.isnan(track[late]).all()
    assert np.isfinite(track[~late]).sum() >= 4


def test_only_plain_toms_are_scored_on_their_bend():
    assert F.bends(['tom'])
    for cats in (['tom', 'perc'], ['bd'], ['sd'], ['perc']):
        assert not F.bends(cats)


def test_a_tom_that_holds_its_pitch_misses_the_bend_of_one_that_falls():
    tom = bending_tom()
    target = F.Target(tom)
    target.bend = F.bend_of(tom)
    fit = lambda y: np.pad(y, (0, max(target.n - len(y), 0)))[:target.n]
    assert target.loss(fit(tom), parts=True)[9] < 0.1
    # a fast sweep (a click) that lands on the same pitch and holds there
    held = bending_tom(mod_amount=60.0, mod_rate=20.0, osc_freq=float(np.exp2(target.bend[1][-1])))
    assert target.loss(fit(held), parts=True)[9] > 1.0


def test_the_bend_start_follows_the_bend_from_a_click():
    from pythonic.voice import MOD_DECAY
    tom = bending_tom()
    target = F.Target(tom)
    target.bend = F.bend_of(tom)
    click = VoiceParams(osc_freq=80.0, osc_decay_ms=400.0, osc_mix=1.0, mod_mode=MOD_DECAY,
                        mod_amount=80.0, mod_rate=20.0)
    assert target.bend_err(F.render(F.bend_start(click, target), target.n)) < 0.5


def test_a_clap_keeps_the_burst_envelope():
    from pythonic.voice import NENV_MOD
    assert F.noise_envs_for(['clap']) == (NENV_MOD,)
    assert len(F.noise_envs_for(['sd'])) == 3


def test_noise_has_no_strike_pitch():
    noise = np.random.default_rng(1).uniform(-1.0, 1.0, int(0.3 * SR)) * np.exp(-np.arange(int(0.3 * SR)) / (0.05 * SR))
    assert F.Target(noise).strike is None


def test_a_fitted_hold_is_written_to_the_patch():
    from pythonic.preset_manager import DrumPatchParser, DrumPatchWriter
    from pythonic.voice import params_from_patch
    p = VoiceParams(mod_hold_ms=6.0)
    text = DrumPatchWriter.format_patch(F.patch_dict(p, 'kick', False))
    assert params_from_patch(DrumPatchParser().parse_string(text)).mod_hold_ms == 6.0
    assert 'ModHold' not in DrumPatchWriter.format_patch(F.patch_dict(VoiceParams(), 'kick', False))


def test_categories_come_from_the_file_name_without_the_machine_label():
    import pathlib
    root = pathlib.Path('/samples')
    cats = lambda rel: F.categories_for(root / rel, root)
    # the machine Sequential TOM names its samples 'CC TOM Crash 01': a cymbal, not a tom
    assert cats('Sequential TOM/CC TOM Crash 01.wav') == ['cy']
    assert cats('Sequential TOM/HT TOM Tom 01.wav') == ['tom']
    assert cats('Roland TR-808/OH 808 Open Hat 01.wav') == ['oh']
    # a name without a drum word falls back on its folders
    assert cats('kicks/sample 01.wav') == ['bd']


def test_a_sample_starts_at_its_hit_past_a_lead_in(tmp_path):
    import soundfile as sf
    kick = render(VoiceParams(osc_freq=60.0, osc_decay_ms=150.0, osc_mix=1.0), 0.25)
    kick /= np.abs(kick).max()
    rng = np.random.default_rng(1)
    # 60 ms of a recording's noise (about -60 dB, so over the old -60 dB trim) before the hit
    lead = rng.standard_normal(int(0.06 * SR)) * 0.001
    sf.write(tmp_path / 'lead.wav', np.concatenate([lead, kick]), SR, subtype='FLOAT')
    sf.write(tmp_path / 'plain.wav', kick, SR, subtype='FLOAT')
    plain = F.load_target(str(tmp_path / 'plain.wav'), 2.0)
    led = F.load_target(str(tmp_path / 'lead.wav'), 2.0)
    assert abs(len(led) - len(plain)) < 0.001 * SR


def test_a_few_ms_of_near_silence_before_the_hit_are_left_out():
    hat = np.random.default_rng(2).standard_normal(int(0.1 * SR)) * np.exp(-np.arange(int(0.1 * SR)) / SR / 0.02)
    hat /= np.abs(hat).max()
    pre = np.random.default_rng(3).standard_normal(int(0.007 * SR)) * 0.001     # 7 ms at -60 dB
    x = np.concatenate([pre, hat])
    assert abs(F.onset(x) - len(pre)) < 0.001 * SR


def test_a_quiet_attack_or_a_flam_is_kept():
    # a soft first hit 25 dB under the main one, 20 ms before it: part of the sound
    hit = render(VoiceParams(osc_freq=200.0, osc_decay_ms=8.0, osc_mix=1.0), 0.05)
    hit /= np.abs(hit).max()
    x = np.zeros(int(0.2 * SR))
    x[:len(hit)] += 0.056 * hit
    x[int(0.02 * SR):int(0.02 * SR) + len(hit)] += hit
    assert F.onset(x) == 0


def test_a_long_sample_without_partials_up_high_has_no_bank():
    # its only peak is under 400 Hz: no partials to explain, and no crash
    t = np.arange(int(1.5 * SR)) / SR
    x = np.sin(2 * np.pi * 200.0 * t) * np.exp(-t / 0.8)
    freqs, power, _ = F._partials(x)
    assert len(freqs) == 0 and len(power) == 0
    assert F.metal_fundamentals(x) == ()


def two_tones(upper=0.8, seconds=0.4, seed=3):
    """A snare's two decaying tones (175 Hz over 28 ms, 335 Hz over 9 ms, time constants)
    under a little noise."""
    t = np.arange(int(seconds * SR)) / SR
    x = np.sin(2 * np.pi * 175.0 * t) * np.exp(-t / 0.028) + upper * np.sin(2 * np.pi * 335.0 * t) * np.exp(-t / 0.009)
    return x + 0.01 * np.random.default_rng(seed).standard_normal(len(t)) * np.exp(-t / 0.05)


def test_a_hit_of_two_tones_gets_their_ratio_balance_and_decays():
    m = F.second_tone(two_tones())
    assert m['osc_freq'] == pytest.approx(175.0, rel=0.01)
    assert m['osc2_ratio'] == pytest.approx(335.0 / 175.0, rel=0.01)
    assert m['osc2_balance'] == pytest.approx(0.4, rel=0.15)              # 0.8 of oscillator 1
    assert m['osc_decay_ms'] == pytest.approx(28.0 * F.T60, rel=0.2)       # to -60 dB
    assert m['osc2_decay_ms'] == pytest.approx(9.0 * F.T60, rel=0.2)


def test_an_upper_tone_louder_than_the_lower_turns_oscillator_1_down():
    # 12 dB over the lower tone at the hit, as on many TR-808 snares
    assert F.second_tone(two_tones(upper=4.0))['osc2_balance'] == pytest.approx(1.0 - 0.5 / 4.0, abs=0.03)


def test_a_hit_of_one_tone_leaves_oscillator_2_off():
    assert F.second_tone(two_tones(upper=0.0)) is None


def test_a_weak_upper_tone_leaves_oscillator_2_off():
    # 10 dB under the lower tone at the hit: on such snares the fits with it lost by ear
    assert F.second_tone(two_tones(upper=0.3)) is None


def test_oscillator_2_rides_on_the_vector_after_the_metal_section():
    p = VoiceParams(osc2_balance=0.4, osc2_ratio=1.9, osc2_decay_ms=60.0, metal_band1_level=0.5)
    for metal in (False, True):
        u = F.encode(p, metal=metal, osc2=True)
        assert len(u) == len(F.controls(metal, True))
        q = F.decode(u, F.switches_of(p), BANK_606, osc2=True)
        assert q.metal_band1_level == (pytest.approx(0.5) if metal else 0.0)
        for name, *_ in F.OSC2_CONTINUOUS:
            assert getattr(q, name) == pytest.approx(getattr(p, name), rel=1e-6)
    assert F.decode(F.encode(p), F.switches_of(p)).osc2_balance == 0.0


def test_a_fitted_oscillator_2_is_written_to_the_patch():
    keys = F.patch_dict(VoiceParams(osc2_balance=0.4, osc2_ratio=1.9), 'SD', False)
    assert keys['Osc2Bal'] == pytest.approx(40.0) and keys['Osc2Ratio'] == pytest.approx(1.9)
    assert 'Osc2Bal' not in F.patch_dict(VoiceParams(), 'SD', False)


def test_toms_and_snares_are_not_scored_on_their_punch():
    assert F.punch_weight(['tom']) == F.punch_weight(['tom', 'perc']) == F.punch_weight(['sd']) == 0.0
    for cats in (['bd'], ['clap'], ['perc'], ['cowbell']):
        assert F.punch_weight(cats) == F.PUNCH_WEIGHT


def test_a_fit_from_the_current_patch_ends_no_worse_than_it(tmp_path):
    import soundfile as sf
    from pythonic.voice import MOD_DECAY
    tom = bending_tom()
    path = tmp_path / 'Tom.wav'
    sf.write(path, tom, F.SR)
    # the patch that made the tom: a cold fit this short never finds it
    current = VoiceParams(osc_freq=100.0, osc_decay_ms=400.0, osc_mix=1.0, mod_mode=MOD_DECAY,
                          mod_amount=6.0, mod_rate=500.0)
    patch = tmp_path / 'Tom.mtdrum'
    patch.write_text(F.DrumPatchWriter.format_patch(F.patch_dict(current, 'Tom', False)), encoding='utf-8')
    job = {'path': str(path), 'name': 'Tom', 'cats': ['tom'], 'library': [], 'prior': '', 'screen': 1,
           'screen_evals': 4, 'starts': 1, 'evals': 8, 'restarts': 0, 'sigma': 0.2, 'max_seconds': 1.0,
           'peak_db': -1.0, 'seed': 0, 'partials': False}
    cold = F.fit_one(job)
    warm = F.fit_one({**job, 'start': str(patch)})
    x = F.load_target(str(path), 1.0)
    target = F.Target(x, ended=True)
    target.bend = F.bend_of(x)
    target.punch_weight = F.punch_weight(['tom'])
    assert warm['loss'] <= target.score(F.params_from_patch(F.DrumPatchParser().parse_file(str(patch)))) + 1e-9
    assert warm['loss'] < cold['loss']


def test_the_fitter_starts_each_sample_from_its_current_fit(tmp_path, monkeypatch):
    import soundfile as sf
    from pythonic.voice import MOD_DECAY
    samples, current, out = tmp_path / 'samples' / 'Machine', tmp_path / 'current' / 'Machine', tmp_path / 'out'
    samples.mkdir(parents=True)
    current.mkdir(parents=True)
    sf.write(samples / 'Tom.wav', bending_tom(), F.SR)
    made_it = VoiceParams(osc_freq=100.0, osc_decay_ms=400.0, osc_mix=1.0, mod_mode=MOD_DECAY,
                          mod_amount=6.0, mod_rate=500.0)
    (current / 'Tom.mtdrum').write_text(F.DrumPatchWriter.format_patch(F.patch_dict(made_it, 'Tom', False)),
                                        encoding='utf-8')
    monkeypatch.setattr('sys.argv', ['fit_samples.py', str(tmp_path / 'samples'), str(out), '--prior', '',
                                     '--from', str(tmp_path / 'current'), '--screen', '1', '--screen-evals', '4',
                                     '--starts', '1', '--evals', '8', '--restarts', '0', '--jobs', '1'])
    F.main()
    fit = F.params_from_patch(F.DrumPatchParser().parse_file(str(out / 'Machine' / 'Tom.mtdrum')))
    assert fit.osc_freq == pytest.approx(100.0, rel=0.05)


def test_a_noise_is_at_its_peak_by_the_end_of_the_sample():
    x = render(VoiceParams(osc_freq=400.0, osc_decay_ms=60.0), 0.15)
    target = F.Target(x)
    swell = VoiceParams(osc_freq=400.0, osc_decay_ms=60.0, osc_mix=0.9, noise_attack_ms=1300.0,
                        noise_decay_ms=3000.0)
    assert target.bounded(swell).noise_attack_ms == pytest.approx(150.0, abs=1.0)
    assert target.score(swell) == target.score(target.bounded(swell))



def test_a_clap_holding_a_snares_two_tones_gets_oscillator_2(tmp_path):
    import soundfile as sf
    from scipy import signal
    rng = np.random.default_rng(3)
    t = np.arange(int(0.3 * SR)) / SR
    b, a = signal.butter(2, [800.0, 1800.0], 'band', fs=SR)
    noise = signal.lfilter(b, a, rng.standard_normal(len(t))) * np.exp(-t / 0.08)
    tones = np.sin(2 * np.pi * 250.0 * t) * np.exp(-t / 0.02) + 0.9 * np.sin(2 * np.pi * 500.0 * t) * np.exp(-t / 0.008)
    job = {'name': 'HC 808 Clap 01', 'cats': ['clap'], 'library': [], 'prior': '', 'screen': 1, 'screen_evals': 20,
           'starts': 1, 'evals': 40, 'restarts': 0, 'sigma': 0.2, 'max_seconds': 1.0, 'peak_db': -1.0, 'seed': 0}
    for name, clap, two in (('snare', noise + tones, True), ('noise', noise, False)):
        path = tmp_path / f'{name}.wav'
        sf.write(path, 0.5 * clap / np.abs(clap).max(), SR)
        assert (F.fit_one({**job, 'path': str(path)})['params'].osc2_balance > 0.0) == two


# ---------------------------------------------------------------- the click
def tom_with_stick(**kw):
    """A tom with a stick on it: a swept sine under a wide burst of noise."""
    return VoiceParams(**{**dict(osc_freq=110.0, osc_mix=1.0, mod_amount=4.0, mod_rate=30.0, osc_decay_ms=300.0,
                                 osc_attack_ms=2.0, distortion=0.0, click_level=0.6, click_freq=3000.0,
                                 click_q=0.7, click_decay_ms=12.0), **kw})


def test_a_missing_stick_is_given_back_at_its_own_level():
    target = F.Target(render(tom_with_stick(), 0.6))
    q, how = F.fit_click(tom_with_stick(click_level=0.0), target)
    assert how.startswith('click')
    want, got = (F.attack_profile(F.render(p, target.n), target.energy) for p in (tom_with_stick(), q))
    assert np.abs(want - got).mean() < 2.0
    assert 0.5 <= q.click_q <= 1.5 + 1e-9


def test_a_fit_that_has_its_attack_gets_no_click():
    plain = tom_with_stick(click_level=0.0)
    q, how = F.fit_click(plain, F.Target(render(plain, 0.6)))
    assert how == '' and q == plain


def test_a_fitted_click_is_written_to_the_patch():
    keys = F.patch_dict(tom_with_stick(), 'tom', False)
    assert keys['ClickLvl'] == pytest.approx(60.0) and keys['ClickFreq'] == 3000.0
    assert 'ClickLvl' not in F.patch_dict(tom_with_stick(click_level=0.0), 'tom', False)
