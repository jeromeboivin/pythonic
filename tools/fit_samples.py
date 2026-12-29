"""
Fit a .mtdrum drum patch to each one-shot WAV in a folder.

    venv/bin/python tools/fit_samples.py <samples dir> <output dir> [--wav]

Each sample is matched in five steps:

A hat, cymbal, shaker, hand drum or timbale (tom and percussion at once), rim,
or a block or clave (by its folder or file name) gets the partials section,
fitted by analysis in tools/fit_partials.py: noise in 32 bands of 48 dB an
octave, each with a level, a decay and a click at the hit, its real tones as
partials (a rim's: the peaks of its first 50 ms), and a cut where the sound
drops away or the sample ends; a shaker's fades in over its time to peak, and
one that swells holds there, then falls as fast as the sample. A hand drum
that is one swept tone (an analog conga) keeps the classic voice only. The
oscillator and noise of the patch then hold a classic version of the same
sound, fitted as below without the metal section, for engines that have
neither section (the PO-32 among them); one of these samples that is noise through
one resonance (an analog tambourine) gets the noise and band-pass of the
classic voice alone instead. --no-partials leaves the section out,
and --sections refits only the section of patches already in the output
folder, keeping their classic version.

A sample whose energy above 2 kHz is mostly steady partials (cowbells, and
hats and cymbals without the partials section) is fitted with the metal
section on: the six oscillator frequencies are the square-wave fundamentals
whose odd harmonics explain those partials, and the search adds the
band-passes, their decays and levels, the Q and the high-pass. A cowbell of a
machine in COWBELL_SQUARE_MACHINES gets one square on each of its two pitches
instead, the four others silent.

A snare whose first 50 ms ring at two pitches, as an analog snare's two
oscillators do, the upper one at least 4.4 dB under the lower one or louder,
gets oscillator 2 (a rim, which gets the partials section, does not): each
start is tried again with oscillator 1 on the longer of the two tones and
oscillator 2 at the other's ratio, balance and decay, and the search moves
them.

1. Starts: patches built on the partials found in the sample, the
   predictions of the model trained by tools/fit_prior.py (fit_prior.pt at the
   repository root), and, with --library-dir, random drum patches of the
   sample's category (guessed from its folder and file name). Each is rendered
   and scored once.
2. Screening: a short CMA-ES run from the best starts of each kind, each with
   its own switch settings (wave, pitch mod mode, noise filter, noise envelope).
3. Long runs: CMA-ES from the best screened starts, with the switches fixed,
   restarted from its best point with a doubled population (IPOP).
4. Switches: a short run with each single switch changed; a better one is
   polished with another long run.
5. Click, on a kick, tom or hand drum without the partials section: when the
   fit is 7 dB short of the sample from 1 to 3 or 3 to 8 kHz over the first 10 ms, a
   click at the sample's own level, wide so it is not heard as a note, kept if
   it brings the attack nearer. --clicks does only this, on the patches already
   in the output folder.

The score compares the render with the sample after scaling the render to the
sample's energy, so it ignores loudness; Level is then set so the patch peaks
at --peak-db. It sums:

- log-mel spectrogram differences in dB at three resolutions, plus a fine
  linear spectrum below 2 kHz and the frame energy envelope. Each cell is
  weighted by how loud it is in the louder of the two signals, from 0 at
  50 dB under the peak to 1 at the peak, so the audible parts dominate;
- the relative magnitude error of the mel spectrograms (x10);
- how far the energy below 2 kHz sits in pitch from the sample's, as the
  earth mover's distance between the two spectra on an octave scale (x12, so
  a semitone costs 1), weighted by the share of the sample's energy below
  2 kHz. Unlike the spectral differences, it shrinks as a partial moves
  toward the right pitch;
- above 2 kHz, where the mel bands are too wide to tell partials from noise,
  the dB difference of the fine spectra summed over the sound (x0.25) and the
  difference in the share of that energy held by partials (x5), both weighted
  by the share of the sample's energy above 2 kHz;
- the dB difference of the octave bands from 125 Hz to 16 kHz frame by frame
  (x0.5), every octave counting the same however quiet, so the body under a
  loud band (the lows of a cymbal under its sizzle) is matched too. Levels
  stop at the sample's noise floor (its quietest level in each octave, and
  at most 60 dB under its loudest band), so the hiss of the recording under
  a quiet tail is not copied;
- for a metal sample, the dB difference of each of its partials, summed over
  the sound (x0.4): the render has them at the same frequencies, and their
  levels carry the shape of the sample's filters;
- the dB difference of the RMS level re the peak over windows of the first
  200 ms, finer at the strike (x1). The spectra ignore the waveform: a spiky
  render scores as well as a dense one, then plays quieter once its level is
  set by the peak, and a kick loses its punch;
- for a pitched drum, the semitones between the pitches of the half cycles
  over the first 50 ms, the first ones counting most (x1): the fine spectra
  are too long to hear where a sweep starts, and a strike that starts too
  high makes the drum sound small;
- for a plain tom, the semitones between the pitches of its body from 40 to
  300 ms (x2), and one more start: the best one with its pitch envelope set to
  follow them. A tom bends down a few semitones over that time, which neither
  the strike nor the fine spectra hear.

Samples are mixed to mono and trimmed to their hit, past any near-silent
lead-in before it (a recording's noise, or a capture's few milliseconds). The
output folder gets one <sample name>.mtdrum per sample, in the same subfolder
as the sample in the sample folder, and fit_report.csv; --wav adds <sample
name>.fit.wav next to it: the patch alone, in stereo, as the app plays it
(loaded into a new channel and hit at velocity 127, until it dies away).
--previews writes those again for the patches already in the output folder,
without fitting.
"""

from __future__ import annotations

import os

# one BLAS thread per worker process: the samples are fitted in parallel instead
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import concurrent.futures
import csv
import dataclasses
import importlib.util
import itertools
import math
import pathlib
import random
import sys
import time

import cma
import numpy as np
import scipy.fft
import scipy.ndimage
import scipy.optimize
import scipy.signal
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pythonic.drum_channel import voice_seed  # noqa: E402
from pythonic.preset_manager import (DrumPatchParser, DrumPatchWriter,  # noqa: E402
                                     apply_drum_patch_to_channel, convert_drum_patch_data)
from pythonic.synthesizer import PythonicSynthesizer  # noqa: E402
from pythonic.voice import (DrumVoice, FILT_BP, FILT_HP, FILT_LP, METAL_FREQS, MOD_DECAY, MOD_NOISE, MOD_SINE,  # noqa: E402
                            NENV_EXP, NENV_LINEAR, NENV_MOD, VoiceParams, WAVE_SAW, WAVE_SINE, WAVE_TRI,
                            MAX_PARTIALS, PARTIALS_DEFAULTS, attack_norm, format_bands, metal_on, params_from_patch, parse_bands,
                            partials_on, osc2_on, click_on)

sys.path.insert(0, str(ROOT / 'tools'))
import fit_partials  # noqa: E402  (next to this script)

SR = 44100
DEFAULT_PRIOR = ROOT / 'fit_prior.pt'

# File or folder name keyword -> --library-dir subfolders to draw starts from.
# The first match wins; a sample that matches nothing draws from every subfolder.
CATEGORIES = [
    ('closed', ['ch']), ('open', ['oh']), ('hat', ['ch', 'oh']),
    ('kick', ['bd']), ('bass drum', ['bd']), ('bd', ['bd']),
    ('snare', ['sd']), ('sd', ['sd']),
    ('clap', ['clap']), ('snap', ['clap', 'perc']),
    ('rim', ['perc', 'sd']),
    ('tom', ['tom']), ('conga', ['tom', 'perc']), ('timbale', ['tom', 'perc']),
    ('bongo', ['tom', 'perc']),
    ('cowbell', ['cowbell']),
    ('crash', ['cy']), ('ride', ['cy']), ('cymbal', ['cy']),
    ('shaker', ['shaker']), ('rachet', ['shaker', 'perc']), ('ratchet', ['shaker', 'perc']),
    ('maraca', ['shaker']), ('tamb', ['shaker']), ('cabasa', ['shaker']),
    ('block', ['wood', 'perc']), ('clave', ['wood', 'perc']),
    ('perc', ['perc']),
]
CHOKE_CATEGORIES = {'ch', 'oh'}
PARTIAL_CATEGORIES = {'ch', 'oh', 'cy', 'shaker', 'wood'}     # get the partials section (unless --no-partials)
# ... and so do hand drums and timbales (tom and perc at once): their fixed modes are what
# the classic voice cannot copy (on the TR-727, 13 of 13 bongos and timbales won with the
# section). Not plain toms: the section's partials cannot sweep down like an analog tom
SECTION_PAIR = {'tom', 'perc'}
# ... and rims (percussion and snare at once), whose two or three tones the classic voice
# cannot hold either; their tones are found as a short hit's (fit_partials.short_tones).
# 7 of 14 won, the TR-808's 3 of 4
RIM_PAIR = {'perc', 'sd'}
# A shaker swells into its shake (its loudest 6-45 ms in), where a section starts at its
# loudest: "sounds like a closed hat". Its section fades in over that time (8 of 9 won)
SWELL_CATEGORIES = {'shaker'}
BURST_CATEGORIES = {'cy'}           # fall in two stages, a burst then the ring (fit_partials.burst_bands)


def gets_section(cats) -> bool:
    return bool(set(cats) & PARTIAL_CATEGORIES) or SECTION_PAIR <= set(cats) or RIM_PAIR <= set(cats)


# An analog conga is one tone swept down, which the section copies as a row of partials
# around it that beat ("robotic"): on the classic voice 28 of 30 TR-808 congas won. Such a
# hand drum has SWEPT_TONES or more tones with SWEPT_SHARE of their energy within
# SWEPT_OCTAVES of the strongest; a sampled conga's modes spread wider (0.58-0.94)
SWEPT_TONES = 4
SWEPT_SHARE = 0.97
SWEPT_OCTAVES = 0.35


def swept_tone(x: np.ndarray) -> bool:
    rows = fit_partials.real_tones(x)
    if len(rows) < SWEPT_TONES:
        return False
    energy = rows[:, 1] ** 2 * rows[:, 2]
    near = np.abs(np.log2(rows[:, 0] / rows[np.argmax(energy), 0])) < SWEPT_OCTAVES
    return float(energy[near].sum() / energy.sum()) >= SWEPT_SHARE


def wants_section(cats, x: np.ndarray) -> bool:
    """Whether a sample of these categories gets the partials section."""
    return gets_section(cats) and not (SECTION_PAIR <= set(cats) and swept_tone(x))


# On a short hit of wood or skin the analysis underrates the fast-dying tones, and the noise
# bands take what they leave: "too noisy", "missing harmonics". Bands 9 dB down won 23 of 24;
# then 15 dB down won 6 of 7 blocks and claves, while congas wanted no more than 9
WOOD_BANDS_DB = -15.0
HAND_DRUM_BANDS_DB = -9.0


def bands_db(cats) -> float:
    """How far under the analysis a section's noise bands are set for these categories."""
    if 'wood' in cats:
        return WOOD_BANDS_DB
    if set(cats) & METAL_CATEGORIES:
        return METAL_BANDS_DB
    return HAND_DRUM_BANDS_DB if SECTION_PAIR <= set(cats) or RIM_PAIR <= set(cats) else 0.0

# Continuous controls: (VoiceParams field, low, high, scale). 'knob' attacks
# are fitted as the knob position of the attack curve; 'amount' is the
# signed square-root pitch mod amount the engine uses, scaled by the mode range.
# A narrow band-passed noise rings like a note: the fits that used one as the tone of a
# drum were heard as wrong tone, robotic or resonant (58 % of them against 22 %), and
# capped they won by ear on cowbells and rims. Toms keep the full range: there the
# narrow noise carries the drum's note, and capped they lost
NOISE_BP_Q_MAX = 4.0
FREE_Q_CATEGORIES = {'tom'}
# A tom rings with a clear note, and distortion is heard on it: of the toms fitted
# with more than 20, 2 of 24 were good and 8 were noted "distorted" (10 of 17 under it);
# capped, 5 weak toms of 11 won by ear and 1 lost
DIST_CAP_CATEGORIES = {'tom'}
TOM_DIST_MAX = 0.2

CONTINUOUS = [
    ('osc_freq', 20.0, 20000.0, 'log'),
    ('osc_attack_ms', 0.0, 1.0, 'knob'),
    ('osc_decay_ms', 10.0, 10000.0, 'log'),
    ('mod_rate', 1.0, 2000.0, 'log'),
    ('mod_amount', -1.0, 1.0, 'amount'),
    ('noise_freq', 20.0, 20000.0, 'log'),
    ('noise_q', 0.5, 20.0, 'log'),
    ('noise_attack_ms', 0.0, 1.0, 'knob'),
    ('noise_decay_ms', 10.0, 10000.0, 'log'),
    ('osc_mix', 0.0, 1.0, 'linear'),
    ('distortion', 0.0, 1.0, 'linear'),
    ('eq_freq', 20.0, 20000.0, 'log'),
    ('eq_gain_db', -40.0, 40.0, 'linear'),
    # last, so the vectors of a prior model trained without it stay aligned
    ('mod_hold_ms', 0.0, 40.0, 'linear'),
]
# The metal section's controls, appended to the vector of a metal sample (its
# oscillator frequencies come from the analysis and stay fixed)
METAL_CONTINUOUS = [
    ('metal_band1_freq', 500.0, 16000.0, 'log'),
    ('metal_band1_decay_ms', 10.0, 10000.0, 'log'),
    ('metal_band1_level', 0.0, 1.0, 'linear'),
    ('metal_band1_q', 0.5, 20.0, 'log'),
    ('metal_band2_freq', 500.0, 16000.0, 'log'),
    ('metal_band2_decay_ms', 10.0, 10000.0, 'log'),
    ('metal_band2_level', 0.0, 1.0, 'linear'),
    ('metal_band2_q', 0.5, 20.0, 'log'),
    ('metal_curve', 0.0, 1.0, 'linear'),
    ('metal_drive', 0.0, 1.0, 'linear'),
    ('metal_hp_freq', 20.0, 16000.0, 'log'),
]
# The two notes of a cowbell die apart in most recordings: on the TR-707 the upper one is 20 dB
# down in 25 ms, the lower one in 95 ms; on the RZ-1, TR-626 and TR-505 it goes either way. Only
# the TR-808's decay together. The split sends squares 1-3 (the lower note: a bank is sorted)
# to band 1 and 4-6 to band 2, so each note has its own decay; a cowbell's fit searches it,
# and starts once on it with each band on its note's measured decay. Refitted so, cowbells won
# 9 by ear and lost 5; those that took the split (0.3 or more) won 5 of 7, the TR-707's lost
METAL_SPLIT_CATEGORIES = {'cowbell'}
METAL_SPLIT = ('metal_split', 0.0, 1.0, 'linear')
# An analog snare rings at two pitches, the TR-808's at about 175 and 335 Hz, the upper one
# dying three times as fast and often hitting louder. The oscillator alone holds one of them,
# and the fits that took the upper one were heard as "wrong tone". A snare whose first 50 ms
# ring at two pitches, the upper one at a balance of OSC2_MIN_BALANCE or more (second_tone),
# gets oscillator 2, started at its measured ratio, balance and decay: 25 such snares won by
# ear and 13 lost (9 to 1 on the TR-808 snares whose upper tone dominates), where those with
# a weaker upper tone lost 10 to 4. Not under the partials section: rims fitted on the classic
# voice with it instead won 9 and lost 10. Its controls are appended to the vector after the
# metal section's
OSC2_CATEGORIES = {'sd'}
# Many TR-808 claps hold a snare's two tones (about 250 Hz and its octave, dying in 120 and 55
# ms) under the noise: "sounds like a mix of snare and rim shot, the fit has no rim". Such a
# clap gets oscillator 2 when both its tones are under CLAP_TONES_HZ; above it, the two
# strongest peaks of a clap are its noise band ringing, not tones. Judged by ear on 11 claps:
# 6 better, 3 the same, 2 worse
CLAP_TONES_HZ = 600.0
OSC2_MIN_BALANCE = 0.3      # the upper tone at least 4.4 dB under the lower one at the hit
OSC2_CONTINUOUS = [
    ('osc2_balance', 0.0, 1.0, 'linear'),
    ('osc2_ratio', 0.25, 8.0, 'log'),
    ('osc2_decay_ms', 10.0, 10000.0, 'log'),
]
SWITCHES = ('wave', 'mod_mode', 'noise_filter', 'noise_env')
SWITCH_CHOICES = 3
WAVE_NAMES = ('sine', 'triangle', 'saw')
WAVES = (0, 1, 2)          # oscillator waves a fit may use (--waves)
# A triangle's odd harmonics copy the grit of an 8-bit kick or tom, but they were heard
# as a tonal artifact, robotic or the wrong tone (19 of 52 fits against 3 of 43 on a
# sine), and refitted without one these drums won by ear. Snares keep it: there it
# fills a body that is mostly noise, and taken away it lost
NO_TRIANGLE_CATEGORIES = {'bd', 'tom', 'clap', 'perc', 'cowbell'}


def waves_for(cats) -> tuple:
    return (0, 2) if set(cats) & NO_TRIANGLE_CATEGORIES else WAVES


# A clap is a few bursts of noise ~10 ms apart, then its tail: the noise envelope's Mod
# mode (bursts through its attack) makes them; fitted on the others, the shots blur
# into one ("we do not hear the burst", "robotic")
CLAP_CATEGORIES = {'clap'}


def noise_envs_for(cats) -> tuple:
    return (NENV_MOD,) if set(cats) & CLAP_CATEGORIES else (NENV_EXP, NENV_LINEAR, NENV_MOD)


# A kick or a plain tom sweeps its pitch down: fitted with the Sine or Noise modulation,
# its pitch wobbles. Refitted on the sweep alone, 11 of 15 such fits won by ear and none
# lost (the wobbling fits graded Good or better held). Hand drums (tom and percussion at
# once), rims and other percussion keep all three: on hand drums the sweep won 3, lost 3
SWEEP_ONLY_CATEGORIES = {'bd', 'tom'}
MOD_MODES = (MOD_DECAY, MOD_SINE, MOD_NOISE)


def mod_modes_for(cats) -> tuple:
    cats = set(cats)
    return (MOD_DECAY,) if cats & SWEEP_ONLY_CATEGORIES and 'perc' not in cats else MOD_MODES


def mod_range(mod_mode: int) -> float:
    return 96.0 if mod_mode == MOD_DECAY else 48.0


def controls(metal: bool = False, osc2: bool = False, split: bool = False) -> list:
    """The continuous controls of a vector, in order: the classic voice's, then those of the
    metal section (and its split) and of oscillator 2 when the fit has them."""
    return (CONTINUOUS + (METAL_CONTINUOUS + ([METAL_SPLIT] if split else []) if metal else [])
            + (OSC2_CONTINUOUS if osc2 else []))


def encode(p: VoiceParams, metal: bool = False, osc2: bool = False, split: bool = False) -> np.ndarray:
    """Unit-cube vector of the continuous controls of p (and of its metal section, its split,
    and oscillator 2)."""
    u = []
    for name, lo, hi, scale in controls(metal, osc2, split and metal):
        v = float(getattr(p, name))
        if not math.isfinite(v):
            v = hi if v > 0 else lo
        if scale == 'log':
            x = math.log(min(max(v, lo), hi) / lo) / math.log(hi / lo)
        elif scale == 'knob':
            x = attack_norm(v)
        elif scale == 'amount':
            a = min(max(v / mod_range(p.mod_mode), -1.0), 1.0)
            x = (math.copysign(math.sqrt(abs(a)), a) + 1.0) / 2.0
        else:
            x = (min(max(v, lo), hi) - lo) / (hi - lo)
        u.append(x)
    return np.clip(np.array(u), 0.0, 1.0)


# The controls a metal sample leaves alone: its colour comes from the metal band-passes
# (the drum machines have no EQ on their metal path), and an EQ boost up high makes
# the metal sound smaller
METAL_FIXED = {'eq_gain_db': 0.0}


def decode(u: np.ndarray, switches: tuple, freqs: tuple = (), bp_q_max: float = NOISE_BP_Q_MAX,
           dist_max: float = 1.0, osc2: bool = False, osc_max: float = math.inf,
           split: bool = False) -> VoiceParams:
    """VoiceParams from a unit-cube vector and the (wave, mod mode, filter, env) switches;
    a vector longer than CONTINUOUS (and oscillator 2's controls, with osc2) carries
    the metal section, on the oscillator freqs (and leaves METAL_FIXED as it says)."""
    fields = dict(zip(SWITCHES, switches))
    metal = len(u) - (len(OSC2_CONTINUOUS) if osc2 else 0) > len(CONTINUOUS)
    if metal:
        fields.update(zip(METAL_FREQS, freqs))
    for x, (name, lo, hi, scale) in zip(np.clip(u, 0.0, 1.0), controls(metal, osc2, split and metal)):
        x = float(x)
        if scale == 'log':
            v = lo * (hi / lo) ** x
        elif scale == 'knob':
            v = attack_time_s_from_knob(x) * 1000.0
        elif scale == 'amount':
            s = 2.0 * x - 1.0
            v = math.copysign(s * s, s) * mod_range(fields['mod_mode'])
        else:
            v = lo + x * (hi - lo)
        fields[name] = v
    if metal:
        fields.update(METAL_FIXED)
    if fields['noise_filter'] == FILT_BP:
        fields['noise_q'] = min(fields['noise_q'], bp_q_max)
    fields['distortion'] = min(fields['distortion'], dist_max)
    fields['osc_freq'] = min(fields['osc_freq'], osc_max)
    return VoiceParams(**fields)



def attack_time_s_from_knob(p: float) -> float:
    return p * math.exp(p * 5.526204586 - 3.223619223) if p > 1e-6 else 0.0


def switches_of(p: VoiceParams) -> tuple:
    return tuple(int(getattr(p, s)) for s in SWITCHES)


def neutral(p: VoiceParams) -> VoiceParams:
    """p with the controls the fit leaves alone at their written values."""
    return VoiceParams(**{**p.__dict__, 'noise_stereo': False, 'pan': 0.0, 'level_db': 0.0,
                          'osc_vel': 0.0, 'noise_vel': 0.0, 'mod_vel': 0.0, 'pitch_ratio': 1.0,
                          'mono': False})


# --------------------------------------------------------------------------- audio
def render(p: VoiceParams, n: int) -> np.ndarray:
    """n mono samples of p hit at velocity 127, exactly as the previews play it (preview_audio):
    the voice of the app's first channel, its noise and free-running phases included."""
    v = DrumVoice(SR, seed=voice_seed(0))
    v.set_params(p)
    v.trigger(127)
    return v.process(n).astype(np.float64).mean(axis=1)


LEAD_IN_DB = -30.0      # a stretch before the hit never louder than this re its loudest is a lead-in


def onset(x: np.ndarray) -> int:
    """Index of x's hit, 0 unless x has a lead-in (45-100 ms of a recording's noise above
    -60 dB on some machines, or a few ms of near-silence on many captures): the first
    millisecond whose RMS comes within 20 dB of its loudest, backed up to where the RMS
    (over 0.25 ms) last stood 40 dB under that loudest, at most 10 ms back, less 2 samples -
    when what it leaves out stays LEAD_IN_DB under the loudest. A render starts at once, so
    a target that starts late asks the patch for a slow attack. A quiet attack, a flam or
    the first bursts of a clap are kept."""
    rms = lambda n: np.sqrt(np.convolve(x ** 2, np.ones(n) / n, 'same'))
    e1, e = rms(44), rms(11)
    top = float(e1.max())
    i = int(np.argmax(e1 > top * 0.1))
    lo = max(0, i - int(0.010 * SR))
    quiet = np.nonzero(e[lo:i] < top * 0.01)[0]
    start = max(lo + (int(quiet[-1]) if len(quiet) else 0) - 2, 0)
    # (the last millisecond's RMS already hears the hit)
    ahead = e1[:max(start - 44, 0)]
    if start == 0 or (len(ahead) and ahead.max() > top * 10.0 ** (LEAD_IN_DB / 20.0)):
        return 0
    return start


def load_target(path: str, max_seconds: float) -> np.ndarray:
    """Mono sample, resampled to SR if needed, trimmed to where it rises over -60 dB, then to
    its hit (onset: the same place unless it has a lead-in), and to max_seconds."""
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = scipy.signal.resample_poly(x, SR // g, sr // g)
    peak = np.abs(x).max()
    if peak <= 0:
        raise ValueError('silent sample')
    x = x - dc_offset(x)
    peak = np.abs(x).max()
    x = x[max(int(np.argmax(np.abs(x) > peak * 1e-3)) - 2, 0):]
    return x[onset(x):][:int(max_seconds * SR)]


DC_TAIL_MS = 5.0        # a recording's offset is read off its last milliseconds ...
DC_TAIL_STILL = 0.02    # ... when they stay this still (re its peak): a sound still going has none


def dc_offset(x: np.ndarray) -> float:
    """The constant a recording stands on (some captures sit a few % off zero, which reads
    as a sound that never ends), from its quiet end; 0 when its end is not quiet."""
    tail = x[-max(int(DC_TAIL_MS / 1000.0 * SR), 1):]
    return float(np.median(tail)) if tail.std() < DC_TAIL_STILL * np.abs(x).max() else 0.0


def mel_bank(n_fft: int, n_mels: int) -> np.ndarray:
    """(bins, bands) triangular mel filters from 30 Hz to Nyquist."""
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    edges = hz(np.linspace(mel(30.0), mel(SR / 2.0), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / SR)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, mid, hi = edges[i:i + 3]
        rise = (bins - lo) / max(mid - lo, 1e-9)
        fall = (hi - bins) / max(hi - mid, 1e-9)
        fb[i] = np.clip(np.minimum(rise, fall), 0.0, None)
    # bands narrower than a bin still get the nearest bin
    for i in np.where(fb.sum(axis=1) == 0)[0]:
        fb[i, np.argmin(np.abs(bins - edges[i + 1]))] = 1.0
    return fb.T.astype(np.float32)


def stft_power(x: np.ndarray, n_fft: int, hop: int, win: np.ndarray) -> np.ndarray:
    """(frames, bins) power spectrogram, the first frame centred on sample 0."""
    y = np.concatenate([np.zeros(n_fft // 2, np.float32), x.astype(np.float32),
                        np.zeros(n_fft, np.float32)])
    spec = scipy.fft.rfft(np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop] * win, axis=1)
    return spec.real ** 2 + spec.imag ** 2


RESOLUTIONS = [(n_fft, n_fft // 4, np.hanning(n_fft).astype(np.float32), mel_bank(n_fft, n_mels))
               for n_fft, n_mels in ((2048, 96), (512, 64), (128, 32))]
ENV_WIN, ENV_HOP = 256, 64

# Fine spectrum for the pitch of low partials: 5.4 Hz bins from 30 Hz to 2 kHz
FINE_FFT, FINE_HOP = 8192, 1024
FINE_WIN = np.hanning(FINE_FFT).astype(np.float32)
_fine_hz = np.fft.rfftfreq(FINE_FFT, 1.0 / SR)
FINE_BINS = np.where((_fine_hz >= 30.0) & (_fine_hz <= 2000.0))[0]
FINE_STEP_OCT = np.diff(np.log2(_fine_hz[FINE_BINS]))   # octave width between neighbouring bins
# The same fine spectrum from 2 to 16 kHz, summed over the sound: the partials of
# metal sounds, which the mel bands (some 270 Hz wide at 7 kHz) blur into noise
SUM_BINS = np.where((_fine_hz > 300.0) & (_fine_hz <= 16000.0))[0]
HIGH_IN_SUM = _fine_hz[SUM_BINS] > 2000.0
TONAL_SPAN = 151       # bins (about 800 Hz) of the running median a partial stands above
TONAL_DB = 8.0         # a bin this far above the running median belongs to a partial

FLOOR_DB = 50.0        # weights and log floors reach zero this far under the peak
TAIL_SECONDS = 0.15    # a target is compared against silence this long past its end at least
MAG_WEIGHT = 10.0      # score per unit of relative magnitude error
PITCH_WEIGHT = 12.0    # score per octave of pitch distance below 2 kHz
HIGH_WEIGHT = 0.25     # score per dB of summed high spectrum difference above 2 kHz
BALANCE_WEIGHT = 0.5   # score per dB of octave band balance difference
BALANCE_RANGE = 60.0   # dB under a frame's loudest octave that its balance reaches
NOISE_MARGIN = 3.0     # dB over a sample's quietest level in an octave that counts as its noise floor
NOISE_RANGE = 60.0     # dB under the sample's loudest octave band where its noise floor starts at most
PARTIAL_WEIGHT = 0.4   # score per dB of partial level difference (metal samples)
PUNCH_WEIGHT = 1.0     # score per dB of loudness difference re the peak over the first 200 ms
# On the pairs judged by ear the punch term chose against the ear of toms and snares: without
# it (and the bend counting twice as much) the loss sides with the ear on 73.5% of 189 tom
# pairs, not 69.3%, and snares refitted without it won 30 to 21. Kicks without it lost 17 to 26
UNPUNCHED_CATEGORIES = {'tom', 'sd'}     # toms, hand drums and snares
# Windows of the punch term (ms after the onset): finer at the strike, where it is heard
PUNCH_WINDOWS = ((0, 3), (3, 10), (10, 25), (25, 50), (50, 100), (100, 200))
STRIKE_WEIGHT = 1.0    # score per semitone of strike pitch difference
STRIKE_GRID = np.arange(1.0, 50.0)   # ms after the onset where the strike pitch is compared
STRIKE_LP = scipy.signal.butter(4, 1500.0, 'low', fs=SR, output='sos')
STRIKE_STRAY_CATEGORIES = {'bd'}   # read without single strays (strike_jitter)
STRIKE_JITTER = 0.1    # octaves: a sample whose half cycles stray more from their neighbours
                       # (noise, claps, hats) has no strike pitch
# A plain tom bends down 3-7 semitones over its first 300 ms; fitted on the strike and the
# fine spectra alone, the sweep turned into a click (50-95 st in 20-40 ms) and the pitch
# held after it. Its bend put back by hand won 13 of 15 by ear (11 of them golden fits)
BEND_CATEGORIES = {'tom'}          # plain toms: hand drums (tom and percussion) hold a note
BEND_WEIGHT = 4.0      # score per semitone of difference in the bend
BEND_MS = np.array([40.0, 60.0, 80.0, 120.0, 160.0, 220.0, 300.0])  # where it is compared
BEND_FFT = 2048
BEND_SPAN = 1.6        # the track follows the loudest peak within this ratio of the body's pitch
BEND_QUIET = 1e-5      # a window this far under the whole sound's energy has no pitch
BEND_AMOUNTS = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)     # semitones tried by bend_start
BEND_RATES = np.geomspace(60.0, 2000.0, 10)             # ms tried by bend_start


def _octave_groups() -> np.ndarray:
    """(mel bands, octaves) matrix summing the 2048-point mel bands into the octaves from
    125 Hz to 16 kHz, by band centre."""
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    n_mels = RESOLUTIONS[0][3].shape[1]
    centres = hz(np.linspace(mel(30.0), mel(SR / 2.0), n_mels + 2))[1:-1]
    octave = np.floor(np.log2(centres / 125.0)).astype(int)
    groups = np.zeros((n_mels, 7))
    for i, o in enumerate(octave):
        if 0 <= o < 7:
            groups[i, o] = 1.0
    return groups


OCTAVES = _octave_groups()

TONAL_WEIGHT = 5.0     # score per unit of difference in the share of high energy in partials


def spectra(x: np.ndarray) -> tuple:
    """(mel spectrograms, the fine low spectrum and the frame energy envelope; the fine
    spectrum from 300 Hz to 16 kHz summed over the sound)."""
    out = [stft_power(x, n_fft, hop, win) @ fb for n_fft, hop, win, fb in RESOLUTIONS]
    fine = stft_power(x, FINE_FFT, FINE_HOP, FINE_WIN)
    out.append(fine[:, FINE_BINS])
    y = np.concatenate([np.zeros(ENV_WIN // 2, np.float32), x.astype(np.float32),
                        np.zeros(ENV_WIN, np.float32)])
    out.append(np.mean(np.lib.stride_tricks.sliding_window_view(y, ENV_WIN)[::ENV_HOP] ** 2,
                       axis=1)[:, None])
    return out, fine[:, SUM_BINS].sum(axis=0)


def tonality(summed: np.ndarray) -> float:
    """Share of the energy above 2 kHz of a summed spectrum (spectra()) in partials: bins
    TONAL_DB above the running median. Near 0 for noise, whose summed spectrum is smooth."""
    high = summed[HIGH_IN_SUM]
    db = 10.0 * np.log10(high + high.max() * 1e-12 + 1e-30)
    peaks = db - scipy.ndimage.median_filter(db, size=TONAL_SPAN, mode='nearest') > TONAL_DB
    return float(high[peaks].sum() / max(high.sum(), 1e-30))


def density(x: np.ndarray) -> np.ndarray:
    """RMS level in dB re the peak of x over each of PUNCH_WINDOWS; NaN for a window past
    the end of x. Two sounds of the same spectrum can differ here: the punch of a kick is a
    body as loud as its strike, which a level set by the peak makes heard."""
    x = x / max(float(np.abs(x).max()), 1e-30)
    out = np.full(len(PUNCH_WINDOWS), np.nan)
    for i, (a, b) in enumerate(PUNCH_WINDOWS):
        a, b = int(a * SR / 1000), int(b * SR / 1000)
        if b <= len(x):
            out[i] = 10.0 * np.log10(np.mean(x[a:b] ** 2) + 1e-12)
    return out


def _half_cycles(x: np.ndarray) -> tuple:
    """(centre times in ms, pitches in log2 Hz) of the half cycles of the low-passed sound
    over its first 60 ms."""
    s = scipy.signal.sosfilt(STRIKE_LP, x[:int(0.06 * SR)])
    peak = float(np.abs(s).max()) if len(s) else 0.0
    if peak <= 0.0:
        return np.zeros(0), np.zeros(0)
    on = int(np.argmax(np.abs(s) > 0.05 * peak))
    z = on + np.where(np.diff(np.signbit(s[on:])))[0]
    z = z[np.r_[True, np.diff(z) > 8]] if len(z) else z
    if len(z) < 2:
        return np.zeros(0), np.zeros(0)
    return (z[1:] + z[:-1]) / 2.0 / SR * 1000.0, np.log2(SR / (2.0 * np.diff(z)))


def strike_track(x: np.ndarray):
    """Pitch (log2 Hz) of the half cycles of the low-passed sound on STRIKE_GRID (NaN where
    it has none; single strays smoothed out), or None with fewer than 3 half cycles. The
    fine spectra are 186 ms long: they hear where a pitch sweep ends, not where it starts."""
    t, f = _half_cycles(x)
    if len(f) < 3:
        return None
    return np.interp(STRIKE_GRID, t, scipy.ndimage.median_filter(f, 3, mode='nearest'),
                     left=np.nan, right=np.nan)


def punch_weight(cats) -> float:
    return 0.0 if set(cats) & UNPUNCHED_CATEGORIES else PUNCH_WEIGHT


def bends(cats) -> bool:
    cats = set(cats)
    return bool(cats & BEND_CATEGORIES) and 'perc' not in cats


_BEND_WIN = np.hanning(BEND_FFT)
_BEND_HZ = np.fft.rfftfreq(1 << 15, 1.0 / SR)


def _peak_hz(y: np.ndarray, lo: float, hi: float, inside: bool = False) -> float:
    """Frequency of the loudest bin of y from lo to hi; with inside, NaN when that bin is an
    edge of the range (the loudest peak lies outside it: no pitch there)."""
    p = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 15)) ** 2
    sel = np.nonzero((_BEND_HZ >= lo) & (_BEND_HZ <= hi))[0]
    k = int(np.argmax(p[sel]))
    if inside and k in (0, len(sel) - 1):
        return math.nan
    return float(_BEND_HZ[sel[k]])


def _bend_track(x: np.ndarray, f0: float) -> np.ndarray:
    """log2 Hz of the loudest peak near f0 in a BEND_FFT window centred on each of BEND_MS
    (NaN where the window is past the sound or too quiet, or where the body has died and
    the loudest peak near f0 is the edge of the search: a rumble under it, not its pitch)."""
    total = float(np.sum(x ** 2))
    out = np.full(len(BEND_MS), np.nan)
    for i, ms in enumerate(BEND_MS):
        c = int(ms / 1000.0 * SR)
        y = x[max(c - BEND_FFT // 2, 0):c + BEND_FFT // 2]
        if len(y) == BEND_FFT and np.sum(y ** 2) >= total * BEND_QUIET:
            out[i] = math.log2(_peak_hz(y, f0 / BEND_SPAN, f0 * BEND_SPAN, inside=True))
    return out


def bend_of(x: np.ndarray):
    """(body pitch Hz, track) of a tom: its loudest pitch 30 Hz-1.5 kHz at 40 ms, and its
    pitch over BEND_MS around it; None when the sound is too short to have one."""
    c = int(0.04 * SR)
    if len(x) < c + BEND_FFT:
        return None
    f0 = _peak_hz(x[c:c + 2 * BEND_FFT], 30.0, 1500.0)
    track = _bend_track(x, f0)
    return (f0, track) if np.isfinite(track).sum() >= 4 else None


def strike_jitter(x: np.ndarray, strays: bool = True) -> float:
    """Median distance (octaves) of each half cycle's pitch from its neighbours' mean: small
    for a held or swept pitch, large for noise; without strays, single strays smoothed out
    first (as strike_track does)."""
    f = _half_cycles(x)[1]
    if not strays and len(f) >= 3:
        f = scipy.ndimage.median_filter(f, 3, mode='nearest')
    return float(np.median(np.abs(f[1:-1] - (f[:-2] + f[2:]) / 2.0))) if len(f) >= 6 else math.inf


def _cdf(p: np.ndarray) -> np.ndarray:
    """Per-frame cumulative distribution of a (frames, bins) power spectrum."""
    c = np.cumsum(p, axis=1)
    return c / np.maximum(c[:, -1:], 1e-30)


class Target:
    """A trimmed sample and its spectra; scores renders against it."""

    def __init__(self, x: np.ndarray, ended: bool = True):
        self.x = x
        # Past its end a sample is silence, whether it fades out or was cut short (as many
        # ROM samples are), so a patch ringing on after it is penalised. ``ended`` is False
        # when --max-seconds cut the sample: it goes on, and is compared only up to the cut.
        self.n = len(x) + (max(len(x) // 2, int(TAIL_SECONDS * SR)) if ended else 0)
        # A noise fading in past the sample's end swells unheard by the score, after it: two
        # TR-808 congas came back from -75 dB to -31 dB a second after their 0.15 s ("too long").
        # Refitted with the noise at its peak by the end, such fits won 9 by ear and lost 1
        self.noise_attack_max = len(x) / SR * 1000.0 if ended else math.inf
        padded = np.concatenate([x, np.zeros(self.n - len(x))])
        self.energy = float(np.sum(padded ** 2))
        self.specs, summed = spectra(padded)
        self.summed = summed
        high = summed[HIGH_IN_SUM]
        self.floors = [s.max() * 10.0 ** (-FLOOR_DB / 10.0) for s in self.specs]
        self.logs = [10.0 * np.log10(s + fl) for s, fl in zip(self.specs, self.floors)]
        self.refs = [lg.max() - FLOOR_DB for lg in self.logs]
        self.wsums = [max(float(np.sum(np.clip((lg - r) / FLOOR_DB, 0.0, 1.0))), 1e-9)
                      for lg, r in zip(self.logs, self.refs)]
        self.mags = [np.sqrt(s) for s in self.specs[:len(RESOLUTIONS)]]
        self.mag_norms = [float(np.linalg.norm(m)) for m in self.mags]
        fine = self.specs[len(RESOLUTIONS)]
        self.fine_cdf = _cdf(fine)
        self.fine_energy = fine.sum(axis=1)
        full = stft_power(padded, FINE_FFT, FINE_HOP, FINE_WIN)
        self.low_share = float(fine.sum() / max(full.sum(), 1e-30))
        self.high_share = float(high.sum() / max(full.sum(), 1e-30))
        self.high_floor = high.max() * 10.0 ** (-FLOOR_DB / 10.0)
        self.high_log = 10.0 * np.log10(high + self.high_floor)
        self.high_ref = self.high_log.max() - FLOOR_DB
        self.tonality = tonality(summed)
        self.octaves, self.octave_floor = self._octave_db(self.specs[0])
        # The noise floor of the recording in each octave: its quietest level over the frames
        # inside the sample (the windows of the first two and of the last ones reach into
        # the padding), and no lower than NOISE_RANGE under its loudest band. The balance
        # does not go under it, so the hiss of a quiet tail is not copied into the patch
        n_fft, hop = RESOLUTIONS[0][0], RESOLUTIONS[0][1]
        inside = self.octaves[2:max((len(x) - n_fft // 2) // hop + 1, 3)]
        self.octave_noise = np.maximum((inside if len(inside) else self.octaves).min(axis=0) + NOISE_MARGIN,
                                       self.octaves.max() - NOISE_RANGE)
        self.balance = self._balance(self.octaves)
        self.density = density(x)
        self.punch_windows = np.isfinite(self.density)
        # The strike pitch of a pitched drum (a smooth sweep of its half cycles): held or
        # swept, high or low, it is how big the drum sounds
        pitched = strike_jitter(x) < STRIKE_JITTER and self.low_share > 0.5
        self.strike = strike_track(x) if pitched else None
        self.metal_freqs = ()
        self.partial_bins = None
        self.bp_q_max = NOISE_BP_Q_MAX     # fit_one frees it for toms
        self.dist_max = 1.0                # fit_one caps it on toms
        self.osc2 = False                  # fit_one adds oscillator 2 to a snare that has two tones
        self.osc_max = math.inf            # fit_one bounds the oscillator on a two-square cowbell
        self.split = False                 # fit_one searches the metal split on a cowbell
        self.bend = None                   # fit_one gives a plain tom its (pitch, bend track)
        self.punch_weight = PUNCH_WEIGHT   # and a tom or a snare none (punch_weight)

    def use_metal(self, freqs: tuple):
        """Fit with the metal section on these oscillator frequencies: the render has the
        sample's partials at the same frequencies, so their levels are compared one by one
        (they carry the shape of the sample's filters)."""
        self.metal_freqs = tuple(freqs)
        if not freqs:
            self.partial_bins = None
            return
        db = 10.0 * np.log10(self.summed + self.summed.max() * 1e-12)
        peaks, _ = scipy.signal.find_peaks(
            db - scipy.ndimage.median_filter(db, TONAL_SPAN, mode='nearest'), height=TONAL_DB, distance=3)
        peaks = peaks[(peaks > 0) & (peaks < len(db) - 1)]
        self.partial_floor = self.summed.max() * 10.0 ** (-FLOOR_DB / 10.0)
        self.partial_db = 10.0 * np.log10(self.summed[peaks] + self.partial_floor)
        self.partial_w = np.clip((self.partial_db - self.partial_db.max() + FLOOR_DB) / FLOOR_DB, 0.0, 1.0)
        self.partial_bins = peaks

    def _octave_db(self, mel: np.ndarray, floor=None):
        """(frames, 7) octave band levels in dB, floored 120 dB under the loudest (the
        target's), and that floor."""
        bands = mel @ OCTAVES
        if floor is None:
            floor = bands.max() * 1e-12 + 1e-30
        return 10.0 * np.log10(bands + floor), floor

    def _balance(self, octaves: np.ndarray) -> np.ndarray:
        """Each frame's octaves against its loudest one, down to BALANCE_RANGE under it, and no
        lower than the sample's noise floor."""
        o = np.maximum(octaves, self.octave_noise)
        return np.maximum(o - o.max(axis=1, keepdims=True), -BALANCE_RANGE)

    def loss(self, y: np.ndarray, parts: bool = False):
        """Score of render y; with parts, (spectra dB, magnitude, pitch, high dB, tonality,
        octave balance, partials, punch, strike, bend) before weighting."""
        e = float(np.sum(y ** 2))
        if not math.isfinite(e) or e < 1e-20:
            return (1e3,) * 10 if parts else 1e3
        specs, summed = spectra(y * math.sqrt(self.energy / e))
        high = summed[HIGH_IN_SUM]
        log_err = 0.0
        for s, fl, lt, ref, ws in zip(specs, self.floors, self.logs, self.refs, self.wsums):
            ls = 10.0 * np.log10(s + fl)
            w = np.clip((np.maximum(lt, ls) - ref) / FLOOR_DB, 0.0, 1.0)
            log_err += float(np.sum(w * np.abs(ls - lt))) / ws
        log_err /= len(specs)
        mag_err = np.mean([float(np.linalg.norm(np.sqrt(s) - m)) / max(nm, 1e-30)
                           for s, m, nm in zip(specs, self.mags, self.mag_norms)])
        fine = specs[len(RESOLUTIONS)]
        frame_w = self.fine_energy + fine.sum(axis=1)
        dist = np.sum(np.abs(_cdf(fine) - self.fine_cdf)[:, :-1] * FINE_STEP_OCT, axis=1)
        pitch_err = float(np.sum(dist * frame_w) / max(frame_w.sum(), 1e-30)) * self.low_share
        hl = 10.0 * np.log10(high + self.high_floor)
        w = np.clip((np.maximum(self.high_log, hl) - self.high_ref) / FLOOR_DB, 0.0, 1.0)
        high_err = float(np.sum(w * np.abs(hl - self.high_log)) / max(w.sum(), 1e-9)) * self.high_share
        tonal_err = abs(tonality(summed) - self.tonality) * self.high_share
        # Octave balance: every octave counts the same however quiet it is next to the
        # loudest one, so a body 25 dB under the sizzle of a cymbal is not cut away;
        # frames weighted by loudness from 50 dB under the peak, as above
        octaves, _ = self._octave_db(specs[0], self.octave_floor)
        level = np.maximum(self.octaves, octaves).max(axis=1)
        w = np.clip((level - (self.octaves.max() - FLOOR_DB)) / FLOOR_DB, 0.0, 1.0)
        # each frame's balance (_balance): a quiet band in the tail counts as much as at
        # the strike, down to the sample's noise floor
        diff = self._balance(octaves) - self.balance
        balance_err = float(np.sum(w * np.abs(diff).mean(axis=1)) / max(w.sum(), 1e-9))
        partial_err = 0.0
        if self.partial_bins is not None:
            b = self.partial_bins
            got = np.maximum(np.maximum(summed[b - 1], summed[b]), summed[b + 1])
            partial_err = float(np.sum(self.partial_w * np.abs(10.0 * np.log10(got + self.partial_floor)
                                                                - self.partial_db)) / self.partial_w.sum())
        d = self.punch_windows
        punch_err = float(np.mean(np.abs(density(y)[d] - self.density[d]))) if d.any() else 0.0
        strike_err = self._strike_err(y) if self.strike is not None else 0.0
        bend_err = self.bend_err(y) if self.bend is not None else 0.0
        if parts:
            return (log_err, mag_err, pitch_err, high_err, tonal_err, balance_err, partial_err, punch_err,
                    strike_err, bend_err)
        return (log_err + MAG_WEIGHT * mag_err + PITCH_WEIGHT * pitch_err
                + HIGH_WEIGHT * high_err + TONAL_WEIGHT * tonal_err + BALANCE_WEIGHT * balance_err
                + PARTIAL_WEIGHT * partial_err + self.punch_weight * punch_err + STRIKE_WEIGHT * strike_err
                + BEND_WEIGHT * bend_err)

    def bend_err(self, y: np.ndarray) -> float:
        """Mean semitones between the bend tracks; a window where the sample has a pitch and
        the render none (it died away) is a full miss."""
        f0, want = self.bend
        got = _bend_track(y, f0)
        m = np.isfinite(want)
        err = np.where(np.isfinite(got[m]), np.abs(got[m] - want[m]) * 12.0, 12.0)
        return float(np.mean(np.minimum(err, 12.0)))

    def _strike_err(self, y: np.ndarray) -> float:
        """Semitones between the strike pitches, the first milliseconds counting most."""
        got = strike_track(y)
        if got is None:
            return 12.0
        # where the sample strikes and the render has no pitch yet (a slow attack), a full miss
        m = np.isfinite(self.strike)
        err = np.where(np.isfinite(got[m]), np.abs(got[m] - self.strike[m]) * 12.0, 12.0)
        w = 1.0 / (STRIKE_GRID[m] + 5.0)
        return float(np.sum(w * np.minimum(err, 12.0)) / np.sum(w)) if m.any() else 12.0

    def score(self, p: VoiceParams) -> float:
        return self.loss(render(self.bounded(p), self.n))

    def bounded(self, p: VoiceParams) -> VoiceParams:
        """p with its noise at its peak by the sample's end."""
        if p.noise_attack_ms <= self.noise_attack_max:
            return p
        return dataclasses.replace(p, noise_attack_ms=self.noise_attack_max)


# --------------------------------------------------------------------------- starts
def categories_for(path: pathlib.Path, root: pathlib.Path) -> list:
    """The categories of a sample, from its file name without the words of its folders'
    names, else from its folders: a machine called Sequential TOM, whose samples are named
    'CC TOM Crash 01', does not make its cymbals toms."""
    parts = [p.lower().replace('_', ' ') for p in path.relative_to(root).with_suffix('').parts]
    folders = ' '.join(parts[:-1])
    name = ' '.join(w for w in parts[-1].split() if w not in folders.split()) or parts[-1]
    for text in (name, folders):
        for key, cats in CATEGORIES:
            if key in text.split() or (len(key) > 3 and key in text):
                return cats
    return []


def load_library(library: pathlib.Path, cats: list, size: int, seed: int) -> list:
    """Up to `size` random patches of the categories, as VoiceParams."""
    if not library.is_dir():
        return []
    dirs = [library / c for c in cats] if cats else [d for d in library.iterdir() if d.is_dir()]
    files = [e.path for d in dirs if d.is_dir() for e in os.scandir(d) if e.name.endswith('.mtdrum')]
    random.Random(seed).shuffle(files)
    parser, out = DrumPatchParser(), []
    for f in files[:size]:
        try:
            out.append(neutral(params_from_patch(parser.parse_file(f))))
        except Exception:
            continue
    return out


def analyse(x: np.ndarray) -> dict:
    """Partials (Hz, loudest first), decay time to -60 dB (ms) and spectral centroid (Hz)."""
    seg = x[:max(int(0.3 * SR), 2048)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 16))
    hz = np.fft.rfftfreq(1 << 16, 1.0 / SR)
    db = 20.0 * np.log10(spec / spec.max() + 1e-9)
    band = (hz >= 30.0) & (hz <= 5000.0)
    peaks, props = scipy.signal.find_peaks(np.where(band, db, -200.0), height=-30.0,
                                           prominence=12.0, distance=int(20.0 / hz[1]))
    partials = [float(hz[i]) for i in peaks[np.argsort(-props['peak_heights'])][:3]]

    hop = int(0.005 * SR)
    frames = np.lib.stride_tricks.sliding_window_view(np.concatenate([x, np.zeros(hop)]), hop)[::hop]
    env = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    top = int(np.argmax(env))
    below = np.where(env[top:] < env[top] - 30.0)[0]
    t30 = (below[0] if len(below) else len(env) - top) * hop / SR
    power = spec ** 2
    centroid = float(np.sum(hz * power) / np.sum(power))
    return {'partials': partials, 'decay_ms': min(max(t30 * 2000.0, 10.0), 10000.0),
            'centroid': min(max(centroid, 100.0), 16000.0)}


def seed_starts(x: np.ndarray) -> list:
    """Patches built on the partials, decay and brightness found in the sample."""
    a = analyse(x)
    dcy, centroid, partials = a['decay_ms'], a['centroid'], a['partials']
    base = dict(osc_attack_ms=0.0, osc_decay_ms=dcy, mod_mode=MOD_DECAY, mod_rate=30.0,
                mod_amount=2.0, noise_env=NENV_EXP, noise_attack_ms=0.0,
                noise_decay_ms=dcy * 0.5, distortion=0.0, eq_freq=1000.0, eq_gain_db=0.0)
    out = []
    for i, f0 in enumerate(partials):
        other = partials[1] if i == 0 and len(partials) > 1 else (partials[0] if i else centroid)
        for wave in (WAVE_SINE, WAVE_TRI, WAVE_SAW):
            # second partial on narrow band-pass noise, or a bright noise click
            out.append(VoiceParams(**base, wave=wave, osc_freq=f0, noise_filter=FILT_BP,
                                   noise_freq=other, noise_q=15.0, osc_mix=0.6))
            out.append(VoiceParams(**base, wave=wave, osc_freq=f0, noise_filter=FILT_HP,
                                   noise_freq=centroid, noise_q=0.7, osc_mix=0.85))
    for filt, f, q in ((FILT_BP, centroid, 1.0), (FILT_HP, centroid * 0.5, 0.7),
                       (FILT_LP, centroid * 2.0, 0.7)):
        out.append(VoiceParams(**{**base, 'noise_decay_ms': dcy}, wave=WAVE_SINE,
                               osc_freq=partials[0] if partials else 200.0,
                               noise_filter=filt, noise_freq=min(f, 20000.0), noise_q=q, osc_mix=0.1))
    return out


OSC2_ENERGY_DB = -20.0      # a second tone carries at least this much of the first one's energy ...
OSC2_APART = 0.25           # ... lies at least this many octaves from it (nearer, they beat) ...
OSC2_TOP_HZ = 2000.0        # ... and under this: higher, a peak of a snare's first 50 ms is its noise's
T60 = math.log(1000.0)      # time constants of an exponential to -60 dB, as the engine's decays are set


def second_tone(x: np.ndarray, apart: float = OSC2_APART, min_balance: float = OSC2_MIN_BALANCE,
                whole: bool = True):
    """Oscillators 1 and 2 of a hit that rings at two pitches: its two strongest
    tones (fit_partials: those of its first 50 ms and its real tones, by energy) under
    OSC2_TOP_HZ and within oscillator 2's ratios, the longer one on oscillator 1.
    {'osc_freq', 'osc_decay_ms', 'osc2_ratio', 'osc2_balance', 'osc2_decay_ms'}, decays
    to -60 dB and the balance setting the two levels at the hit; None for a hit of one tone,
    or whose upper tone is under min_balance (tones nearer than apart octaves are one; with
    whole False, a tone a whole number of times the other's pitch is its harmonic)."""
    rows = np.concatenate([fit_partials.short_tones(x), fit_partials.real_tones(x)])
    rows = rows[rows[:, 0] < OSC2_TOP_HZ]
    if len(rows) < 2:
        return None
    energy = rows[:, 1] ** 2 * rows[:, 2]
    a = int(np.argmax(energy))
    lo, hi = OSC2_CONTINUOUS[1][1:3]
    ratio = rows[:, 0] / rows[a, 0]
    near = (ratio >= lo) & (ratio <= hi) & (np.abs(np.log2(ratio)) > apart)
    if not whole:
        r = np.maximum(ratio, 1.0 / ratio)
        near &= ~((r > 1.5) & (np.abs(r - np.round(r)) < WHOLE_TOL * r))
    if not near.any():
        return None
    b = int(np.argmax(np.where(near, energy, -1.0)))
    if 10.0 * math.log10(energy[b] / energy[a]) < OSC2_ENERGY_DB:
        return None
    (fa, la, da), (fb, lb, db) = _two_tones(x, rows[a], rows[b])
    if db > da:
        (fa, la, da), (fb, lb, db) = (fb, lb, db), (fa, la, da)
    ms = lambda decay: min(max(decay * T60 * 1000.0, 10.0), 10000.0)
    louder = lb / max(la, 1e-12)
    balance = louder / 2.0 if louder <= 1.0 else 1.0 - 0.5 / louder
    if balance < min_balance:
        return None
    return {'osc_freq': float(fa), 'osc_decay_ms': ms(da), 'osc2_ratio': float(fb / fa),
            'osc2_balance': float(balance), 'osc2_decay_ms': ms(db)}


# A cowbell rings at two pitches not related by a whole number: about 540 and 800 Hz on the
# TR-808 and CR-8000, 545 and 633 Hz on the TR-707, 581 and 678 Hz on the TR-626, 432 and
# 479 Hz on the RZ-1. On these machines (but the TR-808) its fit is the metal section with
# one square on each pitch, the four others silent, and the oscillator under the upper
# pitch's octave: it won by ear over the six squares of the bank, which double the two
# notes, and over oscillator 2 on them (none of 19). The TR-808's and TR-505's held.
COWBELL_CATEGORIES = {'cowbell'}
COWBELL_SQUARE_MACHINES = {'roland tr-707', 'roland cr-8000', 'roland tr-626', 'casio rz-1', 'roland cr-78'}
COWBELL_APART = 0.12        # octaves: the TR-707 and TR-626 pairs are 0.21-0.23 apart
COWBELL_OSC_SPAN = 2.0      # the main oscillator stays under this many times the upper pitch
WHOLE_TOL = 0.02            # a tone this near a whole number of times another is its harmonic


NOTE_DROP_DB = 20.0     # a note's decay is measured to this drop under its peak ...
NOTE_HOP = 0.005        # ... on its level in 30 ms windows this far apart


def note_decays(x: np.ndarray, f1: float, f2: float) -> tuple:
    """(ms, ms): the time each of two notes takes to fall 60 dB from its peak in the sample,
    from the time it takes to fall NOTE_DROP_DB (10 ms to 10 s)."""
    n, h = int(0.03 * SR), int(NOTE_HOP * SR)
    w = np.hanning(n) * np.exp(-2j * np.pi * np.outer((f1, f2), np.arange(n) / SR))
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, n)), n)[::h]
    db = 20.0 * np.log10(np.abs(frames @ w.T) + 1e-9)
    out = []
    for d in db.T:
        k = int(np.argmax(d))
        below = np.flatnonzero(d[k:] < d[k] - NOTE_DROP_DB)
        t = (below[0] if len(below) else len(d) - k) * NOTE_HOP * 1000.0
        out.append(min(max(t * 60.0 / NOTE_DROP_DB, 10.0), 10000.0))
    return tuple(out)


def cowbell_pitches(x: np.ndarray, banks=()):
    """(lower Hz, upper Hz) of a cowbell's two pitches: the notes of its metal bank when
    it has two, else its two strongest tones; None when neither shows two."""
    notes = []
    for f in sorted(metal_fundamentals(x, banks)):
        # a note an octave or a twelfth over another is its harmonic, not a note of its own
        if not any(abs(f - k * g) < 0.01 * f for g in notes for k in (1, 2, 3)):
            notes.append(f)
    if len(notes) == 2:
        return notes[0], notes[1]
    tones = second_tone(x, COWBELL_APART, 0.0, whole=False)
    if tones is None:
        return None
    f1, f2 = tones['osc_freq'], tones['osc_freq'] * tones['osc2_ratio']
    return min(f1, f2), max(f1, f2)


OSC2_FIT_S = 0.15           # the two tones are fitted to this much of the hit ...
OSC2_DRIFT = 0.03           # ... each within this share of the frequency found ...
OSC2_DECAY_SPREAD = 2.0     # ... and this factor of the decay found (shorter, a tone takes the click)


def _two_tones(x: np.ndarray, row_a, row_b) -> tuple:
    """((Hz, level at the hit, decay s), ...) of two decaying sines fitted together to the
    hit's waveform, from the tones found (fit_partials rows), their levels and phases
    solved for each frequency and decay. Read off each tone's own envelope instead, the
    low-pass that parts them smears a fast decay and lets the other tone beat in it."""
    y = x[:int(OSC2_FIT_S * SR)]
    t = np.arange(len(y)) / SR

    def basis(q):
        cols = []
        for f, decay in zip(q[:2], q[2:]):
            e = np.exp(-t / decay)
            cols += [e * np.sin(2 * np.pi * f * t), e * np.cos(2 * np.pi * f * t)]
        return np.stack(cols, axis=1)

    def residual(q):
        b = basis(q)
        return y - b @ np.linalg.lstsq(b, y, rcond=None)[0]

    freqs, decays = np.array([row_a[0], row_b[0]]), np.clip([row_a[2], row_b[2]], 0.002, 1.0)
    q = scipy.optimize.least_squares(
        residual, np.concatenate([freqs, decays]),
        bounds=(np.concatenate([freqs * (1 - OSC2_DRIFT), decays / OSC2_DECAY_SPREAD]),
                np.concatenate([freqs * (1 + OSC2_DRIFT), decays * OSC2_DECAY_SPREAD]))).x
    c = np.linalg.lstsq(basis(q), y, rcond=None)[0]
    return tuple((float(q[i]), float(math.hypot(c[2 * i], c[2 * i + 1])), float(q[2 + i])) for i in (0, 1))


def _partials(x: np.ndarray) -> tuple:
    """(Hz, relative power, frequency resolution in Hz) of the steady partials from 400 Hz
    to 16 kHz in the first 1.5 s (at least 2048 samples)."""
    seg = x[int(0.005 * SR):int(1.5 * SR)]
    n = min(65536, len(seg))
    if n < 2048:
        return np.zeros(0), np.zeros(0), 0.0
    hz, pw = scipy.signal.welch(seg, SR, nperseg=n, noverlap=n // 2, nfft=2 * 65536)
    db = 10.0 * np.log10(pw + pw.max() * 1e-14 + 1e-30)
    peaks, _ = scipy.signal.find_peaks(db - scipy.ndimage.median_filter(db, 801, mode='nearest'),
                                       height=10.0, distance=8)
    peaks = peaks[(hz[peaks] > 400.0) & (hz[peaks] < 16000.0) & (peaks > 0) & (peaks < len(db) - 1)]
    if not len(peaks):
        return np.zeros(0), np.zeros(0), SR / n
    a, b, c = db[peaks - 1], db[peaks], db[peaks + 1]
    shift = 0.5 * (a - c) / np.where(a - 2 * b + c == 0, -1e-9, a - 2 * b + c)
    return hz[peaks] + shift * hz[1], pw[peaks] / pw[peaks].max(), SR / n


EVEN_WEIGHT = 0.5       # a square of 49 % duty has weak even harmonics too


def _odd_matches(freqs: np.ndarray, tol: np.ndarray, f0: float) -> tuple:
    """(mask of the partials a harmonic of f0 explains, their harmonic numbers)."""
    k = np.round(freqs / f0)
    return (k >= 1) & (np.abs(freqs - k * f0) < tol), k


def _bank_share(freqs: np.ndarray, power: np.ndarray, tol: np.ndarray, bank) -> float:
    """Share of the partial power the odd harmonics of a bank explain, beyond chance."""
    hit = np.zeros(len(freqs), bool)
    for f0 in bank:
        hit |= _odd_matches(freqs, tol, f0)[0]
    chance = power @ np.minimum(sum(2.0 * tol / f0 for f0 in bank), 1.0)
    return float((power[hit].sum() - chance) / power.sum())


def metal_fundamentals(x: np.ndarray, banks=()) -> tuple:
    """The six square-wave fundamentals (Hz, ascending) whose odd harmonics explain the
    steady partials above 2 kHz of a metallic sample, or () for any other sample.

    Greedy: the fundamental from 100 Hz to 2 kHz explaining the most partial power (its
    even harmonics at half weight) beyond what its comb would catch by chance (a share
    tolerance / f0 of every partial per harmonic parity), its partials removed, six times. A fundamental whose matches mostly sit on multiples of 3
    (or 5) of its harmonics is the third (fifth) harmonic of the real one, kept instead.
    A sample too short to resolve its partials finely takes the best of ``banks``, the
    fundamentals found in other samples of the same machine (they share one bank)."""
    if tonality(spectra(x)[1]) < 0.3:
        return ()
    freqs, power, resolution = _partials(x)
    if len(freqs) < 12:
        return ()
    tol = 2.0 + 3e-4 * freqs + 0.5 * resolution
    found = []
    if resolution <= BANK_RESOLUTION:
        grid = np.arange(100.0, 2000.0, 0.05)
        left = np.ones(len(freqs), bool)
        for _ in range(6):
            k = np.round(freqs[None, :] / grid[:, None])
            hit = (k >= 1) & (np.abs(freqs - k * grid[:, None]) < tol) & left
            weight = np.where(k % 2 == 1, 1.0, EVEN_WEIGHT)
            chance = (power * left) @ np.minimum((1.0 + EVEN_WEIGHT) * tol[:, None] / grid[None, :], 1.0)
            gain = (hit * weight) @ power - chance
            if found and gain.max() < BANK_PICK_SHARE * power.sum():
                break       # the rest are leftovers of the notes found (near-copies would beat)
            f0 = float(grid[np.argmax(gain)])
            ok, k = _odd_matches(freqs, tol, f0)
            ok &= left
            for m in (3, 5):
                if power[ok & (k % m == 0)].sum() > 0.7 * power[ok].sum():
                    f0 *= m
                    ok, k = _odd_matches(freqs, tol, f0)
                    ok &= left
            f0 = float(np.sum(k[ok] * freqs[ok]) / max(np.sum(k[ok] ** 2), 1e-9)) if ok.any() else f0
            found.append(min(max(f0, 20.0), 2000.0))
            left &= ~ok
        # fewer real notes than squares (a cowbell's two): the squares double them exactly
        found = [found[i % len(found)] for i in range(6)] if found else found
    if found:
        # a greedy pick can be a submultiple of the real fundamental (2.5 x 114.7 Hz = 286.8 Hz):
        # keep any multiple or submultiple that explains the partials better as a whole bank
        share = _bank_share(freqs, power, tol, found)
        for i in range(len(found)):
            for m in (2.0, 2.5, 3.0, 4.0, 5.0, 0.5, 0.4, 1.0 / 3.0):
                trial = found[:i] + [found[i] * m] + found[i + 1:]
                if 100.0 <= trial[i] <= 2000.0 and _bank_share(freqs, power, tol, trial) > share + 0.01:
                    found, share = trial, _bank_share(freqs, power, tol, trial)
    # A bank found in this sample must explain half its partials beyond chance: a real
    # drum machine bank explains 0.75-0.85, while the modes of an acoustic cymbal leave
    # about 0.3 to a bank of low fundamentals. A bank of the folder, already found in a
    # long sample of the machine, only needs to explain a quarter of a short hit's - and is
    # only borrowed when the sample has none of its own: with its lower bar, a cymbal's bank
    # holding a cowbell's two notes beat the cowbell's own, and added four tones to it.
    own = tuple(sorted(found))
    if found and _bank_share(freqs, power, tol, own) >= OWN_BANK_SHARE:
        return own
    best = max(((_bank_share(freqs, power, tol, tuple(b)) - BORROWED_BANK_SHARE, tuple(b)) for b in banks),
               default=(-1.0, ()))
    # a bank of fewer notes (merged from two-note cowbells) doubles them for the six squares
    return tuple(sorted(best[1][i % len(best[1])] for i in range(6))) if best[0] >= 0.0 and best[1] else ()


def _shared(a, b) -> int:
    """How many frequencies of bank a are within 0.5 % of one of bank b."""
    return sum(any(abs(f - g) < 0.005 * f for g in b) for f in a)


def _consensus(banks: list) -> tuple:
    """The six frequencies found in the most banks of one machine (median of each)."""
    clusters = []
    for f in sorted(f for b in banks for f in b):
        if clusters and f - clusters[-1][-1] < 0.005 * f:
            clusters[-1].append(f)
        else:
            clusters.append([f])
    top = sorted(clusters, key=lambda c: -len(c))[:6]
    return tuple(sorted(float(np.median(c)) for c in top))


def metal_banks(paths, max_seconds: float) -> list:
    """The banks found in the samples long enough to resolve them, one per machine unit:
    the banks sharing four frequencies or more are merged into their consensus, which
    drops an oscillator a weak sample got wrong."""
    groups = []
    for path in paths:
        try:
            x = load_target(str(path), max_seconds)
        except Exception:
            continue
        if len(x) < BANK_SECONDS * SR:
            continue
        bank = metal_fundamentals(x)
        if not bank:
            continue
        group = next((g for g in groups if _shared(bank, _consensus(g)) >= 4), None)
        if group is None:
            groups.append([bank])
        else:
            group.append(bank)
    return [_consensus(g) for g in groups]


SQUARE_DUTY = 0.49      # of the metal oscillators (voice_kernel.METAL_DUTY)


def metal_response(x: np.ndarray, freqs: tuple) -> np.ndarray:
    """(points, 2) Hz and dB of the filters a metal sample went through: each partial of the
    first 0.4 s over the level its square wave gives that harmonic, |sin(pi k duty)| / k."""
    seg = x[int(0.005 * SR):int(0.4 * SR)]
    n = min(16384, len(seg))
    if n < 2048:
        return np.zeros((0, 2))
    hz, pw = scipy.signal.welch(seg, SR, nperseg=n, noverlap=n // 2, nfft=65536)
    db = 10.0 * np.log10(pw + pw.max() * 1e-14)
    peaks, _ = scipy.signal.find_peaks(db - scipy.ndimage.median_filter(db, 201, mode='nearest'),
                                       height=8.0, distance=3)
    points = []
    for i in peaks[(hz[peaks] > 150.0) & (hz[peaks] < 18000.0)]:
        f, best = hz[i], 0.0
        for f0 in freqs:
            k = round(f / f0)
            if k >= 1 and abs(f - k * f0) < 3.0 + 4e-4 * f + SR / n:
                best = max(best, abs(math.sin(math.pi * k * SQUARE_DUTY)) / k)
        if best > 0.02:
            points.append((f, db[i] - 20.0 * math.log10(best)))
    return np.array(points).reshape(-1, 2)


def _bands_db(theta, hz):
    """dB response of two band-passes (level ratio) in parallel, then a high-pass, at hz."""
    from pythonic.voice import _rbj
    f1, q1, f2, q2, ratio, fhp = np.exp(theta[:6])
    w = 2.0 * np.pi * hz / SR
    resp = lambda ba: scipy.signal.freqz(ba[0], ba[1], worN=w)[1]
    h = (resp(_rbj(f1 / SR, q1, 'bp')) + ratio * resp(_rbj(f2 / SR, q2, 'bp'))) \
        * resp(_rbj(fhp / SR, 0.70710678, 'hp'))
    return 20.0 * np.log10(np.abs(h) + 1e-9) + theta[6]


def metal_filter(x: np.ndarray, freqs: tuple):
    """(band 1 freq, Q, band 2 freq, Q, band 2 / band 1 level, high-pass freq) whose response
    matches metal_response(), or None: a least-squares fit in dB from a few starts."""
    import scipy.optimize
    points = metal_response(x, freqs)
    if len(points) < 20:
        return None
    hz, db = points[:, 0], points[:, 1]
    # the loudest partials carry the shape: weigh each by its level, down to 40 dB under the top
    weight = np.clip((db - db.max() + 40.0) / 40.0, 0.05, 1.0)
    peak = float(hz[np.argmax(db)])
    lo = np.log([500.0, 0.5, 500.0, 0.5, 1e-3, 20.0])
    hi = np.log([16000.0, 20.0, 16000.0, 20.0, 10.0, 16000.0])
    best = None
    for f2, q1, q2, ratio, fhp in ((peak * 1.6, 3.0, 0.7, 0.3, 2000.0), (peak / 2.0, 3.0, 1.0, 0.3, 1000.0),
                                   (peak * 1.3, 1.5, 1.5, 1.0, 3000.0), (peak / 1.5, 2.0, 2.0, 0.5, 500.0)):
        theta0 = np.r_[np.clip(np.log([peak, q1, min(f2, 15000.0), q2, ratio, fhp]), lo, hi), 0.0]
        theta0[6] = float(np.median(db - _bands_db(theta0, hz)))
        fit = scipy.optimize.least_squares(
            lambda t: weight * (_bands_db(t, hz) - db), theta0,
            bounds=(np.r_[lo, -np.inf], np.r_[hi, np.inf]), loss='soft_l1', f_scale=3.0)
        if best is None or fit.cost < best.cost:
            best = fit
    return tuple(float(v) for v in np.exp(best.x[:6]))


def metal_starts(p: VoiceParams, x: np.ndarray, freqs: tuple, tick: bool = True) -> list:
    """p with the metal section on, on the fundamentals. First the filters measured on the
    sample's partials (metal_filter), with both bands decaying together, the second one
    longer or shorter, and a linear decay that holds then falls away (open hats), also
    without noise (the oscillator a 10 ms tick at 10 kHz); then, should the measure fail,
    both band-passes around the partials' centre of power in two spreads."""
    dcy = analyse(x)['decay_ms']
    base = {**p.__dict__, **dict(zip(METAL_FREQS, freqs)), 'osc_mix': min(p.osc_mix, 0.3),
            **METAL_FIXED}
    quiet = {'osc_mix': 1.0, 'wave': WAVE_SINE, 'osc_freq': 10000.0, 'osc_decay_ms': 10.0}
    measured = metal_filter(x, tuple(f for f in freqs if f > 0.0))
    out = []
    if measured is not None:
        f1, q1, f2, q2, ratio, fhp = measured
        lv1, lv2 = (0.7, 0.7 * ratio) if ratio <= 1.0 else (0.7 / ratio, 0.7)
        bands = {'metal_band1_freq': f1, 'metal_band1_q': q1, 'metal_band2_freq': f2,
                 'metal_band2_q': q2, 'metal_hp_freq': fhp, 'metal_band1_level': min(lv1, 1.0),
                 'metal_band2_level': min(lv2, 1.0)}
        for d1, d2, curve, extra in ((dcy, dcy, 0.0, {}), (dcy, dcy * 0.3, 0.0, {}),
                                     (dcy * 0.3, dcy, 0.0, {}), (dcy * 0.8, dcy * 0.8, 1.0, {}),
                                     *(((dcy, dcy, 0.0, quiet), (dcy * 0.8, dcy * 0.8, 1.0, quiet)) if tick else ())):
            out.append(VoiceParams(**{**base, **bands, 'metal_band1_decay_ms': d1,
                                      'metal_band2_decay_ms': d2, 'metal_curve': curve, **extra}))
        return out
    hz, power, _ = _partials(x)
    high = hz > 2000.0
    centre = float(np.exp(np.sum(np.log(hz[high]) * power[high]) / power[high].sum())) \
        if high.any() else 7000.0
    for spread, q in ((1.25, 3.0), (1.8, 1.5)):
        out.append(VoiceParams(**{**base, 'metal_band1_freq': centre / spread,
                                  'metal_band2_freq': min(centre * spread, 16000.0),
                                  'metal_band1_decay_ms': dcy * 0.5, 'metal_band2_decay_ms': dcy,
                                  'metal_band1_level': 0.5, 'metal_band2_level': 0.5,
                                  'metal_band1_q': q, 'metal_band2_q': q, 'metal_hp_freq': centre / 3.0}))
    return out


BANK_PICK_SHARE = 0.01  # a bank note explains at least this share of the partial power
BANK_RESOLUTION = 3.0   # Hz: a sample analysed more coarsely takes a bank from another one
BANK_SECONDS = 0.5      # samples at least this long give the banks of a folder
OWN_BANK_SHARE = 0.5    # partial power a sample's own bank must explain, beyond chance
BORROWED_BANK_SHARE = 0.25  # the same for a bank found in another sample of the folder

_prior = {}


def prior_starts(x: np.ndarray, path: str) -> list:
    """Patches predicted by the fit_prior.py model (none without the model)."""
    if not path or not os.path.exists(path):
        return []
    if path not in _prior:
        import fit_prior
        _prior[path] = fit_prior.load(path)
    import fit_prior
    return fit_prior.predict(_prior[path], x)


# --------------------------------------------------------------------------- search
def bend_start(p: VoiceParams, target: Target) -> VoiceParams:
    """p with its pitch envelope alone (a decay sweep, its amount, its time and the pitch it
    falls to) set to follow the tom's bend: from a click, the search seldom finds a sweep a
    tenth as deep and ten times as long."""
    n = min(target.n, int(BEND_MS[-1] / 1000.0 * SR) + BEND_FFT)
    f0, want = target.bend
    best, best_err = p, target.bend_err(render(p, n))
    for amount in BEND_AMOUNTS:
        for rate in BEND_RATES:
            q = dataclasses.replace(p, mod_mode=MOD_DECAY, mod_amount=amount, mod_rate=float(rate))
            for _ in range(2):      # bring the end of the track onto the tom's
                got = _bend_track(render(q, n), f0)
                m = np.isfinite(got) & np.isfinite(want)
                if not m.any():
                    break
                k = np.nonzero(m)[0][-1]
                q = dataclasses.replace(q, osc_freq=float(min(max(q.osc_freq * 2.0 ** (want[k] - got[k]),
                                                                    20.0), 20000.0)))
            err = target.bend_err(render(q, n))
            if err < best_err:
                best, best_err = q, err
    return best


def cma_run(target: Target, x0, sw: tuple, sigma: float, evals: int, seed: int, popsize=None):
    """(best score, best vector, evaluations) of one CMA-ES run with the switches fixed."""
    opts = {'bounds': [0.0, 1.0], 'maxfevals': max(evals, 1), 'seed': seed, 'verbose': -9,
            'tolfun': 1e-4, 'tolx': 1e-4}
    if popsize:
        opts['popsize'] = popsize
    es = cma.CMAEvolutionStrategy(np.asarray(x0, float), sigma, opts)
    while not es.stop():
        xs = es.ask()
        es.tell(xs, [target.score(decode(x, sw, target.metal_freqs, target.bp_q_max, target.dist_max, target.osc2,
                                                    target.osc_max, target.split))
                     for x in xs])
    # a run ends no worse than its start: a short one can wander off a good start
    x0 = np.clip(np.asarray(x0, float), 0.0, 1.0)
    f0 = target.score(decode(x0, sw, target.metal_freqs, target.bp_q_max, target.dist_max, target.osc2,
                             target.osc_max, target.split))
    if es.result.xbest is None or f0 <= es.result.fbest:
        return f0, x0, es.result.evaluations + 1
    return float(es.result.fbest), np.array(es.result.xbest), es.result.evaluations


def long_run(target: Target, x0, sw: tuple, job: dict, seed: int):
    """CMA-ES restarted from its best point with a doubled population while budget remains."""
    best = (float('inf'), np.asarray(x0, float))
    budget, popsize, sigma = job['evals'], None, job['sigma']
    for r in range(job['restarts'] + 1):
        share = budget if r == job['restarts'] else int(budget * 0.6)
        f, x, used = cma_run(target, best[1], sw, sigma, share, seed + 100 * r, popsize)
        if f < best[0]:
            best = (f, x)
        budget -= used
        if budget < 200:
            break
        popsize = (popsize or 4 + int(3 * math.log(len(best[1])))) * 2
        sigma = 0.2
    return best


def pick(cands: list, n: int) -> list:
    """The n best candidates with distinct switch settings."""
    out, seen = [], set()
    for c in sorted(cands, key=lambda c: c[0]):
        if switches_of(c[2]) not in seen:
            seen.add(switches_of(c[2]))
            out.append(c)
            if len(out) == n:
                break
    return out


def fit_one(job: dict) -> dict:
    t0 = time.time()
    x = load_target(job['path'], job['max_seconds'])
    target = Target(x, ended=len(x) < int(job['max_seconds'] * SR))
    section = job.get('partials', True) and wants_section(job['cats'], x)
    tank = fit_tank(job['path'], target, job['peak_db']) if section and set(job['cats']) & TANK_CATEGORIES else None
    if tank:
        return {'path': job['path'], 'name': job['name'], 'cats': job['cats'], 'params': tank[0],
                'start_loss': float('nan'), 'loss': target.score(tank[0]), 'source': tank[1],
                'seconds': time.time() - t0, 'target': target.x, 'n': target.n}
    # Only a sample whose partials are those of six squares gets the metal section: on an
    # acoustic cymbal, six squares sound like a drum machine, however well they score. A
    # sample with the partials section gets none: its classic version is for engines
    # without either section
    pair = cowbell_pitches(x, job.get('banks', ())) \
        if job.get('cowbell_squares') and set(job['cats']) & COWBELL_CATEGORIES else None
    if pair:
        section = False
        target.use_metal((pair[0], 0.0, 0.0, pair[1], 0.0, 0.0))    # a note on each side of the split
        target.osc_max = COWBELL_OSC_SPAN * pair[1]
    else:
        target.use_metal(() if section else metal_fundamentals(x, job.get('banks', ())))
    osc2 = second_tone(x) if set(job['cats']) & OSC2_CATEGORIES and not section else None
    if osc2 is None and 'clap' in job['cats'] and not section:
        osc2 = second_tone(x)
        if osc2 and osc2['osc_freq'] * max(osc2['osc2_ratio'], 1.0) >= CLAP_TONES_HZ:
            osc2 = None
    metal = bool(target.metal_freqs)
    target.split = metal and bool(set(job['cats']) & METAL_SPLIT_CATEGORIES)
    target.osc2 = osc2 is not None
    seeds = itertools.count(job['seed'] + 1)
    code = lambda p: encode(p, metal, target.osc2, target.split)
    target.bp_q_max = math.inf if set(job['cats']) & FREE_Q_CATEGORIES else NOISE_BP_Q_MAX
    # A kick's sweep with one stray half cycle (a ROM's step, a click) is still a sweep
    if target.strike is None and set(job['cats']) & STRIKE_STRAY_CATEGORIES and target.low_share > 0.5 \
            and strike_jitter(x, strays=False) < STRIKE_JITTER:
        target.strike = strike_track(x)
    target.dist_max = TOM_DIST_MAX if set(job['cats']) & DIST_CAP_CATEGORIES else 1.0
    target.bend = bend_of(x) if bends(job['cats']) else None
    target.punch_weight = punch_weight(job['cats'])
    back = lambda u, sw: decode(u, sw, target.metal_freqs, target.bp_q_max, target.dist_max, target.osc2,
                                target.osc_max, target.split)
    waves = job.get('waves') or waves_for(job['cats'])
    envs = noise_envs_for(job['cats'])
    mods = mod_modes_for(job['cats'])
    # a start on a modulation the drum may not use starts on no sweep (its rate and
    # amount mean something else there)
    unswept = {'mod_mode': mods[0], 'mod_amount': 0.0, 'mod_rate': VoiceParams().mod_rate}
    allowed = lambda p: VoiceParams(**{**p.__dict__, 'wave': p.wave if p.wave in waves else waves[0],
                                       'noise_env': p.noise_env if p.noise_env in envs else envs[0],
                                       **({} if p.mod_mode in mods else unswept)})

    # 1. starts, scored once
    sources = {'library': job['library'], 'partials': seed_starts(x),
               'prior': [neutral(p) for p in prior_starts(x, job['prior'])]}
    sources = {src: [allowed(p) for p in ps] for src, ps in sources.items()}
    if metal:
        sources = {src: [m for p in ps for m in metal_starts(p, x, target.metal_freqs, tick=not pair)]
                   for src, ps in sources.items()}
    if osc2:
        # each start as it is, and on the two measured tones
        sources = {src: [q for p in ps for q in (p, VoiceParams(**{**p.__dict__, **osc2}))]
                   for src, ps in sources.items()}
    cands = [(target.score(p), src, p) for src, ps in sources.items() for p in ps]
    if target.split and cands:
        # the best metal starts split, each band on the decay of its note
        d1, d2 = note_decays(x, target.metal_freqs[0], target.metal_freqs[3])
        cands += [(target.score(q), 'split', q) for q in (
            VoiceParams(**{**c[2].__dict__, 'metal_split': 1.0, 'metal_band1_decay_ms': d1,
                           'metal_band2_decay_ms': d2}) for c in pick(cands, 3))]
    if target.bend is not None and cands:
        # the best start with its pitch envelope on the tom's bend
        p = bend_start(min(cands, key=lambda c: c[0])[2], target)
        cands.append((target.score(p), 'bend', p))
    if not cands:
        default = metal_starts(VoiceParams(), x, target.metal_freqs, tick=not pair)[0] if metal else VoiceParams()
        cands = [(target.score(default), 'default', default)]
    current = None
    if job.get('start'):
        # the sample's current fit (--from), its sections off: the classic voice is what is
        # searched, and the fit can only end as good as it or better
        p = params_from_patch(DrumPatchParser().parse_file(job['start']))
        current = VoiceParams(**{**p.__dict__, **PARTIALS_DEFAULTS})
        cands.append((target.score(current), 'current', current))
    start_loss = min(c[0] for c in cands)

    # 2. screening: short runs from the best starts of each kind
    others = max(job['screen'] // 2, 1) if job['library'] else job['screen']
    quota = {'library': job['screen'], 'partials': others, 'prior': others, 'bend': 1, 'default': 1,
             'current': 1, 'split': 2}
    screened = []
    for src in quota:
        for loss, _, p in pick([c for c in cands if c[1] == src], quota[src]):
            f, u, _ = cma_run(target, code(p), switches_of(p), job['sigma'] * 0.7,
                              job['screen_evals'], next(seeds))
            screened.append((f, src, back(u, switches_of(p))))

    # 3. long runs from the best screened starts, and from the current fit whatever its screening
    finals = [] if current is None else [(target.score(current), 'current', current)]
    longs = pick(screened, job['starts'])
    if current is not None and not any(c[1] == 'current' for c in longs):
        longs += [c for c in screened if c[1] == 'current']
    # and from the best split start: its bands need a long run to settle on the two notes
    if target.split and not any(c[1] == 'split' for c in longs):
        longs += pick([c for c in screened if c[1] == 'split'], 1)
    for _, src, p in longs:
        f, u = long_run(target, code(p), switches_of(p), job, next(seeds))
        finals.append((f, src, back(u, switches_of(p))))
    best_loss, best_src, best = min(finals, key=lambda c: c[0])
    if target.split:
        # the best fit split, each band on its note's measured decay, polished: from a start,
        # the split ended at 24.0 where the plain fit reached 22.2, and from the fit at 17.1
        p = VoiceParams(**{**best.__dict__, 'metal_split': 1.0,
                           **dict(zip(('metal_band1_decay_ms', 'metal_band2_decay_ms'), note_decays(
                               x, target.metal_freqs[0], target.metal_freqs[3])))})
        f, u = long_run(target, code(p), switches_of(p), job, next(seeds))
        if f < best_loss:
            best_loss, best_src, best = f, best_src + ' split', back(u, switches_of(p))

    # 4. single switch changes
    tried, best_sw = [], switches_of(best)
    for k in range(len(SWITCHES)):
        for v in range(SWITCH_CHOICES):
            sw = list(best_sw)
            if sw[k] == v or (SWITCHES[k] == 'wave' and v not in waves) \
                    or (SWITCHES[k] == 'noise_env' and v not in envs) \
                    or (SWITCHES[k] == 'mod_mode' and v not in mods):
                continue
            sw[k] = v
            f, u, _ = cma_run(target, code(best), tuple(sw), job['sigma'] * 0.7,
                              job['screen_evals'], next(seeds))
            tried.append((f, tuple(sw), u))
    f, sw, u = min(tried, key=lambda c: c[0])
    switched = ''
    if f < best_loss:
        f, u = long_run(target, u, sw, {**job, 'evals': job['evals'] // 2}, next(seeds))
        if f < best_loss:
            best_loss, best = f, back(u, sw)
            switched = '+'.join(name for name, a, b in zip(SWITCHES, sw, best_sw) if a != b)

    # 5. the stick or beater the one noise source of the voice could not make as well
    best = target.bounded(best)
    if set(job['cats']) & CLICK_CATEGORIES and not section:
        best, how = fit_click(best, target)
        best_loss, switched = target.score(best), ' '.join(filter(None, (switched, how)))

    # Level: peak at --peak-db with velocity 127
    peak = np.abs(render(best, target.n)).max()
    level = job['peak_db'] - 20.0 * math.log10(max(peak, 1e-9))
    best = VoiceParams(**{**best.__dict__, 'level_db': min(max(level, -60.0), 10.0)})

    if section:
        best, how = fit_section(best, job['path'], target, job['peak_db'], job['cats'])
        best_loss = target.score(best)
        best_src = f'partials ({how}) over {best_src}'
    return {'path': job['path'], 'name': job['name'], 'cats': job['cats'], 'params': best,
            'start_loss': start_loss, 'loss': best_loss, 'source': best_src + (' ' + switched if switched else ''),
            'seconds': time.time() - t0, 'target': target.x, 'n': target.n}


def _fit_length(y: np.ndarray, n: int) -> np.ndarray:
    return np.concatenate([y[:n], np.zeros(max(n - len(y), 0))])


# The tambourine of an analog machine is noise through one coil and capacitor: one resonance a
# few percent wide, its skirts 25 dB down or more, narrower than the bands of the partials
# section, which put 10 to 20 dB too much around it ("sounds like a shaker and not a
# tambourine") and moved its pitch by up to 11 %. The voice's own noise in a band-pass at its
# pitch won 12 of 12 by ear, and the same machine's maraca (a share of 0.79; no other machine's
# is over 0.72). Its hats and cymbals are one resonance too, but there it won only 6 of 13
TANK_CATEGORIES = {'shaker'}
TANK_NEAR = (0.88, 1.13)       # around the peak ...
TANK_SHARE = 0.75              # ... at least this much of the energy
TANK_SECONDS = 0.6
TANK_Q_MAX = 20.0              # the top of the noise Q knob; the sounds measure 23 to 40, hardly nearer when allowed
TANK_DRIFT = 0.03              # the band-pass stays this near the pitch
TANK_EDGES = np.geomspace(700.0, 17000.0, 56)
TANK_FLOOR_DB = -45.0
TANK_EVALS = 350


def _tank_psd(x: np.ndarray, nfft: int = 16384):
    return scipy.signal.welch(x, SR, nperseg=2048 if len(x) > 4096 else min(1024, len(x)), nfft=nfft)


def tank_pitch(x: np.ndarray):
    """(Hz of x's strongest resonance over 300 Hz, the mean of the energy near it; its share of
    all the energy there)."""
    f, power = _tank_psd(x)
    power = np.where(f > 300.0, power, 0.0)
    if len(x) < 256 or not power.any():
        return 0.0, 0.0
    top = f[power.argmax()]
    near = (f > top * TANK_NEAR[0]) & (f < top * TANK_NEAR[1])
    return float((f[near] * power[near]).sum() / power[near].sum()), float(power[near].sum() / power.sum())


def _tank_spectrum(x: np.ndarray) -> np.ndarray:
    f, power = _tank_psd(x, 8192)
    total = np.concatenate([[0.0], np.cumsum(power)])
    i = np.searchsorted(f, TANK_EDGES)
    width = np.maximum(i[1:] - i[:-1], 1)
    level = 10.0 * np.log10((total[i[:-1] + width] - total[i[:-1]]) / width + 1e-14)
    return level - 10.0 * np.log10(np.mean(10.0 ** (level / 10.0)))


def _tank_envelope(x: np.ndarray) -> np.ndarray:
    """dB of x's energy over 25 ms, every 5 ms: the flutter of its noise is not to be matched."""
    e = np.convolve(x ** 2, np.hanning(1102), 'same')[::220]
    return 10.0 * np.log10(e / max(e.max(), 1e-30) + 1e-6)


def fit_tank(path: str, target: 'Target', peak_db: float, seed: int = 3):
    """(the voice's noise in one band-pass, fitted to a sample that is one resonance,
    description), or None for another sample."""
    x = load_target(path, TANK_SECONDS)
    pitch, share = tank_pitch(x)
    if share < TANK_SHARE:
        return None
    n = max(len(x), int(0.3 * SR))
    want, shape = _tank_spectrum(x), _tank_envelope(_fit_length(x, n))
    weight = np.where(want > want.max() + TANK_FLOOR_DB, 1.0, 0.3)

    def error(p: VoiceParams) -> float:
        y = render(p, n)
        head, env = y[:len(x)], _tank_envelope(y)
        heard = (shape > -40.0) | (env > -40.0)
        gap = np.abs(np.maximum(shape, TANK_FLOOR_DB) - np.maximum(env, TANK_FLOOR_DB))
        return float((weight * np.abs(want - _tank_spectrum(head))).sum() / weight.sum()
                     + 0.5 * np.minimum(gap, 20.0)[heard].mean()
                     + 30.0 * abs(math.log2(max(tank_pitch(head)[0], 1.0) / pitch)))

    # pitch, Q, EQ gain at the pitch, attack (its square root), decay
    lo = np.array([math.log(pitch * (1.0 - TANK_DRIFT)), math.log(4.0), 0.0, 0.0, math.log(12.0)])
    hi = np.array([math.log(pitch * (1.0 + TANK_DRIFT)), math.log(TANK_Q_MAX), 24.0, 12.0, math.log(1500.0)])
    start = (np.array([math.log(pitch), math.log(16.0), 8.0, 1.0, math.log(300.0)]) - lo) / (hi - lo)

    def build(u, noise_env) -> VoiceParams:
        v = lo + np.asarray(u) * (hi - lo)
        return VoiceParams(osc_mix=0.0, noise_filter=FILT_BP, noise_freq=math.exp(v[0]), noise_q=math.exp(v[1]),
                           eq_freq=math.exp(v[0]), eq_gain_db=float(v[2]), noise_env=noise_env,
                           noise_attack_ms=float(v[3] ** 2), noise_decay_ms=math.exp(v[4]))

    best = None
    for noise_env in (NENV_EXP, NENV_LINEAR):
        search = cma.CMAEvolutionStrategy(start, 0.2, {'bounds': [0, 1], 'maxfevals': TANK_EVALS, 'seed': seed,
                                                       'verbose': -9})
        while not search.stop():
            tries = search.ask()
            search.tell(tries, [error(build(u, noise_env)) for u in tries])
        if best is None or search.result.fbest < best[0]:
            best = search.result.fbest, build(search.result.xbest, noise_env)
    p = set_level(best[1], target, peak_db)
    return p, f'one resonance at {p.noise_freq:.0f} Hz, Q {p.noise_q:.1f}'


SECTION_SECONDS = 10.0     # of a sample the partials section is analysed over (it stops at the end)


# Shakers and tambourines: their tones are counted against noise twins (fit_partials.real_tones'
# share); a shaker of pure noise has as many peaks as its twins, and keeps none
COUNTED_TONE_CATEGORIES = {'shaker'}
TONE_SHARE = 0.1


# So are those of cymbals and open hats, whose metal is hundreds of tones: over 12 dB a TR-909
# ride has 330 to 400 peaks and a crash 150 to 200, noise twins none, but the strict threshold
# and 96 tones left most of them to the noise ("too much noise, not enough metal" on 8 of 8
# rides, 8 of 10 crashes and 6 of 10 open hats). The bands still take a little of what the
# tones miss: 3 dB down, the spectrum stands out of its median as much as the sample's
# (by ear 10 of 10 rides, 10 of 10 crashes and 5 of 10 open hats won, 3 open hats lost)
METAL_CATEGORIES = {'cy', 'oh'}
METAL_SHARE = 0.05
METAL_TONES = MAX_PARTIALS
METAL_BANDS_DB = -3.0
METAL_ROOM = 0.5       # of a band's energy, at most, in its tones (fit_partials.cap_tones)


def tone_options(cats) -> dict:
    """How fit_partials.fit looks for the tones of a sample of these categories."""
    if set(cats) & METAL_CATEGORIES:
        return {'share': METAL_SHARE, 'most': METAL_TONES, 'room': METAL_ROOM}
    return {'share': TONE_SHARE} if set(cats) & COUNTED_TONE_CATEGORIES else {}


def fit_section(classic: VoiceParams, path: str, target: 'Target', peak_db: float, cats=()):
    """(classic with the partials section fitted to the sample by analysis over it,
    description): the section peaks at the same peak_db as the classic version; a
    sample of SWELL_CATEGORIES fades in over its time to peak (time_to_peak), and one that
    swells (swells) holds its bands there and then falls as fast as the sample (fall_ms)."""
    base = VoiceParams(**{**classic.__dict__, **PARTIALS_DEFAULTS})
    with_section = lambda fields: render(VoiceParams(**{**base.__dict__, **fields}), target.n)
    x = load_target(path, SECTION_SECONDS)
    fields, how = fit_partials.fit(x, short=RIM_PAIR <= set(cats),
                                   burst=bool(set(cats) & BURST_CATEGORIES), **tone_options(cats))
    if set(cats) & SWELL_CATEGORIES:
        rise = time_to_peak(x)
        if swells(x, fields):
            fields, how = fit_partials.fit(x[int(rise / 1000.0 * SR):])     # the bands as they are at the peak
            rows = parse_bands(fields['partial_bands']).copy()
            rows[:, 1] = SWELL_HOLD_S
            rows[:, 2] = 0.0
            fields['partial_bands'] = format_bands(rows)
            fields['partials_cut_ms'] = rise
            fields['partials_fade_ms'] = fall_ms(x)
            how += f', held, fade {fields["partials_fade_ms"]:g} ms'
        fields['partials_rise_ms'] = rise
        how += f', rise {rise:g} ms'
    quieter = bands_db(cats)
    if quieter:
        rows = parse_bands(fields['partial_bands']).copy()
        rows[:, [0, 2]] *= 10.0 ** (quieter / 20.0)
        fields['partial_bands'] = format_bands(rows)
        how += f', bands {quieter:g} dB'
    fields['partials_level_db'] = fit_partials.peak_level_db(fields, with_section, peak_db)
    return VoiceParams(**{**base.__dict__, **fields}), how


# Bands that die from the hit peak before a swell's top; a maraca rises 15-28 ms, then falls
# 30 dB in 4-17 ms ("pitch low", "too long" from the lows that outlast the highs). Held to its
# top, then cut at the sample's own fall: 13 of 18 shakers won, the TR-808's 8 of 9; the five
# that lost (TR-626, TR-727 04, TR-808 07) were golden. A tambourine's jingles are tones and
# its swell is no hold (5 of 5 lost), nor is a shake within 15 dB of its top at once (3 lost)
SWELL_HOLD_S = 8.0     # band decay of a held section: the cut fades it
SWELL_START_DB = -15.0  # a swell's first millisecond is at least this far under its loudest


def swells(x: np.ndarray, fields: dict) -> bool:
    """Whether a shaker's section (fields) without tones starts SWELL_START_DB under its top."""
    n = int(0.001 * SR)
    rms = np.sqrt(np.convolve(np.asarray(x, float) ** 2, np.ones(n) / n, 'same'))
    return not fields['partials'] and rms[n] <= rms.max() * 10.0 ** (SWELL_START_DB / 20.0)


def fall_ms(x: np.ndarray) -> float:
    """Milliseconds x's 1 ms RMS takes from its peak to 30 dB under it, doubled: the fade
    of an exponential cut (-60 dB at its end) that falls as fast, to 0.1 ms."""
    n = int(0.001 * SR)
    rms = np.sqrt(np.convolve(np.asarray(x, float) ** 2, np.ones(n) / n, 'same'))
    k = int(np.argmax(rms))
    below = np.nonzero(rms[k:] < rms[k] * 10.0 ** (-30.0 / 20.0))[0]
    return round(2.0 * (below[0] if len(below) else len(rms) - k) / SR * 1000.0, 1)


def time_to_peak(x: np.ndarray) -> float:
    """Milliseconds from x's start to its loudest 10 ms (RMS), to 0.1 ms."""
    x = np.concatenate([np.asarray(x, float), np.zeros(int(0.1 * SR))])
    n = int(0.010 * SR)
    rms = np.sqrt(np.convolve(x ** 2, np.ones(n) / n, 'same'))
    return round(float(np.argmax(rms)) / SR * 1000.0, 1)


# The stick or beater of a kick, tom or hand drum on the classic voice is a few milliseconds
# of noise over 1 kHz, but the voice has one noise source, and a fit spends it on the body
# (a low band-pass that rings with it): the fits heard as weak attacks were 7 to 15 dB short
# from 1 to 8 kHz over the first 10 ms, the good ones level. The click (CLICK_PARAMS) makes
# it. By ear a click at the sample's own level won 4 of 4, 5 dB over it 4 of 8, and three of
# those four losses were narrow bands, heard as a note: so the level is the measured one and
# the band stays wide
CLICK_CATEGORIES = {'bd', 'tom'}
CLICK_BANDS = ((250.0, 1000.0), (1000.0, 3000.0), (3000.0, 8000.0), (8000.0, 16000.0))
CLICK_WINDOWS_MS = ((0.0, 4.0), (4.0, 10.0), (10.0, 25.0))
CLICK_FLOOR_DB = -50.0     # re the whole sound: what is under it is not heard
# A fit this far short from 1 to 3 or from 3 to 8 kHz over the first 10 ms gets a click: of the
# twelve judged, that holds 7 of the 8 a click won and 1 of the 4 it lost ...
CLICK_GAP_DB = 7.0
CLICK_GAIN_DB = 0.5        # ... kept when it brings the attack this much nearer
CLICK_RANGES = {'click_level': (0.01, 4.0), 'click_freq': (1000.0, 12000.0), 'click_q': (0.5, 1.5),
                'click_decay_ms': (2.0, 40.0)}
CLICK_STARTS = ((0.3, 2000.0, 0.7, 15.0), (0.3, 5000.0, 0.7, 8.0))


def attack_profile(y: np.ndarray, energy: float) -> np.ndarray:
    """(bands, windows) dB of y's start in CLICK_BANDS over CLICK_WINDOWS_MS, re energy, no
    lower than CLICK_FLOOR_DB."""
    y = np.asarray(y, float)[:int(CLICK_WINDOWS_MS[-1][1] / 1000.0 * SR)]
    out = np.empty((len(CLICK_BANDS), len(CLICK_WINDOWS_MS)))
    for i, band in enumerate(CLICK_BANDS):
        z = scipy.signal.sosfilt(scipy.signal.butter(4, band, 'band', fs=SR, output='sos'), y) ** 2
        out[i] = [z[int(a / 1000.0 * SR):int(b / 1000.0 * SR)].sum() for a, b in CLICK_WINDOWS_MS]
    return 10.0 * np.log10(np.maximum(out / max(energy, 1e-30), 10.0 ** (CLICK_FLOOR_DB / 10.0)))


def attack_gap(want: np.ndarray, got: np.ndarray) -> float:
    """dB the profile got is short of want over the first 10 ms, in the shorter of the bands
    from 1 to 3 and from 3 to 8 kHz."""
    total = lambda a: 10.0 * np.log10(np.sum(10.0 ** (a[1:3, :2] / 10.0), axis=1))
    return float(np.max(total(want) - total(got)))


def fit_click(p: VoiceParams, target: 'Target'):
    """(p with the click that brings its attack nearest to the sample's, description), or
    (p without a click, '') when its attack is not short or a click does not help."""
    p = dataclasses.replace(p, click_level=0.0)
    energy = float(np.sum(render(p, target.n) ** 2))
    want = attack_profile(target.x, target.energy)
    n = int(CLICK_WINDOWS_MS[-1][1] / 1000.0 * SR)
    error = lambda q: float(np.mean(np.abs(attack_profile(render(q, n), energy) - want)))
    gap = attack_gap(want, attack_profile(render(p, n), energy))
    if gap < CLICK_GAP_DB:
        return p, ''
    lo, hi = (np.log([r[k] for r in CLICK_RANGES.values()]) for k in (0, 1))
    build = lambda u: dataclasses.replace(p, **{name: float(v) for name, v in zip(
        CLICK_RANGES, np.exp(np.clip(u, lo, hi)))})
    runs = []
    for start in CLICK_STARTS:
        u = np.log(start)
        simplex = np.vstack([u] + [u + step for step in np.diag([0.7, 0.5, 0.5, -0.6])])
        runs.append(scipy.optimize.minimize(lambda u: error(build(u)), u, method='Nelder-Mead',
                                            options={'maxiter': 100, 'initial_simplex': simplex}))
    best = min(runs, key=lambda r: r.fun)
    before = error(p)
    if best.fun > before - CLICK_GAIN_DB:
        return p, ''
    q = build(best.x)
    return q, (f'click {q.click_level * 100.0:.0f} % at {q.click_freq:.0f} Hz, {q.click_decay_ms:.0f} ms '
               f'(attack {gap:.0f} dB short, error {before:.1f} -> {best.fun:.1f} dB)')


def set_level(p: VoiceParams, target: 'Target', peak_db: float) -> VoiceParams:
    """p with its level set so it peaks at peak_db at velocity 127."""
    peak = np.abs(render(p, target.n)).max()
    level = p.level_db + peak_db - 20.0 * math.log10(max(peak, 1e-9))
    return dataclasses.replace(p, level_db=min(max(level, -60.0), 10.0))


def click_one(job: dict) -> dict:
    """Refit only the click of an existing patch, the rest of it kept."""
    t0 = time.time()
    x = load_target(job['path'], job['max_seconds'])
    target = Target(x, ended=len(x) < int(job['max_seconds'] * SR))
    p = params_from_patch(DrumPatchParser().parse_file(job['patch']))
    start, how = target.score(p), 'its section has the attack'
    if not partials_on(p):
        p, how = fit_click(p, target)
        p = set_level(p, target, job['peak_db']) if how else p
    return {'path': job['path'], 'name': job['name'], 'cats': job['cats'], 'params': p,
            'start_loss': start, 'loss': target.score(p), 'source': how or 'no click',
            'seconds': time.time() - t0, 'target': target.x, 'n': target.n}


def section_one(job: dict) -> dict:
    """Refit only the partials section of an existing patch, its classic version kept."""
    t0 = time.time()
    x = load_target(job['path'], job['max_seconds'])
    target = Target(x, ended=len(x) < int(job['max_seconds'] * SR))
    classic = params_from_patch(DrumPatchParser().parse_file(job['patch']))
    start = target.score(classic) if partials_on(classic) else float('nan')
    if not wants_section(job['cats'], x):
        best = VoiceParams(**{**classic.__dict__, **PARTIALS_DEFAULTS})
        return {'path': job['path'], 'name': job['name'], 'cats': job['cats'], 'params': best,
                'start_loss': start, 'loss': target.score(best), 'source': 'classic only (one swept tone)',
                'seconds': time.time() - t0, 'target': target.x, 'n': target.n}
    tank = fit_tank(job['path'], target, job['peak_db']) if set(job['cats']) & TANK_CATEGORIES else None
    if tank:
        return {'path': job['path'], 'name': job['name'], 'cats': job['cats'], 'params': tank[0],
                'start_loss': start, 'loss': target.score(tank[0]), 'source': tank[1],
                'seconds': time.time() - t0, 'target': target.x, 'n': target.n}
    best, how = fit_section(classic, job['path'], target, job['peak_db'], job['cats'])
    return {'path': job['path'], 'name': job['name'], 'cats': job['cats'], 'params': best,
            'start_loss': start, 'loss': target.score(best), 'source': f'partials ({how}), classic kept',
            'seconds': time.time() - t0, 'target': target.x, 'n': target.n}


def patch_dict(p: VoiceParams, name: str, choke: bool) -> dict:
    """Display values of p, keyed and ordered as in a .mtdrum file."""
    return {
        'Name': name,
        'Modified': False,
        'OscWave': ['Sine', 'Triangle', 'Saw'][p.wave],
        'OscFreq': p.osc_freq,
        'OscAtk': p.osc_attack_ms,
        'OscDcy': p.osc_decay_ms,
        'ModMode': ['Decay', 'Sine', 'Noise'][p.mod_mode],
        'ModRate': p.mod_rate,
        'ModAmt': p.mod_amount,
        **({'ModHold': p.mod_hold_ms} if p.mod_hold_ms > 0.0 else {}),
        'NFilMod': ['LP', 'BP', 'HP'][p.noise_filter],
        'NFilFrq': p.noise_freq,
        'NFilQ': p.noise_q,
        'NStereo': p.noise_stereo,
        'NEnvMod': ['Exp', 'Linear', 'Mod'][p.noise_env],
        'NEnvAtk': p.noise_attack_ms,
        'NEnvDcy': p.noise_decay_ms,
        'Mix': (p.osc_mix * 100.0, (1.0 - p.osc_mix) * 100.0),
        'DistAmt': p.distortion * 100.0,
        'EQFreq': p.eq_freq,
        'EQGain': p.eq_gain_db,
        'Level': p.level_db,
        'Pan': 0.0,
        'Output': 'A',
        'Choke': choke,
        'OscVel': 25.0,
        'NVel': 25.0,
        'ModVel': 0.0,
        **(DrumPatchWriter.metal_keys({**p.__dict__, 'metal_vel': 0.25}) if metal_on(p) else {}),
        **(DrumPatchWriter.osc2_keys(p.__dict__) if osc2_on(p) else {}),
        **(DrumPatchWriter.click_keys(p.__dict__) if click_on(p) else {}),
        **(DrumPatchWriter.partials_keys({**p.__dict__, 'partials_vel': 0.25}) if partials_on(p) else {}),
    }


PREVIEW_SECONDS = 4.0      # longest .fit.wav
PREVIEW_FLOOR_DB = -70.0   # a .fit.wav ends once the patch stays this far under its peak
PREVIEW_CHUNK = 512


def preview_audio(patch_path) -> np.ndarray:
    """(PREVIEW_SECONDS of samples, 2): the patch alone as the app plays it, loaded into the
    first channel of a new synthesizer and hit at velocity 127."""
    synth = PythonicSynthesizer(SR, parallel_channel_processing=False)
    try:
        channel = synth.channels[0]
        apply_drum_patch_to_channel(channel, convert_drum_patch_data(DrumPatchParser().parse_file(str(patch_path))))
        channel.trigger(127)
        chunks = [channel.process(PREVIEW_CHUNK) for _ in range(int(PREVIEW_SECONDS * SR) // PREVIEW_CHUNK)]
    finally:
        synth.cleanup()
    return np.concatenate(chunks).astype(np.float64)


def write_preview(patch_path, wav_path) -> None:
    """<name>.fit.wav: preview_audio, rendered until it stays PREVIEW_FLOOR_DB under its peak
    (at most PREVIEW_SECONDS), peak-limited to 0.99 like the app's export."""
    y = preview_audio(patch_path)
    level = np.abs(y).max(axis=1)
    peak = float(level.max())
    if peak > 0.0:
        loud = np.nonzero(level > peak * 10.0 ** (PREVIEW_FLOOR_DB / 20.0))[0]
        y = y[:min(len(y), loud[-1] + 1 + int(0.05 * SR))]
    if peak > 0.99:
        y *= 0.99 / peak
    sf.write(str(wav_path), y, SR, subtype='PCM_24')


def write_previews(out: pathlib.Path, only: str, jobs: int) -> None:
    """Rewrite the .fit.wav of every .mtdrum under ``out`` whose path contains ``only``."""
    patches = sorted(p for p in out.rglob('*.mtdrum') if only.lower() in str(p).lower())
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(write_preview, patches, [p.with_suffix('.fit.wav') for p in patches], chunksize=16))
    print(f'wrote {len(patches)} previews under {out}')


REPORT_FIELDS = ['sample', 'patch', 'categories', 'start_score', 'score', 'won_from', 'seconds']


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('samples', help='folder of one-shot WAVs (searched recursively)')
    ap.add_argument('out', help='output folder for the .mtdrum files')
    ap.add_argument('--only', default='', help='fit only the samples whose path contains this text')
    ap.add_argument('--categories', default='',
                    help='fit only the samples of these categories, guessed from their names '
                         '(comma-separated: bd, sd, ch, oh, clap, tom, perc, wood, cowbell, cy, shaker)')
    ap.add_argument('--resume', action='store_true',
                    help='skip the samples that already have a patch in the output folder')
    ap.add_argument('--library-dir', default='',
                    help='optional folder of .mtdrum patches in category subfolders '
                         '(bd, sd, ch, oh, clap, tom, perc, cowbell, cy, shaker) to start from too')
    ap.add_argument('--library', type=int, default=1000, help='library patches scored per sample')
    ap.add_argument('--prior', default=str(DEFAULT_PRIOR),
                    help='model trained by tools/fit_prior.py (skipped if missing; "" to disable)')
    ap.add_argument('--screen', type=int, default=6, help='library starts screened (half as many of the others)')
    ap.add_argument('--screen-evals', type=int, default=400, help='evaluations per screening or switch run')
    ap.add_argument('--starts', type=int, default=3, help='long CMA-ES runs from the best screened starts')
    ap.add_argument('--evals', type=int, default=3000, help='evaluations per long run, restarts included')
    ap.add_argument('--restarts', type=int, default=1, help='IPOP restarts within a long run')
    ap.add_argument('--sigma', type=float, default=0.12, help='initial CMA-ES step in unit space')
    ap.add_argument('--max-seconds', type=float, default=2.5, help='length of each sample that is matched')
    ap.add_argument('--peak-db', type=float, default=-10.0, help='peak level of each patch at velocity 127')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1, help='samples fitted in parallel')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--wav', action='store_true',
                    help='also write <name>.fit.wav: the patch alone, in stereo, as the app plays it')
    ap.add_argument('--waves', default='',
                    help='oscillator waves a fit may use (comma-separated: ' + ', '.join(WAVE_NAMES)
                         + '; default: no triangle on kicks, toms, claps, rims and cowbells)')
    ap.add_argument('--from', dest='start_dir', default='',
                    help='folder of current fits laid out as the output (eval_ab export): each sample '
                         'is also searched from its own, and ends no worse than it')
    ap.add_argument('--no-partials', action='store_true',
                    help='fit hats and cymbals without the partials section')
    ap.add_argument('--sections', action='store_true',
                    help='only refit the partials section of the hats and cymbals already in the output '
                         'folder, their classic version kept (minutes instead of hours)')
    ap.add_argument('--clicks', action='store_true',
                    help='only refit the click of the kicks, toms and hand drums already in the output '
                         'folder, the rest of the patch kept (seconds each)')
    ap.add_argument('--previews', action='store_true',
                    help='only write the .fit.wav of the patches already in the output folder (no fitting)')
    args = ap.parse_args()

    root = pathlib.Path(args.samples)
    out = pathlib.Path(args.out)
    if args.previews:
        write_previews(out, args.only, args.jobs)
        return
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in root.rglob('*') if p.suffix.lower() in ('.wav', '.aif', '.aiff', '.flac')
                   and args.only.lower() in str(p).lower())
    wanted = {c.strip() for c in args.categories.split(',') if c.strip()}
    if wanted:
        paths = [p for p in paths if wanted & set(categories_for(p, root))]
    if args.resume:
        paths = [p for p in paths if not (out / p.relative_to(root).parent / f'{p.stem}.mtdrum').is_file()]
    if not paths:
        sys.exit(f'no samples to fit under {root}')
    if args.prior and os.path.exists(args.prior) and importlib.util.find_spec('torch') is None:
        print('PyTorch is not installed (pip install -e ".[ml]"): the prior model is not used')
        args.prior = ''
    if args.prior and not os.path.exists(args.prior):
        print(f'no prior model at {args.prior}: starting from the partials'
              + (' and the library' if args.library_dir else '') + ' only')

    waves = tuple(WAVE_NAMES.index(w.strip().lower()) for w in args.waves.split(',') if w.strip())
    libraries, jobs = {}, []
    for path in paths:
        cats = categories_for(path, root)
        if args.sections or args.clicks:
            patch = out / path.relative_to(root).parent / f'{path.stem}.mtdrum'
            if (set(cats) & CLICK_CATEGORIES if args.clicks else gets_section(cats)) and patch.is_file():
                jobs.append({'path': str(path), 'name': path.stem, 'cats': cats, 'patch': str(patch),
                             'max_seconds': args.max_seconds, 'peak_db': args.peak_db})
            continue
        key = tuple(cats)
        if key not in libraries:
            libraries[key] = (load_library(pathlib.Path(args.library_dir), cats, args.library, args.seed)
                              if args.library_dir else [])
        start = pathlib.Path(args.start_dir) / path.relative_to(root).parent / f'{path.stem}.mtdrum' \
            if args.start_dir else None
        jobs.append({'path': str(path), 'name': path.stem, 'cats': cats, 'library': libraries[key],
                     'start': str(start) if start and start.is_file() else '',
                     'prior': args.prior, 'screen': args.screen, 'screen_evals': args.screen_evals,
                     'starts': args.starts, 'evals': args.evals, 'restarts': args.restarts,
                     'sigma': args.sigma, 'max_seconds': args.max_seconds, 'peak_db': args.peak_db,
                     'seed': args.seed, 'partials': not args.no_partials, 'waves': waves,
                     'cowbell_squares': bool({d.lower() for d in path.parts[:-1]} & COWBELL_SQUARE_MACHINES)})
    if args.sections or args.clicks:
        print(f'{len(jobs)} {"clicks" if args.clicks else "sections"} to refit, {args.jobs} jobs', flush=True)
    else:
        # a short hit borrows the banks of the long samples of its own kind (a cowbell's two
        # notes, not a cymbal's six)
        kinds = {tuple(categories_for(path, root)) for path in paths}
        banks = {k: metal_banks([p for p in paths if tuple(categories_for(p, root)) == k], args.max_seconds)
                 for k in kinds}
        for job in jobs:
            job['banks'] = banks[tuple(job['cats'])]
        print(f'{len(jobs)} samples, {args.jobs} jobs'
              + ''.join(f'\nmetal bank ({"+".join(k) or "other"}): {", ".join(f"{f:.1f}" for f in b)} Hz'
                        for k in sorted(banks) for b in banks[k]), flush=True)

    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(click_one if args.clicks else section_one if args.sections else fit_one, job): job for job in jobs}
        for fut in concurrent.futures.as_completed(futures):
            job = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:
                print(f'FAILED {job["name"]}: {exc!r}', flush=True)
                continue
            # the output folder mirrors the sample folder's tree
            folder = out / pathlib.Path(r['path']).relative_to(root).parent
            folder.mkdir(parents=True, exist_ok=True)
            dst = folder / f'{r["name"]}.mtdrum'
            patch = patch_dict(r['params'], r['name'], bool(set(r['cats']) & CHOKE_CATEGORIES))
            dst.write_text(DrumPatchWriter.format_patch(patch), encoding='utf-8')
            if args.wav:
                write_preview(dst, folder / f'{r["name"]}.fit.wav')
            rows.append({'sample': os.path.relpath(r['path'], root), 'patch': os.path.relpath(dst, out),
                         'categories': '+'.join(r['cats']) or 'all',
                         'start_score': round(r['start_loss'], 3), 'score': round(r['loss'], 3),
                         'won_from': r['source'], 'seconds': round(r['seconds'], 1)})
            print(f'{r["name"]:32s} {rows[-1]["categories"]:12s} start {r["start_loss"]:6.2f}'
                  f' -> fit {r["loss"]:6.2f}  from {r["source"]:20s} ({r["seconds"]:.0f} s)', flush=True)

    # keep the rows of samples this run did not fit (--only)
    report = out / 'fit_report.csv'
    done = {row['sample'] for row in rows}
    if report.exists():
        with open(report, newline='', encoding='utf-8') as f:
            old = list(csv.DictReader(f))
        if old and list(old[0]) == REPORT_FIELDS:
            rows += [row for row in old if row['sample'] not in done]
    rows.sort(key=lambda row: row['sample'])
    with open(report, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {len(rows)} patches to {out}')


if __name__ == '__main__':
    main()
