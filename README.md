# Pythonic

A modern synthetic drum synthesizer built entirely in Python with algorithmic sound generation—no samples required. It comes with two interfaces on one shared app core: a hardware-style panel (HTML/JS in a Qt window, the default) and the classic tkinter window. Both have MIDI support, a 64-step pattern sequencer with per-step velocity, presets, exports and an optional AI drum generator.

Perfect for producers, sound designers, and developers interested in audio synthesis and digital signal processing.

![The Pythonic web panel with the 808 factory preset loaded](docs/images/panel.png)

## 🎵 Features

### Core Synthesis
- **8 Independent Drum Channels** with full parameter control
- **Oscillator Section**
  - Sine, Triangle, and Sawtooth waveforms
  - Pitch modulation: Decay, Sine (FM), and Random modes; in Decay mode a hold keeps the start pitch for up to 100 ms before the sweep (written to a drum patch only when it is used)
  - Attack and decay envelope shaping
- **Noise Generator**
  - Low-pass, Band-pass, High-pass filtering
  - Stereo width control
  - Exponential, Linear, and Modulated envelope modes
  - Noise tail (optional): a second envelope on the same filtered noise, with its own level and decay from the hit, for the room after a clap's bursts; off while its level is 0 (written to a drum patch only when used), and the PO-32 transfer leaves it out
  - Click (optional): a short burst of its own band-passed noise at the hit, with a level, frequency, Q and decay, for the stick or beater over a drum's body; off while its level is 0 (written to a drum patch only when used), and the PO-32 transfer leaves it out
- **Metal Section** (optional, for cymbals, hi-hats and cowbells)
  - Six free-running square-wave oscillators, each with its own frequency, plus a tune
  - Two band-pass filters, each with its own Q, drive (an asymmetric saturation), decay and level, then a high-pass
  - Decay curve, from exponential to linear (a hold, then a fall)
  - Off while both band levels are at 0: drum patches without it load, sound and save as before
- **Oscillator 2** (optional, for drums that ring at two pitches, such as analog snares and rims)
  - A second oscillator (sine, triangle or saw) at a ratio of oscillator 1's pitch, so it follows its pitch modulation and tuning
  - Its own decay (never longer than oscillator 1's), under oscillator 1's envelope
  - A balance against oscillator 1, as on the TR-808 snare's tone knob: oscillator 1 alone, both at full (50 %), or oscillator 2 alone
  - Off while its balance is 0: drum patches without it load, sound and save as before; the PO-32 transfer leaves it out
- **Partials Section** (optional, for hats, cymbals and tambourines fitted to samples)
  - Up to 384 decaying partials, each with its own frequency, level, decay and phase
  - White noise in 32 bands of 24 or 48 dB an octave, each with its own level and decay, and an optional click at the hit (a second, short level and decay)
  - Level, tune, decay scale, velocity, band slope, a rise that fades it in (for a sound that swells), and a cut that fades it out (60 dB in its fade time) where the sound drops away
  - While on, a hit plays it instead of the oscillator, noise and metal section, which keep a classic version of the sound for engines without it (the PO-32 transfer sends that one)
  - Off while its tables are empty: drum patches without it load, sound and save as before
- **Advanced Mixing**
  - Oscillator/Noise blend control
  - Soft-clipping distortion
  - Parametric EQ per channel
  - Level and Pan controls
  - Choke groups for realistic hi-hat behavior
- **Modulation** - Two LFOs and a pump per channel, aimed at any sound parameter, the master level or the sound morph

### Effects & Processing
- **Vintage Character** - Analog warmth and saturation
- **Reverb** - Space and ambience
- **Delay** - Rhythmic echoes and timing effects
- **Smoothed Parameters** - Anti-zipper noise on parameter changes

### Workflow Features
- **Two interfaces, one core** - The web panel and the tkinter window share presets, patterns and preferences
- **MIDI Support** - Notes, program changes, clock sync locked to the master's beat (start, stop, continue, song position), learned CCs with pickup, pitch bend
- **Kits and Drum Patches** - 12 factory kits and about 1,800 factory drum patches to browse by machine and drum type, and your own
- **Pattern Sequencer** - 12 patterns of 1-64 steps with velocity, accents, fills, probability, substeps and chains
- **Sound Morph** - Blend between two learned sets of sounds
- **Undo / Redo** - Every edit, drag and preset change
- **Preset System** - Save and load whole presets and single drum patches
- **Exports** - Patterns to MIDI or audio, drums to WAV, transfers to and from a PO-32
- **Real-time Audio** - Low-latency playback via `sounddevice`

## ⬇️ Download

No Python or terminal needed: download the app for your system from the
[latest release](https://github.com/jeromeboivin/pythonic/releases/latest)
and start it.

| System | Download | Start |
|---|---|---|
| Windows 10/11 (64-bit) | `Pythonic-…-windows-x64.zip` | unzip, double-click `Pythonic.exe` |
| macOS 14+ (Apple Silicon) | `Pythonic-…-macos-arm64.dmg` | drag Pythonic to Applications |
| Linux (64-bit) | `Pythonic-…-linux-x86_64.tar.gz` | extract, run `Pythonic/Pythonic` |

Each comes in two editions: **Pythonic**, and **Pythonic + AI** (the `-ai`
files, 600 to 750 MB instead of 250 to 300 MB), which adds the AI drum generator. The apps are not
signed yet, so the first start asks once: on Windows click **More info ▸ Run
anyway**; on macOS open **System Settings ▸ Privacy & Security** and click
**Open Anyway**.

To run from the source code instead (to change it, or on another system),
read on.

## 🚀 Quick Start (from source)

### Prerequisites

- **Python 3.10+** (tested on Python 3.12 and 3.14)
- **pip** package manager
- **MIDI interface** (optional, for MIDI control)

### Installation

1. **Clone or download this repository**

```bash
cd pythonic
```

2. **Start it**

On Linux and macOS, one command sets everything up on the first launch and
starts the app:

```bash
./run.sh
```

The first launch takes a few minutes (about 1 GB to download, 2 GB on disk):
it creates a virtual environment in `venv/`, installs the app with both
interfaces and the AI drum generator (the CPU build of PyTorch on Linux),
downloads the panel's fonts and, with Git LFS installed, the generator's
models. Later launches start straight away; after an update that changes the
dependencies, the next launch installs them first.

> **Note**: The drum voice engine is compiled with `numba`. The first launch takes a few extra seconds while it compiles; the result is cached for later runs.

**Setting it up by hand** (Windows, or to choose what to install):

```bash
python -m venv venv
venv\Scripts\activate       # Windows; on macOS/Linux: source venv/bin/activate
pip install -e .            # the app and both interfaces
pip install -e ".[ml]"      # plus PyTorch for the AI drum generator
pip install -e ".[dev]"     # plus the test tools (pytest, pytest-qt, soundfile)
python tools/fetch_fonts.py # the panel's fonts (optional)
```

The base install brings PySide6 with QtWebEngine for the web interface
(about 650 MB), except on Windows ARM64 and macOS before 14, where no
QtWebEngine exists and the tkinter interface is used.

The web panel is designed for three SIL OFL fonts (Barlow Condensed for
labels, Doto for the green display, DSEG7 for the tempo). They are not in the
repository; `tools/fetch_fonts.py` downloads them into
`pythonic/web/static/fonts/` (sources and licences are listed in
`SOURCES.txt` there). Without them the panel uses system fonts (DejaVu Sans
Condensed and DejaVu Sans Mono, or the platform's equivalents).

> **Note**: If you encounter issues with `mido` or `python-rtmidi`, they're only required for MIDI functionality. The synth works without them.

### Run the Application

```bash
pythonic                    # the web interface (default)
pythonic --ui tk            # the tkinter interface
pythonic --devtools [PORT]  # web interface with Chromium DevTools on http://127.0.0.1:9222 (or PORT)
pythonic --quit-after 5     # close after 5 s (start-up checks; the web interface prints its frame timings)
pythonic --help
```

`python run.py`, `python -m pythonic` and `./run.sh` take the same arguments.
One interface runs per launch; no interface preference is stored, only the
flag picks it. If the web interface cannot load (a broken install, or
Windows ARM64 where no QtWebEngine exists), the tkinter interface starts
instead and the terminal says why; `./run.sh` or `pip install -e .` repairs
the install.

On first launch, Pythonic automatically creates:
- Configuration directory for preferences
- `Pythonic Presets` folder in your Documents

The factory presets and kits are built in (see [Kits and Factory Presets](#-kits-and-factory-presets)).

## 🎹 Usage

### The web interface

A fixed-size panel scaled to the window (letterboxed when the window's shape
differs; the window cannot shrink below 1280×800):

- **Left column**: undo / redo, the step modes (trig, accent, velo, fill,
  prob, sub), last step, all ch, follow, ⊞ matrix, the patterns A-L with
  chain, menu, lane copy / paste, and KIT / INST / SOUNDS / WRITE (below).
- **Centre**: master, step rate, fill rate and the strip CTRL mode over
  eight channel strips (patch name, tune, decay, CTRL knob, level fader,
  channel button showing the drum type).
- **Right column**: the green display, PRESET ◀ ▶ and the preset menu, edit
  rack, PO-32, setup, the MUTE latch, morph learn A / B, tempo, swing, the
  MIDI LED and the sound morph knob.
- **Bottom**: START/STOP, page bars and the 16 pads, and under the face the
  **edit rack** of the selected channel (every sound parameter, the LFO and
  pump rows). The edit rack button closes it (the window shrinks; the state
  is remembered). The matrix, the PO-32 page and the AI drum generator open in
  its place; setup opens as a sheet over the panel.

Controls: drag knobs and faders vertically (Shift for fine steps), turn the
mouse wheel over any control, click a fader's track to jump, **double-click**
a knob or fader to type an exact value, **right-click** for reset to
default, MIDI learn, CC mappings and pitch bend. The display shows the
touched control and its value. A click on the selected channel's button hits
it. The only keys are the arrows and Escape, while KIT, INST or SOUNDS is open.

### The tkinter interface

| Key | Action |
|-----|--------|
| `1-8` | Trigger drum channels 1-8 |
| `S` | Save preset |
| `L` | Load preset |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo |

- **Knobs and sliders**: click and drag vertically (Shift for fine steps), mouse wheel for small steps
- **Ctrl+click or double-click a knob**: reset to default
- **Right-click a control**: MIDI learn

### MIDI

1. Connect your MIDI controller
2. Launch Pythonic—it automatically detects MIDI devices (web: setup ▸ midi)
3. Drum channels follow MIDI notes (default: C2-G2, notes 36-43)
4. Velocity-sensitive response on all channels; program changes 0-11 select patterns A-L
5. Learned CCs move their controls once the controller reaches the value (pickup)

**Playing in time with another device** (a drum machine, a sequencer, a DAW
that sends MIDI clock):

1. Pick the MIDI input the clock comes from, with *follow MIDI clock* on (web: setup ▸ midi; tkinter: MIDI Settings → *Sync BPM to MIDI Clock*); it is on by default
2. Press play on the master: Pythonic starts with it and stays on its beat, at its exact tempo (the display rounds it to a whole BPM) and through its tempo changes
3. Stop, continue and song position are followed too; START/STOP on Pythonic joins on the master's next step

While the clock runs the master sets the tempo: the tempo knob and the tempo
of a preset do not hold. If the clock goes away, the pattern plays on at the
last tempo. The delay of the sound card is made up for, as its driver reports it.

### Presets

**Loading**: web: the PRESET menu lists the preset folder and recent files,
◀ ▶ step through the folder; tkinter: the preset combo-box at the top

**Saving**: save preset as… opens the file browser in your preset folder

**Preset Location**:
- Windows: `%USERPROFILE%\Documents\Pythonic Presets`
- macOS: `~/Documents/Pythonic Presets`
- Linux: `~/Documents/Pythonic Presets`

**Preset Compatibility**:
- Pythonic can import `.mtpreset` presets and load and save `.mtdrum` drum patches
- Load drums and patterns directly from these presets

> **Note**: Pythonic uses its own synthesis engine. While it can read Microtonic presets, the resulting sounds may differ from the original due to differences in DSP implementation. Pythonic is an independent project and is not affiliated with, endorsed by, or sponsored by Sonic Charge or NuEdge Development. Microtonic™ is a trademark of Sonic Charge/NuEdge Development.

### Pattern Sequencer

**Basic Pattern Editing**:
- Click steps to toggle triggers, accents, and fills (web: pick the step mode, then click or paint the pads)
- Per-step velocity (1-127) beside the accent
- Patterns of 1 to 64 steps, shown 16 at a time on 4 pages that can follow the playhead
- Visual step indicator shows current playback position

**Per-Step Probability**:
- Enable probability mode to control the chance of each step triggering (0-100%)
- 100% = always plays, 50% = plays half the time, 0% = never plays
- Adds organic variation and humanization to patterns

**Substeps (Micro-Timing)**:
- Pick a substep pattern for a step (web: the sub step mode; tkinter: right-click a step)
- Define subdivisions using 'o' (play) and '-' (skip) notation
- Examples: "oo-" = play twice then skip, "o-o-" = alternating hits
- Creates flams, rolls, and complex rhythmic variations within a single step

## 📁 Project Structure

```
pythonic/
├── pythonic/              # Core synthesis engine
│   ├── synthesizer.py        # Main 8-channel synthesizer
│   ├── drum_channel.py       # Individual drum channel
│   ├── drum_generator.py     # AI drum generation (CVAE inference)
│   ├── oscillator.py         # Waveform generation
│   ├── noise.py              # Noise generator
│   ├── voice.py              # Drum voice: its parameters and render (voice_kernel.py: compiled with numba)
│   ├── envelope.py           # Envelope generators
│   ├── lfo.py                # LFOs and the pump
│   ├── reverb.py             # Reverb effect
│   ├── delay.py              # Delay effect
│   ├── vintage.py            # Analog character processing
│   ├── app/                  # App core (UI-free): audio, transport, undo, MIDI, presets, exports, AI, PO-32
│   ├── web/                  # Web interface: Qt window, bridge, static/ (HTML, CSS, JS modules)
│   ├── launch.py             # The `pythonic` command
│   ├── pattern_manager.py    # Patterns, chains and the clipboard
│   ├── sequencer.py          # Sample-accurate step sequencer, free or on an external clock
│   ├── pattern_generator.py  # AI pattern banks
│   ├── morph_manager.py      # Sound morph
│   ├── po32_codec.py         # PO-32 transfer signal (po32_decoder.py: reading one)
│   ├── factory/              # Factory presets, kits and drum patches
│   ├── preset_manager.py     # Preset save/load
│   ├── preferences_manager.py # Settings persistence
│   └── smoothed_parameter.py # Parameter smoothing
├── gui/                   # tkinter interface
│   ├── main_window.py        # Main application window
│   ├── drum_generator_dialog.py # AI drum generator dialog
│   └── widgets.py            # Custom GUI components
├── tests/                 # Unit and integration tests (tests/web: the web interface)
├── docs/                  # Core interface, web front-end, parity lists, release checklist
├── packaging/             # Standalone apps for the releases
├── test_patches/          # Test presets and analysis
├── tools/                 # Fonts, sample fitter, listening page (fetch_fonts.py, fit_samples.py, eval_ab.py, ...)
├── run.py                 # Application entry point (same arguments as `pythonic`)
├── run.sh                 # Shell launcher script
└── pyproject.toml         # Package, dependencies and extras ([ml], [dev])
```

Developer documentation: [docs/core-interface.md](docs/core-interface.md)
(the app core both interfaces drive), [docs/web-frontend.md](docs/web-frontend.md)
(the web interface), [docs/release-checklist.md](docs/release-checklist.md),
[docs/releasing.md](docs/releasing.md) (how a release is built).

## 🔊 Signal Flow

```
MIDI/Key Input
      ↓
   Trigger
      ↓
   ┌────────────────────┐
   │ Oscillator         │──→ Envelope ──┐
   │ (Sine/Tri/Saw)     │               │
   └────────────────────┘               ├──→ Mix ──→ Distortion ──→ EQ ──→ Vintage ──→ Delay ──→ Reverb ──→ Output
   ┌────────────────────┐               │
   │ Noise Generator    │──→ Filter ──→─┤
   │ (LP/BP/HP)         │    Envelope   │
   └────────────────────┘               │
   ┌────────────────────┐               │
   │ Metal: 6 squares   │──→ 2 band-passes, each with ──→ High-pass ─┘
   │ (optional)         │    its drive, decay and level
   └────────────────────┘

   ┌────────────────────┐   (optional, instead of the three above)
   │ Partials: decaying │──→ Rise/Cut ──→ Level/Pan ──→ Vintage ──→ Delay ──→ Reverb ──→ Output
   │ sines + 32 noise   │
   │ bands (+ clicks)   │
   └────────────────────┘
```

## 🎯 Kits and Factory Presets

Kits work as on a TR-8S. A kit (the eight channel sounds under a name) lives
in a kit library of its own: twelve read-only factory kits (505, 606, 626,
707, 727, 808, 909, CR-78, CR-8000, DMX, LM2, TR-8) and your user kits (JSON files in the `Kits` folder of
the preset folder). A preset plays one kit, and a pattern can recall a kit
when it starts (its menu: recall kit).

- **KIT** turns the display into the kit selector (`KIT 007* FACTORY` / `909`):
  ◀ ▶, the wheel over the display or the arrow keys step through the kits,
  each playing at once; SHIFT jumps between the factory and user kits.
  Kit 000 is the preset's own sounds.
- **INST** does the same for the selected channel's drum patch, through the
  drum patch library by category (BD, SD, TOM, RIM, CLAP, CH, OH, CYM, PERC,
  FX, OTHER): the factory drum patches, then the `.mtdrum` files of the drum
  patch folder (PRESET ▸ drum patch folder…, default `Drum Patches` in the
  preset folder). ◀ ▶ stay inside the sound's category (a BD steps through
  BDs); SHIFT goes to the next or previous category; a channel button
  changes the channel.
- **SOUNDS** opens the drum patch library as a list, by machine (505 to 909,
  CR-78, DR-55, Drumulator, ...) and by drum type. It starts with the sounds
  graded good or perfect by ear (★ for perfect); *all* shows every one. A
  click loads a sound into the selected channel and plays it, and the arrow
  keys move through the list.
- An edited kit shows `*` and keeps its edits when you switch kits.
  **WRITE** stores them (over your user kit, or as a new one) and saves the
  preset; it also turns an old preset's programs into user kits.

The PRESET menu lists twelve read-only factory presets. Eight are one per
drum machine (505, 606, 626, 707, 727, 808, 909 and CR-78 Beats): that machine's
kit with the patterns written for it. Four are one per genre (House, Techno,
Fast and Downtempo Beats): up to twelve patterns of that style on the 808 or
909 kit. Each preset plays at one tempo. The machine kits, and the
CR-8000, DMX and LM2 kits, are drum patches fitted to samples of each machine with
`tools/fit_samples.py` (see below); a drum not fitted yet plays a stand-in
from another kit. Every take fitted to the samples of a machine whose fit is
done is a factory drum patch in the INST library: about 1,800 so far, from
the 505, 606, 626, 707, 727, 808, 909 (509 takes), CR-78 and CR-8000, the DMX, LinnDrum, Drumulator, SP-12,
SP-1200, RZ-1, AirBase 99, DR-55, DR-110 and Minipops. The TR-8 kit is made of drum
patches fitted to TR-8 samples; all 41 of them are factory drum patches too.

Until you load a preset, Pythonic plays 8 basic drum sounds:

1. **Kick** - Deep bass drum with exponential pitch sweep
2. **Snare** - Punchy snare with noise body
3. **Closed Hi-Hat** - Tight, crisp hi-hat
4. **Open Hi-Hat** - Sustaining open hi-hat
5. **High Tom** - Tuned high tom
6. **Low Tom** - Tuned low tom
7. **Clap** - Hand clap with modulated envelope
8. **Rim Shot** - Sharp rimshot click

## 🤖 AI Drum Generator

Pythonic includes an optional AI-powered drum generator that uses a Conditional Variational Autoencoder (CVAE) trained on hundreds of drum patches.

### Optional ML Installation

The generator requires PyTorch. `./run.sh` installs it; a hand-made install (`pip install -e .`) leaves it out to stay lighter. It runs in a separate worker process, so the interface never imports PyTorch.

Pre-trained checkpoint files in this repository are stored with Git LFS. `./run.sh` fetches them when Git LFS is installed; otherwise install it and fetch the model payloads before using AI features:

```bash
git lfs install
git lfs pull
```

**Option A — In-app install**: open the AI drum generator (web: PRESET menu → *AI drum generator…*, then *install now*; tkinter: Preset menu → *AI Drum Generator...* → **Install ML Support**). This runs `pip install torch` (the `[ml]` extra) in the current environment after confirmation.

**Option B — Manual install**:

```bash
pip install -e ".[ml]"
```

> For GPU acceleration, install the appropriate CUDA/ROCm PyTorch variant first following [pytorch.org](https://pytorch.org/get-started/locally/). The CPU-only build works fine for inference.

### Models

The repository includes these pre-trained checkpoints, used by default:

| File | Description |
|------|-------------|
| `drum_cvae_best.pt` | Bundled drum-patch CVAE checkpoint used by the AI Drum Generator |
| `drum_patterns/pattern_bank_best.pt` | Bundled pattern bank model: generates the 12 patterns A–L together, with their lengths and chains, matched to the kit |
| `fit_prior.pt` | Starting-patch model of `tools/fit_samples.py` (see below) |

Other checkpoints can be chosen in setup ▸ ai (**models…** on the AI page opens it) (tkinter: **Load Model...** and Preset menu → **AI Settings**). The chosen paths are saved in preferences.

### Generator Workflow (web interface)

1. Open the PRESET menu and choose **AI drum generator…**: the page opens under the strips, one lane per channel
2. Click **gen** in a lane (pick its drum type first if you like) or **generate 8 sounds**: each lane gets one new sound, which plays on the face at once; edit it with the panel's controls, click **gen** again for another
3. Click **generate patterns**: 12 new patterns (A–L) for the sounds on the face start playing; they share a style, some are chained (the note names the chains, for example A–B, C–D) and a few are shorter; pick any of them on the face
4. **old** / **new** switches a lane, or the patterns, back and forth to compare
5. **keep** makes what plays part of the preset (one undo step); **revert** brings the old sounds and patterns back; leaving the page asks which
6. The **temperature** knobs set how far the new sounds and patterns stray (lower = conservative, higher = experimental)

The pattern menu's **randomize (AI)** redraws one pattern, or one channel of it, in the style of the 12 patterns already there.

In the tkinter dialog, candidates are previewed per slot and **Apply Selected** copies the checked slots into the preset.

### Drum Patches from Samples

`tools/fit_samples.py` turns a folder of one-shot samples (WAV, AIFF or FLAC) into
`.mtdrum` drum patches, one per sample, named after it and written in the same
subfolders as the samples:

```bash
pip install -e ".[ml,dev]"    # PyTorch for the starting-patch model, soundfile to read samples
python tools/fit_samples.py path/to/samples path/to/patches --wav
```

For each sample it builds starting patches from the partials it finds and from
the predictions of `fit_prior.pt`, then refines them with CMA-ES against the
sample's spectrogram, its pitch below 2 kHz, its envelope and, above 2 kHz, how
much of its energy sits in partials rather than noise. It also compares how loud
the first 200 ms are next to the peak (the punch of a kick) and, for a pitched
drum, the pitch of its first cycles (where a sweep starts, or how long it holds).

A hi-hat, cymbal, shaker, conga, bongo, timbale, rim, block or clave (by its folder
or file name) also gets the partials section (a shaker's fades in over its swell,
and one that swells from silence holds there, then falls as fast as the sample),
fitted by analysis in a few seconds: noise in 32 bands of 48 dB an octave, each
band's decay read at about a millisecond and a click per band at the hit (a cymbal's
is its burst: it falls in two stages, a burst then a long ring); its real
tones as partials (only peaks that stand out more than noise ever does, and only
when they carry a real share of the sound; a cymbal's or open hat's are counted
against noise, up to 384 of them; a short rim's are the clear peaks of its
first 50 ms); and a cut where the sound holds then drops away (a gated closed hat),
or where the sample ends. A conga that is one tone swept down (an analog one) keeps
the classic voice only. The rest of the
patch holds a classic version of the sound, fitted as above, for engines without
the section (`--no-partials` leaves it out). `--sections` refits only the section
of the patches already in the output folder, keeping their classic version.
Another metallic sample (a cowbell) gets the metal section: the six oscillator
frequencies are the square waves whose harmonics explain its partials, found in
the longest samples of the folder and shared with the short ones of the same
machine. A snare that rings at two pitches, as an analog one does, its upper tone
no more than about 4 dB under the lower one at the hit, gets oscillator 2, started
at the ratio, balance and decays measured on the two tones. So does a clap that
holds a snare's two tones, both under 600 Hz. A kick, tom or hand drum on the classic
voice whose attack comes out 7 dB short from 1 to 3 or 3 to 8 kHz gets the click, at the
sample's own level, when it brings the attack nearer (`--clicks` refits only the
click of the patches already in the output folder).

Samples are trimmed to their hit, past any near-silent lead-in before it (a
recording's noise, or the few milliseconds of silence many captures start with). Level is set so every patch peaks at
-10 dBFS (`--peak-db`); hi-hats get choke.
`--wav` also writes `<name>.fit.wav`: the patch alone, in stereo, exactly as the
app plays it, to compare with the sample by ear (`--previews` rewrites them
without fitting); `fit_report.csv` lists the scores (lower is closer). A sample takes
from one minute (a short rim shot) to half an hour (a long crash) per CPU core;
`--jobs` sets how many are fitted in parallel, `--evals` and `--screen-evals`
trade time for accuracy. `--categories ch,oh,cy` fits only the samples of those
categories (guessed from their names), `--only TEXT` only those whose path contains
it, and `--resume` skips the samples already fitted, so an interrupted run goes on
where it stopped.

`tools/fit_prior.py <patches dir>` retrains the starting-patch model on your own
`.mtdrum` patches (one to two hours on 8 CPU cores for the default 60,000).

#### Judging the fits by ear

`tools/eval_ab.py` is a blind A/B listening page with a SQLite record of what you
heard (`kits/eval/`, git-ignored), so engine and fit changes can be made from your
verdicts without losing what already sounds right:

```bash
python tools/eval_ab.py register path/to/samples path/to/patches --label run-1
python tools/eval_ab.py serve            # http://127.0.0.1:8767/
python tools/eval_ab.py report
```

`register` snapshots each patch with its app-rendered `.fit.wav` (rendered again
when missing or older than the patch) and its original; run it again for the same
label, or press **Rescan run** in the page, to add the fits finished since. The
page has two modes. *Original vs fit* grades a fit Awful, Weak, Good or Perfect
(keys 1-4) with defect tags and a note; the original and the fit are labelled, so
the tags say what is wrong with the fit, and every sound plays at the same
K-weighted loudness (about 5 % of the trials silently repeat an earlier one, to
measure how consistent your ears are). The worst fitter scores come first, and a
big set is sampled: of each instrument (a machine's samples of one name, such as
its 34 kicks) 8 are offered, then the rest only while their grades disagree.
*Old vs new* compares two versions of a sample: you say which side is better (or
Same, or Both bad), and the page records Better or Worse for the new version.
Samples graded Good or Perfect are the golden set: Better passes it on to the new
version, Both bad drops it, Same and Worse keep it. A new version that beats a
fit outside the golden set is graded in the first mode.

After changing the engine, `tools/eval_ab.py check` re-renders every golden patch
and prints how many moved past each distance (loudness-weighted mel, envelope and
pitch); `--queue --threshold N` sends those over N to the *Old vs new* mode. After
changing the fitter, refit the golden samples of the affected categories into
a new folder, `register` it and queue it with `compare --to NEW` (each new fit against the sample's golden fit, else its latest earlier one; `--from OLD` picks a run instead).

## ⚙️ Technical Specifications

- **Sample Rate**: 44.1 kHz by default, 8 to 96 kHz in the audio settings
- **Bit Depth**: 32-bit float internal processing
- **Audio Backend**: PortAudio via `sounddevice`
- **Latency**: ~23.8 ms by default (buffer and sample rate in the audio settings; 512 frames, 11.6 ms, is the safe minimum)
- **MIDI Backend**: RtMidi via `python-rtmidi` and `mido`
- **GUI Frameworks**: PySide6 QtWebEngine (HTML/CSS/JS ES modules, no build step) and Tkinter, on one app core

## 🧪 Testing

Install the dev extra (`pip install -e ".[dev]"`), then:

```bash
python -m pytest tests -q          # everything (5 to 10 min)
python -m pytest tests/web -q      # the web interface only
./run_tests.sh                     # creates ./venv if needed, installs, runs the tests
```

The web tests run headless (`QT_QPA_PLATFORM=offscreen`, set by
`tests/web/conftest.py`) and need no Node and no display; the tkinter smoke
test needs a display on Linux (it skips without one; use `xvfb-run` on a
server). Pure JS specs can also run with `node --test
pythonic/web/static/test/*.test.js`.

The test suite includes:
- Synthesis accuracy validation and audio output comparison tests
- App core tests through its interface (addresses, verbs, poll) on a fake audio stream
- Web page tests driving the real page over a fake core, and end-to-end tests over the real core
- A parity guard: every core address is bound by a web control or listed as deliberately absent

## 🐛 Troubleshooting

### No Audio Output

1. Verify `sounddevice` installation: `pip install --upgrade sounddevice`
2. Check system audio output device is working
3. Pick another output device or a larger buffer: web: setup ▸ audio (then *restart audio*); tkinter: Preset menu → *Audio Settings...*
4. List available devices: `python -c "import sounddevice; print(sounddevice.query_devices())"`

### MIDI Not Working

1. Ensure your MIDI device is connected before launching (or rescan in setup ▸ midi)
2. Check if `mido` and `python-rtmidi` are installed
3. On Linux, you may need ALSA MIDI permissions
4. Test MIDI: `python test_midi_input.py`
5. The tempo does not follow the master: check that the master sends MIDI clock, and that setup ▸ midi shows a synced tempo

### The web interface does not start

- Check that PySide6 with QtWebEngine imports: `python -c "import PySide6.QtWebEngineWidgets"`; if not, `./run.sh` or `pip install -e .` installs it (from PySide6 6.12 it is the separate `PySide6_WebEngine` wheel). `pythonic --ui tk` always works.
- Linux: on a locked-down distribution, in a container or as root, Chromium's sandbox may refuse to start; `QTWEBENGINE_DISABLE_SANDBOX=1 pythonic` is the fallback.
- `pythonic --devtools` opens the Chromium DevTools on `http://127.0.0.1:9222` to inspect the page.
- Windows: the panel renders without the GPU, because QtWebEngine 6.11's GPU path crashes the app after a minute or two of playing. SETUP ▸ display ▸ use the GPU turns it back on at the next start (to try a newer PySide6, say); turn it off there if the panel crashes on another system.

### High CPU Usage

- Increase audio buffer size (reduces real-time load)
- Disable unused effects (Reverb, Delay)
- Close other audio applications
- Use fewer simultaneous voices

### Installation Issues

**macOS**: May need to install PortAudio: `brew install portaudio`
**Linux**: Install dependencies: `sudo apt install python3-dev portaudio19-dev libasound2-dev libjack-dev`
**Windows**: Usually works out of the box with pip

## 📚 Additional Documentation

- [QUICK_START.md](QUICK_START.md) - First steps, presets and preferences

---

**Built with Python** | **Educational & Open Source** | **No Samples Required**

Contributions are welcome! Areas for improvement:

- [ ] Additional waveforms
- [ ] More effects
- [ ] Signed apps for Windows and macOS
