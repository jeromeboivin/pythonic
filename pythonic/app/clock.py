"""
External MIDI clock: tracking the master, and playing in time with it.

A master sends 24 clocks per quarter note. They arrive with jitter, so no
single clock tells the tempo or the beat; but none may be ignored either,
since the *number* of clocks received is the position in the master's song.

- ``MidiClock`` (MIDI thread) counts the clocks and fits a straight line
  through their arrival times. The line, published whole as a ``Grid``, gives
  the exact tempo (not a rounded BPM) and the time of any clock, past or next.
- ``ClockFollow`` (audio thread) ties the sequencer to that grid: which clock
  is the pattern's first tick (the *anchor*), and from it where the sequencer
  must be at each block. The sequencer corrects itself towards that position,
  so an error (a late block, a tempo change, a lost buffer) never adds up.
- ``BlockTimer`` (audio thread) smooths the jitter of the audio callbacks.

The position is computed for the time a block is *heard*, the output latency
after its callback, so the hits leave the sound card on the master's beat.
"""

import math
from collections import deque
from typing import NamedTuple, Optional

from pythonic.sequencer import TICKS_PER_QUARTER

PPQN = 24
CLOCK_TICKS = TICKS_PER_QUARTER // PPQN  # sequencer ticks per MIDI clock
CLOCKS_PER_SONG_UNIT = 6                 # a song position counts sixteenths
TIMEOUT_S = 0.5                          # no clock for this long: the master is gone


class Grid(NamedTuple):
    """The master's clocks as a straight line: clock number ``count`` falls at
    ``time``, one every ``period`` seconds."""

    epoch: int     # changes when the count restarts after a silence
    count: int
    time: float
    period: float
    last: float    # arrival time of the last clock
    downbeat: Optional[int]  # the clock at the song start while the master plays

    def position(self, at):
        """Clock number (fractional) at time `at`."""
        return self.count + (at - self.time) / self.period


class Cue(NamedTuple):
    """A start or continue of the master, for the audio thread."""

    epoch: int
    clock: int                  # number of the clock on which to play
    song: int = 0               # song position on that clock, in clocks
    resumed: bool = False       # a continue: go on from there
    located: bool = False       # the master named the position (song position pointer)


class MidiClock:
    """Counts the master's clocks and fits their grid (MIDI thread)."""

    WINDOW = 96          # clocks in the fit: 4 beats
    MIN_REPORT = 24      # clocks before a tempo is reported: 1 beat
    RECENT = 8           # clocks that together tell a tempo change from jitter
    SEED_CLOCKS = 8      # clocks before a fit replaces the tempo known before
    OUTLIER_S = 0.005
    SHIFT_S = 0.0015
    SEED_TOLERANCE_S = 0.003
    HYSTERESIS_BPM = 0.6
    MIN_BPM = 20.0
    MAX_BPM = 300.0

    def __init__(self, tempo=lambda: 120.0):
        self._tempo = tempo      # the tempo to expect before the first fit
        self.reported = 0        # whole BPM for the display, 0 before the first
        self.grid = None         # the published Grid
        self.epoch = 0
        self.count = 0
        self.playing = False
        self._downbeat = None
        self._song = 0
        self._located = False
        self._last = None        # time of the last clock (or start)
        self._period = None
        self._samples = deque(maxlen=self.WINDOW)  # (clock number, time)
        self._late = []          # clocks in a row that are off the grid
        self._rms = 0.0
        self._seeded = False
        self._started = False    # the next clock is the first after a start

    # ------------------------------------------------------------------ transport
    def start(self, at):
        """The master starts: the next clock is the first beat. Returns its Cue."""
        self._song, self._located = 0, False
        return self._run(at, False)

    def resume(self, at):
        """The master continues from its song position on the next clock."""
        return self._run(at, True)

    def _run(self, at, resumed):
        silence = None if self._last is None else at - self._last
        if silence is None or silence > min(TIMEOUT_S, 4 * (self._period or TIMEOUT_S)):
            self._restart()  # it sends no clock while stopped
        else:
            self._last = at
        self.playing = True
        self._started = True
        self._downbeat = self.count + 1 - self._song
        cue = Cue(self.epoch, self.count + 1, self._song, resumed, self._located)
        self._located = False
        if self.grid is not None:
            self.grid = self.grid._replace(downbeat=self._downbeat)
        return cue

    def stop(self):
        if self._downbeat is not None:  # unknown after a silence
            self._song = max(0, self.count + 1 - self._downbeat)
        self.playing = False
        self._downbeat = None
        if self.grid is not None:
            self.grid = self.grid._replace(downbeat=None)

    def locate(self, position):
        """A song position pointer (in sixteenths); ignored while playing."""
        if not self.playing:
            self._song = position * CLOCKS_PER_SONG_UNIT
            self._located = True

    # ------------------------------------------------------------------ clocks
    def _restart(self):
        """Forget the grid, not the tempo: the count means nothing any more."""
        self.epoch += 1
        self.grid = None
        self._last = None
        self._downbeat = None
        self._clear()

    def _clear(self):
        self._samples.clear()
        self._late.clear()
        self._rms = 0.0
        self._seeded = True

    def tick(self, at) -> Optional[int]:
        """Count one clock. Returns the master's tempo in whole BPM once known."""
        if self._last is not None and at - self._last > TIMEOUT_S:
            self._restart()
        self._last = at
        self.count += 1
        sample = (self.count, at)
        off = 0.0
        if self._samples:
            off = at - self._time_of(self.count)
        if self._started:
            # A master may restart its clock on a start: its first clock then
            # falls anywhere between two of the old ones
            self._started = False
            if abs(off) > self.SEED_TOLERANCE_S:
                self._clear()
                off = 0.0
        if len(self._samples) >= self.SEED_CLOCKS and abs(off) > max(self.OUTLIER_S, 5 * self._rms):
            # One late clock says nothing; several in a row are a new tempo
            self._late.append(sample)
            if len(self._late) >= self.RECENT:
                late = self._late[-self.RECENT:]
                self._clear()
                self._seeded = False
                self._samples.extend(late)
        else:
            self._late.clear()
            self._samples.append(sample)
        self._fit()
        return self._report()

    def _time_of(self, count):
        return self.grid.time + (count - self.grid.count) * self.grid.period \
            if self.grid is not None else self._samples[-1][1]

    def _fit(self):
        period, time = self._line()
        samples = self._samples
        if len(samples) >= 3 * self.RECENT:
            recent = [t - (time + (k - self.count) * period) for k, t in samples][-self.RECENT:]
            if abs(sum(recent)) / self.RECENT > max(self.SHIFT_S, 1.5 * self._rms):
                # The last clocks left the line together: a small tempo change
                kept = list(samples)[-self.RECENT:]
                samples.clear()
                samples.extend(kept)
                period, time = self._line()
        self._period = period
        bpm = 60.0 / (period * PPQN) if period > 0 else 0.0
        self.grid = Grid(self.epoch, self.count, time, period, self._last, self._downbeat) \
            if self.MIN_BPM - 1 <= bpm <= self.MAX_BPM + 1 else None

    def _line(self):
        """Least squares through the samples: (period, time of the last clock)."""
        samples = self._samples
        n = len(samples)
        known = self._period or 60.0 / (max(1.0, float(self._tempo())) * PPQN)
        mean_k = sum(k for k, _ in samples) / n
        first_t = samples[0][1]  # sums of small numbers keep their precision
        mean_t = sum(t - first_t for _, t in samples) / n
        if n >= self.SEED_CLOCKS:
            self._seeded = False
        span_k = samples[-1][0] - samples[0][0]
        if n == 1 or (self._seeded and abs(samples[-1][1] - first_t - span_k * known)
                      < self.SEED_TOLERANCE_S):
            period = known  # too few clocks to know better than the last tempo
        else:
            period = (sum((k - mean_k) * (t - first_t - mean_t) for k, t in samples)
                      / sum((k - mean_k) ** 2 for k, _ in samples))
        time = first_t + mean_t + (self.count - mean_k) * period
        self._rms = math.sqrt(sum((t - time - (k - self.count) * period) ** 2
                                  for k, t in samples) / n)
        return period, time

    def _report(self):
        """Whole BPM; a tempo between two of them does not flicker."""
        if self.grid is None or len(self._samples) < self.MIN_REPORT:
            return None
        bpm = 60.0 / (self.grid.period * PPQN)
        if abs(bpm - self.reported) > self.HYSTERESIS_BPM:
            self.reported = int(round(bpm))
        return self.reported


class BlockTimer:
    """Start times of the audio blocks, without the jitter of their callbacks."""

    SMOOTHING_S = 1.0
    RESYNC_S = 0.05

    def __init__(self):
        self.reset()

    def reset(self):
        self._next = None
        self._blocks = 0

    def time(self, now, duration):
        """Smoothed time of the block whose callback runs at `now`."""
        if self._next is None or abs(now - self._next) > max(self.RESYNC_S, 2 * duration):
            self._blocks = 0
            time = now
        else:
            gain = min(1.0, max(duration / self.SMOOTHING_S, 1.0 / (self._blocks + 1)))
            time = self._next + gain * (now - self._next)
        self._blocks += 1
        self._next = time + duration
        return time


class ClockFollow:
    """Where the sequencer must be to play with the master (audio thread)."""

    def __init__(self):
        self.source = lambda: None  # the Grid to follow, None to run free
        self._cue = None
        self._cued = None           # the cue it last started on
        self._anchor = None         # (epoch, clock number of sequencer tick 0)
        self._fresh = False         # playing began here, not yet on a clock
        self._bpm = None

    def cue(self, cue):
        """The next start of the sequencer is this start of the master."""
        self._cue = cue

    def begin(self):
        """The sequencer (re)starts; returns the Cue it starts on, or None."""
        cue, self._cue = self._cue, None
        self._cued = cue
        self._anchor = None if cue is None else (cue.epoch, cue.clock - cue.song)
        self._fresh = True
        self._bpm = None
        return cue

    def hold(self, ticks):
        """The cued clock plays sequencer tick `ticks`, not its song position."""
        self._anchor = (self._cued.epoch, self._cued.clock - math.ceil(ticks / CLOCK_TICKS))

    def follow(self, sequencer, now, heard):
        """Set the sequencer's line for a block that runs at `now` and is heard
        at `heard`: its tick at the first sample, and ticks per sample."""
        grid = self.source()
        if grid is None or now - grid.last > TIMEOUT_S:
            sequencer.line = None
            sequencer.exact_bpm = self._bpm  # the master is gone: keep its tempo
            return
        position = grid.position(heard)
        if self._anchor is None or self._anchor[0] != grid.epoch:
            self._anchor = (grid.epoch, self._choose_anchor(grid, position, sequencer))
        self._fresh = False
        self._bpm = 60.0 / (grid.period * PPQN)
        sequencer.line = ((position - self._anchor[1]) * CLOCK_TICKS,
                          CLOCK_TICKS / (grid.period * sequencer.sr))

    def _choose_anchor(self, grid, position, sequencer):
        """Playing that the master did not start: a play pressed here joins on
        the master's next step (its next clock when its beat is unknown);
        playing that was under way goes on, on the nearest clock."""
        start = position - sequencer.position / CLOCK_TICKS
        if not self._fresh:
            return round(start)
        if grid.downbeat is None:
            return math.ceil(start - 0.5)
        step = max(1, sequencer.step_ticks // CLOCK_TICKS)
        return grid.downbeat + math.ceil((start - grid.downbeat - 1) / step) * step
