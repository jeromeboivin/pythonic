"""
Sample-accurate pattern sequencer.

The clock runs at 1920 ticks per quarter note and advances once per 64-sample
block (the fractional tick count is carried over).
Swing works on eighth-note pairs (960 ticks): the second sixteenth of a pair
is moved from tick 480 to tick 480 + 240 * swing and the ticks on either side
are stretched linearly.  Events inside a block are placed by linear
interpolation between the block's first and last tick, then snapped down to the
4-sample trigger grid of the voices.

A step plays at 127 when accented, else at its own velocity (1-127, 64 by
default, the fixed unaccented velocity of patterns without velocities).
Fills retrigger a step every step_ticks / fill_rate ticks with a velocity
that drops by 64 / fill_rate on each hit (127 -> 64 accented, 64 -> 0 at the
default velocity).  Patterns run 1 to 64 steps; pattern ticks keep counting
across the loop, so a long pattern's steps fall where a short one repeats.
Probability, sub-steps and velocity are Pythonic extensions and use the same
clock.

The clock runs at the tempo of the pattern manager, or follows an external
clock: ``line`` then gives the tick to be at for each sample of the next
``advance``. The clock runs up to twice as fast or half as fast to get back on
the line, waits when it is more than a sixteenth ahead, and passes over the
steps it missed when it is more than a sixteenth behind.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np

TICKS_PER_QUARTER = 1920
PAIR_TICKS = 960
BLOCK = 64
MAX_ERROR_TICKS = 480  # off the external clock by more: wait or skip, don't bend
STEP_TICKS = {'1/8': 960, '1/8T': 640, '1/16': 480, '1/16T': 320, '1/32': 240}

Event = Tuple[int, int, int]  # (sample offset, channel, velocity)


class StepSequencer:
    """Turns a PatternManager into sample-accurate trigger events."""

    def __init__(self, pattern_manager, sample_rate: int = 44100, seed: Optional[int] = None):
        self.pm = pattern_manager
        self.sr = sample_rate
        self.rng = random.Random(seed)
        self._inv_sr = float(np.float32(1.0 / sample_rate))
        self.running = False
        self.line = None       # (tick at sample 0, ticks per sample) of the next advance
        self.exact_bpm = None  # the exact tempo of the whole BPM of the pattern manager
        self.held = None       # place in the pattern at the last stop
        self._reset_state()

    # ------------------------------------------------------------------ control
    def _reset_state(self):
        self.clock = 0              # swung clock ticks
        self.frac = 0.0
        self.lead = 0               # samples before the first block starts
        self.block_pos = BLOCK      # position inside the current 64-sample block
        self.block_events: List[Event] = []
        self.split = 480
        self.step_index = -1        # step of the playing pattern last fired
        self.step_tick = 0          # pattern tick of that step
        self.next_step_tick = 0
        self.fill_vel = {}          # channel -> current fill velocity (float)
        self.sub_ticks = []         # pending (tick, channel, velocity) sub-step hits
        self.waiting = True         # the first block has not been made
        self.fired = False          # a step has been fired since the start

    def start(self, pattern_index: Optional[int] = None, synth_clock: int = 0):
        """Start playback; the first step lands on the next 4-sample boundary."""
        if pattern_index is not None:
            self.pm.start_playback(pattern_index)
        self._reset_state()
        self.lead = (-synth_clock) % 4
        self.running = True

    def stop(self):
        self.held = self._place()
        self.running = False
        self._reset_state()

    _PLACE = ('clock', 'split', 'step_index', 'step_tick', 'next_step_tick')

    def _place(self):
        return {name: getattr(self, name) for name in self._PLACE}

    def resume(self):
        """After start(): go on from the place of the last stop, if any.
        Returns the clock tick of that place, or None."""
        if self.held is None:
            return None
        self.__dict__.update(self.held)
        return self.clock

    def locate(self, tick: int):
        """After start(): go to clock tick `tick` of the song, where the playing
        pattern (or its whole chain) repeats from tick 0."""
        pm = self.pm
        self.clock = tick
        self.split = self._swing_split()
        pair, pos = tick // PAIR_TICKS * PAIR_TICKS, tick % PAIR_TICKS
        if pos < self.split:
            pos = pos * 480 // self.split
        else:
            pos = (pos - self.split) * 480 // (PAIR_TICKS - self.split) + 480
        step = -(-(pair + pos) // self.step_ticks)
        self.next_step_tick = step * self.step_ticks
        chain = pm.get_chain_patterns(pm.playing_pattern_index)
        step %= sum(pm.patterns[i].length for i in chain)
        for index in chain:
            if step < pm.patterns[index].length:
                break
            step -= pm.patterns[index].length
        pm.playing_pattern_index = index
        pm.play_position = max(0, step - 1)
        self.step_index = step - 1

    def take_over(self, other: 'StepSequencer'):
        """Go on where another sequencer is (one at another sample rate)."""
        self.running, self.waiting, self.fired = other.running, other.waiting, other.fired
        self.fill_vel, self.sub_ticks = dict(other.fill_vel), list(other.sub_ticks)
        self.held, self.exact_bpm = other.held, other.exact_bpm
        self.__dict__.update(other._place())

    @property
    def position(self) -> float:
        """Clock tick of the next sample (to within a 64-sample block)."""
        return self.clock + self.frac

    # ------------------------------------------------------------------ helpers
    @property
    def step_ticks(self) -> int:
        return STEP_TICKS.get(self.pm.step_rate, 480)

    def _fill_ticks(self) -> int:
        return max(1, int(round(self.step_ticks / max(float(self.pm.fill_rate), 1.0))))

    def _fire_step(self, tick: int, out: list):
        """Advance to the next step at pattern tick `tick` and emit its hits."""
        pm = self.pm
        self.fired = True
        if self.step_index >= 0:
            self.step_index += 1
            if self.step_index >= pm.get_playing_pattern().length:
                pm.advance_to_next_pattern()
                self.step_index = 0
        else:
            self.step_index = 0
        pm.play_position = self.step_index
        self.step_tick = tick
        pattern = pm.get_playing_pattern()
        step_ticks = self.step_ticks
        new_fill = {}
        for ch in range(pm.num_channels):
            channel = pattern.get_channel(ch)
            if channel is None:
                continue
            step = channel.get_step(self.step_index)
            if not step.trigger:
                continue
            prob = getattr(step, 'probability', 100)
            if prob < 100 and self.rng.randint(1, 100) > prob:
                continue
            vel = step.hit_velocity()
            subs = getattr(step, 'substeps', '') or ''
            if subs:
                n = len(subs)
                for i, mark in enumerate(subs):
                    if mark in 'oO':
                        if i == 0:
                            out.append((ch, vel))
                        else:
                            self.sub_ticks.append((tick + (i * step_ticks) // n, ch, vel))
            else:
                out.append((ch, vel))
            if step.fill:
                new_fill[ch] = float(vel)
        self.fill_vel = new_fill
        self.next_step_tick = tick + step_ticks

    def _events_in(self, p0: int, p1: int):
        """Yield (tick, [(ch, vel)...]) for pattern ticks in [p0, p1)."""
        k = p0
        fill_ticks = self._fill_ticks()
        while k < p1:
            cands = [self.next_step_tick]
            if self.fill_vel:
                rel = k - self.step_tick
                nf = self.step_tick + max(1, -(-rel // fill_ticks)) * fill_ticks
                if nf < self.next_step_tick:
                    cands.append(nf)
            cands.extend(t for t, _, _ in self.sub_ticks)
            t = min(c for c in cands if c >= k) if any(c >= k for c in cands) else p1
            if t >= p1:
                return
            hits = []
            if t == self.next_step_tick:
                self._fire_step(t, hits)
            elif self.fill_vel and (t - self.step_tick) % fill_ticks == 0:
                dec = 64.0 / max(float(self.pm.fill_rate), 1.0)
                for ch in list(self.fill_vel):
                    self.fill_vel[ch] -= dec
                    v = int(self.fill_vel[ch])
                    if v > 0:
                        hits.append((ch, v))
            due = [s for s in self.sub_ticks if s[0] == t]
            if due:
                self.sub_ticks = [s for s in self.sub_ticks if s[0] != t]
                hits.extend((ch, v) for _, ch, v in due)
            if hits:
                yield t, hits
            k = t + 1

    def _block_ticks(self, offset: int) -> float:
        """Clock ticks of the 64-sample block at sample `offset` of this advance."""
        if self.line is None:
            tempo = float(self.pm.bpm)
            if self.exact_bpm is not None and abs(self.exact_bpm - tempo) < 1.0:
                tempo = self.exact_bpm  # else the tempo was changed since
            return self._inv_sr * tempo * 32.0 * BLOCK
        start, per_sample = self.line
        nominal = per_sample * BLOCK
        error = start + per_sample * offset - self.position  # ticks behind the line
        if error > MAX_ERROR_TICKS and self.fired:
            behind = int(error)
            self._run_ticks(behind)  # the hits missed meanwhile are not played
            error -= behind
        elif error < -MAX_ERROR_TICKS:
            return 0.0
        return min(max(nominal + error, 0.5 * nominal), 2.0 * nominal)

    def _swing_split(self) -> int:
        swing = min(max(float(self.pm.swing), 0.0), 1.0)
        return int(swing * 240.0 + 480.0 + 0.5)

    def _make_block(self, offset: int = 0):
        """Compute the events of the next 64-sample block (offsets within the block)."""
        self.block_events = []
        if not (self.running and self.pm.is_playing):
            return
        d = self._block_ticks(offset) + self.frac
        nt = int(d)
        self.frac = d - nt
        self.block_events = self._run_ticks(nt)

    def _run_ticks(self, nt: int) -> List[Event]:
        """Move the clock `nt` ticks on; the events, spread over one block."""
        events: List[Event] = []
        if nt <= 0:
            return events
        t0 = self.clock
        t1 = t0 + nt
        self.clock = t1
        t = t0
        s_start = 0
        while t < t1:
            pair = t // PAIR_TICKS
            ps = pair * PAIR_TICKS
            if t == ps:
                self.split = self._swing_split()
            split = self.split
            pos = t - ps
            remain = t1 - t
            if pos < split:
                seg = min(remain, ps + split - t)
                p0 = ps + (pos * 480) // split
                p1 = ps + ((seg + pos) * 480) // split
            else:
                seg = min(remain, ps + PAIR_TICKS - t)
                p0 = ((pos - split) * 480) // (PAIR_TICKS - split) + 480 + ps
                p1 = ps + 480 + ((seg + pos - split) * 480) // (PAIR_TICKS - split)
            s_cnt = ((seg + t - t0) * BLOCK) // nt - s_start
            if p1 > p0:
                for k, hits in self._events_in(p0, p1):
                    off = s_start + ((k - p0) * s_cnt) // (p1 - p0)
                    off -= off % 4
                    for ch, vel in hits:
                        events.append((off, ch, vel))
            s_start += s_cnt
            t += seg
        return events

    # ------------------------------------------------------------------ main
    def advance(self, num_samples: int) -> List[Event]:
        """Advance by `num_samples`; returns events with offsets inside that span."""
        out: List[Event] = []
        if not self.running:
            return out
        pos = 0
        if self.waiting:
            pos = self.lead
            if self.line is not None:  # wait for the external clock to get here
                start, per_sample = self.line
                wait = (self.position - start) / per_sample
                pos += 4 * max(0, round((wait - pos) / 4))
            if pos >= num_samples:
                self.lead = (self.lead - num_samples) % 4
                return out
            self.waiting = False
        while pos < num_samples:
            if self.block_pos >= BLOCK:
                self._make_block(pos)
                self.block_pos = 0
            take = min(BLOCK - self.block_pos, num_samples - pos)
            for off, ch, vel in self.block_events:
                if self.block_pos <= off < self.block_pos + take:
                    out.append((pos + off - self.block_pos, ch, vel))
            self.block_pos += take
            pos += take
        out.sort()
        return out
