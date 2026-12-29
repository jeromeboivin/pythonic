"""
A simulated MIDI clock master and sound card, for tests of the external sync.

The rig runs one simulated clock: MIDI messages arrive on it (with jitter if
asked), audio callbacks run on it, and each sequencer hit is noted with the
time it would leave the sound card. Nothing sleeps.
"""

import random

from tests.fake_midi import message

PPQN = 24


class SimClock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class SyncRig:
    """Drives an AppCore made with ``clock=rig.clock`` and the fake backends."""

    def __init__(self, seed=1, latency=0.0, midi_jitter=0.0, audio_jitter=0.0):
        self.clock = SimClock()
        self.rng = random.Random(seed)
        self.latency = latency
        self.midi_jitter = midi_jitter
        self.audio_jitter = audio_jitter
        self.messages = []  # (arrival time, message), in order
        self.hits = []      # (time heard, channel, velocity)

    def attach(self, core, backend, midi):
        self.core, self.stream, self.port = core, backend.stream, midi.port
        core.audio.enable_sample_dropping = False  # it depends on the real time
        self.clock.t += 10.0  # the blocks pulled so far ran at one frozen time
        self.stream_t = self.clock.t
        self._block_t = self.stream_t
        self._wrap()
        return self

    def _wrap(self):
        """Note the events the audio engine hands to the synth."""
        synth = self.core.synth
        process = synth.process_audio_events

        def recording(frames, events):
            self.hits += [(self._block_t + self.latency + offset / synth.sr, ch, vel)
                          for offset, ch, vel in events]
            return process(frames, events)
        synth.process_audio_events = recording

    # ------------------------------------------------------------------ the master
    def send_at(self, t, kind, **fields):
        self.messages.append((t, message(kind, **fields)))

    def clocks(self, t, bpm, count):
        """`count` clocks from time t at `bpm`; returns the time of the next one."""
        period = 60.0 / (bpm * PPQN)
        for i in range(count):
            late = min(self.rng.expovariate(1.0 / self.midi_jitter), 6 * self.midi_jitter) \
                if self.midi_jitter else 0.0
            self.send_at(t + i * period + late, 'clock')
        return t + count * period

    # ------------------------------------------------------------------ the sound card
    def run(self, until):
        """Deliver messages and pull audio blocks until the simulated time `until`."""
        self.messages.sort(key=lambda item: item[0])
        period = self.stream.blocksize / self.stream.samplerate
        while self.stream_t < until:
            late = self.rng.uniform(0.0, self.audio_jitter)
            now = self.stream_t + late
            self._deliver(now)
            self.clock.t = max(self.clock.t, now)
            self._block_t = self.stream_t
            self.stream.pull()
            self.stream_t += period
        return self

    def _deliver(self, now):
        while self.messages and self.messages[0][0] <= now:
            t, msg = self.messages.pop(0)
            self.clock.t = max(self.clock.t, t)
            self.port.send(msg)
            self.core.midi.sync()

    # ------------------------------------------------------------------ measures
    def errors_ms(self, downbeat, bpm, since=0.0, until=1e9, steps_per_beat=4):
        """(step, offset in ms) of the hits heard between two times, against the
        nearest step of a grid that starts at `downbeat`."""
        step = 60.0 / bpm / steps_per_beat
        found = []
        for t, _ch, _vel in self.hits:
            if since <= t < until:
                index = round((t - downbeat) / step)
                found.append((index, (t - downbeat - index * step) * 1000.0))
        return found
