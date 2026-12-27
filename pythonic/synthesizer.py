"""
Main Synthesizer for Pythonic
Manages 8 drum channels with audio output
"""

import numpy as np
from typing import Optional, List
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from .drum_channel import DrumChannel
from .oscillator import WaveformType, PitchModMode
from .noise import NoiseFilterMode, NoiseEnvelopeMode
from .lfo import ModTarget
from .voice import METAL_DEFAULTS, PARTIALS_DEFAULTS, OSC2_DEFAULTS, TAIL_DEFAULTS, CLICK_DEFAULTS


def _render_channel_audio(channel: DrumChannel, num_samples: int, actions=None):
    """Render one channel block, applying its (offset, velocity) actions on the way.

    A velocity of None is a choke.  Without actions the block is rendered in one call.
    """
    if not actions:
        return channel, channel.process(num_samples)
    out = np.empty((num_samples, 2), dtype=np.float32)
    pos = 0
    for offset, velocity in actions:
        if offset > pos:
            out[pos:offset] = channel.process(offset - pos)
            pos = offset
        if velocity is None:
            channel.choke()
        else:
            channel.trigger(velocity)
    if pos < num_samples:
        out[pos:] = channel.process(num_samples - pos)
    return channel, out


class PythonicSynthesizer:
    """
    Main synthesizer class managing 8 drum channels
    """
    
    NUM_CHANNELS = 8
    
    def __init__(self, sample_rate: int = 44100, *,
                 parallel_channel_processing: bool = False):
        self.sr = sample_rate
        
        # Create 8 drum channels
        self.channels: List[DrumChannel] = [
            DrumChannel(i, sample_rate) for i in range(self.NUM_CHANNELS)
        ]
        
        # Back-reference so channels can reach global params (master volume, morph)
        for channel in self.channels:
            channel._synthesizer = self
        
        # Master output
        self.master_volume_db = 0.0  # -inf to +10 dB
        self._master_gain_linear = 1.0
        
        # Current BPM (read by channel LFOs for tempo sync)
        self._bpm = 120.0

        # Morph manager moved by LFO/pump MORPH modulation (see set_morph_manager)
        self._morph_manager = None
        
        # Pre-allocate buffers to avoid allocations in process_audio
        self._output_buffer = np.zeros((4096, 2), dtype=np.float32)
        self._bus_a_buffer = np.zeros((4096, 2), dtype=np.float32)
        self._bus_b_buffer = np.zeros((4096, 2), dtype=np.float32)
        
        # Preview overlays are rendered off the audio callback and mixed here.
        self._preview_source = None

        # Channel parallelism is only enabled for non-real-time renderers.
        self.parallel_channel_processing = parallel_channel_processing
        self._thread_pool = None
        if self.parallel_channel_processing:
            self._thread_pool = ThreadPoolExecutor(
                max_workers=self.NUM_CHANNELS,
                thread_name_prefix="audio_",
            )
        
        # Current state
        self.selected_channel = 0
        self.mono = False  # Mono output mode
        
        # Program bank (16 slots, 1-indexed for display)
        self.NUM_PROGRAMS = 16
        self._programs = [None] * self.NUM_PROGRAMS  # None = empty slot
        self._current_program = 0  # 0-indexed (displayed as 1-16)
        
        # Choke group tracking
        self._choke_group: List[int] = []

        # Sample clock (samples rendered) and per-channel trigger stamps, used
        # for choke priority: when two choked channels trigger at the same
        # time, only the lower channel number is heard.
        self.sample_clock = 0
        self._trigger_clock = [-1] * self.NUM_CHANNELS
        
        # Initialize with factory presets
        self._init_factory_sounds()
    
    def _init_factory_sounds(self):
        """Initialize channels with basic drum sounds"""
        # Channel 0: Kick
        self.channels[0].name = "Kick"
        self.channels[0].set_osc_frequency(55.0)
        self.channels[0].set_osc_waveform(WaveformType.SINE)
        self.channels[0].set_pitch_mod_mode(PitchModMode.DECAYING)
        self.channels[0].set_pitch_mod_amount(36.0)
        self.channels[0].set_pitch_mod_rate(80.0)
        self.channels[0].set_osc_decay(500.0)
        self.channels[0].set_noise_decay(50.0)
        self.channels[0].osc_noise_mix = 0.9
        self.channels[0].distortion = 0.15
        
        # Channel 1: Snare
        self.channels[1].name = "Snare"
        self.channels[1].set_osc_frequency(180.0)
        self.channels[1].set_osc_waveform(WaveformType.TRIANGLE)
        self.channels[1].set_pitch_mod_mode(PitchModMode.DECAYING)
        self.channels[1].set_pitch_mod_amount(12.0)
        self.channels[1].set_pitch_mod_rate(50.0)
        self.channels[1].set_osc_decay(150.0)
        self.channels[1].set_noise_filter_mode(NoiseFilterMode.BAND_PASS)
        self.channels[1].set_noise_filter_freq(2500.0)
        self.channels[1].set_noise_filter_q(2.0)
        self.channels[1].set_noise_decay(180.0)
        self.channels[1].osc_noise_mix = 0.35
        self.channels[1].distortion = 0.2
        
        # Channel 2: Closed Hi-Hat
        self.channels[2].name = "Closed HH"
        self.channels[2].set_osc_frequency(400.0)
        self.channels[2].set_osc_waveform(WaveformType.SAWTOOTH)
        self.channels[2].set_pitch_mod_mode(PitchModMode.RANDOM)
        self.channels[2].set_pitch_mod_amount(2000.0)
        self.channels[2].set_pitch_mod_rate(8000.0)
        self.channels[2].set_osc_decay(60.0)
        self.channels[2].set_noise_filter_mode(NoiseFilterMode.HIGH_PASS)
        self.channels[2].set_noise_filter_freq(6000.0)
        self.channels[2].set_noise_decay(60.0)
        self.channels[2].osc_noise_mix = 0.2
        self.channels[2].choke_enabled = True
        
        # Channel 3: Open Hi-Hat
        self.channels[3].name = "Open HH"
        self.channels[3].set_osc_frequency(400.0)
        self.channels[3].set_osc_waveform(WaveformType.SAWTOOTH)
        self.channels[3].set_pitch_mod_mode(PitchModMode.RANDOM)
        self.channels[3].set_pitch_mod_amount(2000.0)
        self.channels[3].set_pitch_mod_rate(8000.0)
        self.channels[3].set_osc_decay(400.0)
        self.channels[3].set_noise_filter_mode(NoiseFilterMode.HIGH_PASS)
        self.channels[3].set_noise_filter_freq(5000.0)
        self.channels[3].set_noise_stereo(True)
        self.channels[3].set_noise_decay(350.0)
        self.channels[3].osc_noise_mix = 0.15
        self.channels[3].choke_enabled = True
        
        # Channel 4: Tom High
        self.channels[4].name = "Tom Hi"
        self.channels[4].set_osc_frequency(200.0)
        self.channels[4].set_osc_waveform(WaveformType.SINE)
        self.channels[4].set_pitch_mod_mode(PitchModMode.DECAYING)
        self.channels[4].set_pitch_mod_amount(18.0)
        self.channels[4].set_pitch_mod_rate(60.0)
        self.channels[4].set_osc_decay(250.0)
        self.channels[4].set_noise_decay(40.0)
        self.channels[4].osc_noise_mix = 0.85
        
        # Channel 5: Tom Low
        self.channels[5].name = "Tom Lo"
        self.channels[5].set_osc_frequency(120.0)
        self.channels[5].set_osc_waveform(WaveformType.SINE)
        self.channels[5].set_pitch_mod_mode(PitchModMode.DECAYING)
        self.channels[5].set_pitch_mod_amount(18.0)
        self.channels[5].set_pitch_mod_rate(70.0)
        self.channels[5].set_osc_decay(300.0)
        self.channels[5].set_noise_decay(50.0)
        self.channels[5].osc_noise_mix = 0.85
        
        # Channel 6: Clap
        self.channels[6].name = "Clap"
        self.channels[6].set_osc_frequency(1000.0)
        self.channels[6].set_osc_waveform(WaveformType.TRIANGLE)
        self.channels[6].set_osc_decay(20.0)
        self.channels[6].set_noise_filter_mode(NoiseFilterMode.BAND_PASS)
        self.channels[6].set_noise_filter_freq(1500.0)
        self.channels[6].set_noise_filter_q(3.0)
        self.channels[6].set_noise_envelope_mode(NoiseEnvelopeMode.MODULATED)
        self.channels[6].set_noise_decay(50.0)  # Mod frequency
        self.channels[6].osc_noise_mix = 0.1
        
        # Channel 7: Rim/Click
        self.channels[7].name = "Rim"
        self.channels[7].set_osc_frequency(800.0)
        self.channels[7].set_osc_waveform(WaveformType.TRIANGLE)
        self.channels[7].set_pitch_mod_mode(PitchModMode.DECAYING)
        self.channels[7].set_pitch_mod_amount(-24.0)
        self.channels[7].set_pitch_mod_rate(10.0)
        self.channels[7].set_osc_decay(40.0)
        self.channels[7].set_noise_filter_mode(NoiseFilterMode.HIGH_PASS)
        self.channels[7].set_noise_filter_freq(3000.0)
        self.channels[7].set_noise_decay(30.0)
        self.channels[7].osc_noise_mix = 0.6
        self.channels[7].eq_frequency = 2000.0
        self.channels[7].eq_gain_db = 6.0
    
    def trigger_drum(self, channel_idx: int, velocity: int = 127):
        """
        Trigger a drum on the specified channel
        
        Args:
            channel_idx: Channel index (0-7)
            velocity: MIDI velocity (0-127)
        """
        if 0 <= channel_idx < self.NUM_CHANNELS:
            channel = self.channels[channel_idx]
            
            # Handle choke groups
            if channel.choke_enabled:
                for i in range(channel_idx):
                    if (self.channels[i].choke_enabled
                            and self._trigger_clock[i] == self.sample_clock):
                        return  # a lower choked channel wins this instant
                self._apply_choke(channel_idx)
            
            self._trigger_clock[channel_idx] = self.sample_clock
            channel.trigger(velocity)
    
    def _apply_choke(self, triggering_channel: int):
        """Fade out (10 ms) the other choke-enabled channels."""
        for i, channel in enumerate(self.channels):
            if i != triggering_channel and channel.choke_enabled:
                channel.choke()

    def process_audio_events(self, num_samples: int, events) -> np.ndarray:
        """Render `num_samples`, triggering (offset, channel, velocity) events sample-accurately.

        Only the channels that receive a trigger or a choke are split at the event
        offsets; every other channel renders the whole block in one call.
        """
        start = self.sample_clock
        actions = {}
        for offset, channel_idx, velocity in sorted(events):
            if not 0 <= channel_idx < self.NUM_CHANNELS:
                continue
            offset = max(0, min(num_samples, int(offset)))
            if self.channels[channel_idx].choke_enabled:
                if any(self.channels[i].choke_enabled and self._trigger_clock[i] == start + offset
                       for i in range(channel_idx)):
                    continue  # a lower choked channel wins this instant
                for i, other in enumerate(self.channels):
                    if i != channel_idx and other.choke_enabled:
                        actions.setdefault(i, []).append((offset, None))
            self._trigger_clock[channel_idx] = start + offset
            actions.setdefault(channel_idx, []).append((offset, velocity))
        # process_audio returns a view of a reused buffer; callers keep the blocks
        return self.process_audio(num_samples, actions).copy()

    def process_audio(self, num_samples: int, actions=None) -> np.ndarray:
        """
        Generate audio from all channels with A/B sub-mix routing.
        
        Channels assigned to output 'A' are summed into bus A,
        channels assigned to 'B' into bus B. Both buses are then
        combined into the final stereo output before master volume
        and clipping are applied.
        
        Args:
            num_samples: Number of samples to generate
            actions: Optional {channel: [(offset, velocity or None for a choke)]}
                applied sample-accurately inside the block
            
        Returns:
            Stereo audio array [num_samples, 2]
        """
        # Use pre-allocated buffers or create if needed
        if num_samples <= len(self._output_buffer):
            output = self._output_buffer[:num_samples]
            bus_a = self._bus_a_buffer[:num_samples]
            bus_b = self._bus_b_buffer[:num_samples]
            output.fill(0)
            bus_a.fill(0)
            bus_b.fill(0)
        else:
            output = np.zeros((num_samples, 2), dtype=np.float32)
            bus_a = np.zeros((num_samples, 2), dtype=np.float32)
            bus_b = np.zeros((num_samples, 2), dtype=np.float32)
        
        preview_source = self._preview_source

        # Build the active channel list once so the render path can stay lean.
        # Idle channels still advance their voice clock (4-sample trigger grid).
        actions = actions or {}
        active_channels = []
        active_actions = []
        for i, channel in enumerate(self.channels):
            if i in actions or (channel.is_active and not channel.muted):
                active_channels.append(channel)
                active_actions.append(actions.get(i))
            else:
                channel.voice.idle(num_samples)
        self.sample_clock += num_samples

        if not active_channels and preview_source is None:
            return output

        # Pre-render: apply MORPH offset (uses previous block's values)
        _morph_offset = 0.0
        _saved_morph = None
        if self._morph_manager is not None:
            for channel in self.channels:
                offsets = channel._global_mod_offsets
                if offsets and ModTarget.MORPH in offsets:
                    _morph_offset += offsets[ModTarget.MORPH]
            if _morph_offset != 0.0:
                _saved_morph = self._morph_manager._position
                self._morph_manager.set_position(
                    max(0.0, min(1.0, _saved_morph + _morph_offset)))

        if active_channels:
            if (self.parallel_channel_processing and self._thread_pool is not None
                    and len(active_channels) > 1 and num_samples >= 512):
                rendered_channels = self._thread_pool.map(
                    _render_channel_audio,
                    active_channels,
                    repeat(num_samples),
                    active_actions,
                )
            else:
                rendered_channels = (
                    _render_channel_audio(channel, num_samples, channel_actions)
                    for channel, channel_actions in zip(active_channels, active_actions)
                )

            for channel, channel_output in rendered_channels:
                if channel.output_pair == 'B':
                    np.add(bus_b, channel_output, out=bus_b)
                else:
                    np.add(bus_a, channel_output, out=bus_a)

            # Combine both buses into the final output
            np.add(bus_a, bus_b, out=output)

        if preview_source is not None:
            preview_audio = preview_source.read(num_samples)
            np.add(output, preview_audio, out=output)

        # Post-render: restore morph position
        if _saved_morph is not None:
            self._morph_manager._position = _saved_morph
            self._morph_manager._apply_interpolation()
        
        # Apply global mod offsets from channel LFOs (MASTER_VOLUME, MORPH)
        _global_vol_offset = 0.0
        for channel in self.channels:
            offsets = channel._global_mod_offsets
            if offsets:
                if ModTarget.MASTER_VOLUME in offsets:
                    _global_vol_offset += offsets[ModTarget.MASTER_VOLUME]
        
        # Apply master volume with global mod offset
        effective_gain = self._master_gain_linear
        if _global_vol_offset != 0.0:
            effective_vol_db = max(-60.0, min(10.0, self.master_volume_db + _global_vol_offset))
            if effective_vol_db <= -60.0:
                effective_gain = 0.0
            else:
                effective_gain = 10.0 ** (effective_vol_db / 20.0)
        
        if effective_gain == 0.0:
            output.fill(0)
            return output
        if effective_gain != 1.0:
            np.multiply(output, effective_gain, out=output)
        
        # Allow peaks up to 1.0
        # Only apply soft clipping if we exceed 1.0 to prevent harsh digital clipping
        # Soft-clip only the samples above 0.9 so everything below stays exact.
        peak = np.max(np.abs(output))
        if peak > 0.9:
            over = np.abs(output) > 0.9
            x = output[over]
            output[over] = np.sign(x) * (0.9 + 0.1 * np.tanh((np.abs(x) - 0.9) / 0.1))
        
        # Mono downmix: average L+R, duplicate to both channels
        if self.mono:
            mono = (output[:, 0] + output[:, 1]) * 0.5
            output[:, 0] = mono
            output[:, 1] = mono
        
        return output
    
    def set_mono(self, mono: bool):
        """Enable/disable mono output mode. Propagates to all channels."""
        self.mono = mono
        for channel in self.channels:
            channel.mono = mono
    
    def select_channel(self, channel_idx: int):
        """Select a channel for editing"""
        if 0 <= channel_idx < self.NUM_CHANNELS:
            self.selected_channel = channel_idx
    
    def get_selected_channel(self) -> DrumChannel:
        """Get the currently selected channel"""
        return self.channels[self.selected_channel]
    
    def set_master_volume(self, volume_db: float):
        """Set master volume in dB"""
        self.master_volume_db = np.clip(volume_db, -60.0, 10.0)
        if self.master_volume_db <= -60.0:
            self._master_gain_linear = 0.0
        elif self.master_volume_db == 0.0:
            self._master_gain_linear = 1.0
        else:
            self._master_gain_linear = 10.0 ** (self.master_volume_db / 20.0)

    def set_preview_source(self, preview_source):
        """Attach a preview renderer that will be mixed into the main output."""
        if self._preview_source is preview_source:
            return

        old_source = self._preview_source
        self._preview_source = preview_source
        if old_source is not None:
            try:
                old_source.stop()
            except Exception:
                pass

    def clear_preview_source(self, preview_source=None):
        """Detach the current preview renderer from the main output."""
        if preview_source is not None and self._preview_source is not preview_source:
            return

        old_source = self._preview_source
        self._preview_source = None
        if old_source is not None:
            try:
                old_source.stop()
            except Exception:
                pass
    
    def set_bpm(self, bpm: float):
        """Set BPM for all channels (for tempo-synced delay effects and LFOs)"""
        self._bpm = bpm
        for channel in self.channels:
            channel.set_bpm(bpm)
    
    def set_parallel_processing(self, enabled: bool):
        """Enable or disable parallel channel processing at runtime."""
        if enabled == self.parallel_channel_processing:
            return
        self.parallel_channel_processing = enabled
        if enabled and self._thread_pool is None:
            self._thread_pool = ThreadPoolExecutor(
                max_workers=self.NUM_CHANNELS,
                thread_name_prefix="audio_",
            )
        elif not enabled and self._thread_pool is not None:
            self._thread_pool.shutdown(wait=True)
            self._thread_pool = None
    
    def cleanup(self):
        """Cleanup thread pool resources (call on shutdown)"""
        self.clear_preview_source()
        if hasattr(self, '_thread_pool'):
            if self._thread_pool is not None:
                self._thread_pool.shutdown(wait=True)
    
    def mute_channel(self, channel_idx: int, muted: bool):
        """Mute or unmute a channel"""
        if 0 <= channel_idx < self.NUM_CHANNELS:
            self.channels[channel_idx].muted = muted
    
    def solo_channel(self, channel_idx: int):
        """Solo a channel (mute all others)"""
        for i, channel in enumerate(self.channels):
            channel.muted = (i != channel_idx)
    
    def unsolo_all(self):
        """Unmute all channels"""
        for channel in self.channels:
            channel.muted = False
    
    # ============== Program Bank ==============
    
    def store_program(self, slot: int):
        """Store the current synth state into a program slot.
        
        Args:
            slot: 0-indexed program slot (0-15)
        """
        if 0 <= slot < self.NUM_PROGRAMS:
            self._programs[slot] = self.get_preset_data()
    
    def recall_program(self, slot: int) -> bool:
        """Recall a program from a slot, loading its state.
        
        Args:
            slot: 0-indexed program slot (0-15)
            
        Returns:
            True if the slot had data and was loaded, False if empty
        """
        if 0 <= slot < self.NUM_PROGRAMS and self._programs[slot] is not None:
            self.load_preset_data(self._programs[slot])
            self._current_program = slot
            return True
        return False
    
    def is_program_occupied(self, slot: int) -> bool:
        """Check if a program slot contains data."""
        return 0 <= slot < self.NUM_PROGRAMS and self._programs[slot] is not None
    
    def get_current_program(self) -> int:
        """Return the 0-indexed current program slot."""
        return self._current_program
    
    def set_morph_manager(self, morph_manager):
        """Let LFO/pump modulation targeting MORPH move this morph manager."""
        self._morph_manager = morph_manager

    def get_programs_data(self) -> dict:
        """Get all program bank data for saving."""
        return {
            'current_program': self._current_program,
            'slots': {
                str(i): prog for i, prog in enumerate(self._programs)
                if prog is not None
            }
        }
    
    def load_programs_data(self, data: dict):
        """Load program bank data from a dictionary."""
        self._current_program = data.get('current_program', 0)
        slots = data.get('slots', {})
        self._programs = [None] * self.NUM_PROGRAMS
        for key, prog in slots.items():
            idx = int(key)
            if 0 <= idx < self.NUM_PROGRAMS:
                self._programs[idx] = prog
    
    # ============== Preset Data ==============
    
    def get_preset_data(self) -> dict:
        """Get all synthesizer data as a dictionary for saving"""
        return {
            'version': '1.0',
            'master_volume_db': self.master_volume_db,
            'channels': [ch.get_parameters() for ch in self.channels]
        }
    
    def load_preset_data(self, data: dict):
        """Load synthesizer data from a dictionary"""
        if 'master_volume_db' in data:
            self.master_volume_db = data['master_volume_db']
        
        if 'channels' in data:
            for i, ch_data in enumerate(data['channels']):
                if i < self.NUM_CHANNELS:
                    # sounds saved before the metal section, oscillator 2, noise tail or partials
                    # section leave it off
                    self.channels[i].set_parameters({'pitch_mod_hold': 0.0, **METAL_DEFAULTS, **OSC2_DEFAULTS,
                                                     **TAIL_DEFAULTS, **CLICK_DEFAULTS,
                                                     **PARTIALS_DEFAULTS, **ch_data})
