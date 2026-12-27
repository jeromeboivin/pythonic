# Pythonic

A synthetic drum machine: eight synthesized drum channels played by a step sequencer, with sounds and patterns saved together.

## Language

**Preset**:
The whole saved document: the sounds of all eight channels and the kit they come from, the patterns, the programs, the morph and the tempo, swing, step rate and fill rate.
_Avoid_: Kit, project, song

**Channel**:
One of the eight drum voices, each with its own sound and its own lane in every pattern.
_Avoid_: Track, instrument, voice

**Drum patch**:
The complete sound of one channel, saved or loaded on its own.
_Avoid_: Drum, sound, instrument preset

**Metal section**:
The optional part of a drum patch for cymbals, hi-hats and cowbells: six square-wave oscillators that run freely, two band-pass filters each with its own Q, drive, decay and level, and a high-pass. It is off while both band levels are 0, and a drum patch saved with it off is the same file as before it existed.
_Avoid_: Metal engine, cymbal mode, metal bank (for the whole section)

**Oscillator 2**:
The optional part of a drum patch for drums that ring at two pitches, such as analog snares and rims: a second oscillator (OSC 2) with its own wave and decay, at a ratio of the pitch of the drum patch's oscillator (oscillator 1, OSC 1), so it follows its pitch modulation and tuning. Its **balance** against oscillator 1 runs from oscillator 1 alone through both at full (50 %) to oscillator 2 alone. It sounds under oscillator 1's envelope, and its decay is never longer than oscillator 1's. It is off while its balance is 0, and a drum patch saved with it off is the same file as before it existed. The PO-32 has no oscillator 2, so a transfer drops it and says so.
_Avoid_: Second tone, tone 2, sub oscillator, overtone

**Noise tail**:
The optional part of a drum patch for claps: a second envelope on the same filtered noise as the noise envelope, decaying from the hit at its own rate and level, so the noise rings on as a room after the bursts, as on the TR-808 clap. It is off while its level is 0, and a drum patch saved with it off is the same file as before it existed. The PO-32 has none, so a transfer drops it and says so.
_Avoid_: Reverb, room, clap tail, second noise envelope

**Click**:
The optional part of a drum patch for the stick or beater at the start of a drum: a short burst of its own white noise through its own band-pass, with a level, a frequency, a Q and a decay from the hit, over the body the oscillator and noise make. It is off while its level is 0, and a drum patch saved with it off is the same file as before it existed. The PO-32 has none, so a transfer drops it and says so. The partials section has its own click, per noise band.
_Avoid_: Transient, attack noise, snap

**Partials section**:
The optional part of a drum patch for hats, cymbals and tambourines fitted to samples: up to 384 decaying partials, each with its frequency, level, decay and phase, plus white noise in 32 bands of 24 or 48 dB an octave (the **band slope**), each with its level and decay and an optional **click** (a second, short level and decay at the hit), an optional rise that fades it in and an optional cut that fades it out. While it is on, a hit starts it instead of the oscillator, noise and metal section, which hold the **classic version** of the same sound for engines without the section. It is off while both its tables are empty, and a drum patch saved with it off is the same file as before it existed.
_Avoid_: Additive engine, resynthesis, sample layer

**Drum type**:
The kind of drum a drum patch is (bass drum, snare, closed hat, ...), guessed from its name. A channel has no fixed drum type: it is whatever its drum patch is, and some drum patches have none.
_Avoid_: Instrument, role, slot

**Program**:
One of sixteen stored sets of the eight channel sounds inside a preset, switched to change all sounds at once. The tkinter interface switches them; the web panel plays kits instead and can write programs as user kits.
_Avoid_: Bank, slot

**Kit**:
The eight channel sounds under a name, kept in the kit library apart from presets: a factory kit (one per drum machine, read-only) or a user kit (a file in the Kits folder). A preset plays one kit; kit 000, the preset kit, is the sounds the preset was loaded with.
_Avoid_: Drum kit, sound set, program

**Edited kit**:
A kit whose channels no longer match the stored kit, shown with `*`. Its edits stay with it for the session when another kit plays, until written.
_Avoid_: Dirty, modified, unsaved

**Write**:
Storing the kit playing as a user kit: over itself, or under a new name (a factory kit or the preset kit always takes a new name).
_Avoid_: Save kit, store, commit

**Kit recall**:
The kit a pattern switches to when it starts playing, or when it is selected while stopped.
_Avoid_: Pattern kit, kit change, kit link

**Drum patch library**:
Every drum patch the INST selector steps through: the factory drum patches, then the drum patch folder's, sorted into categories (BD, SD, TOM, RIM, CLAP, CH, OH, CYM, PERC, FX, OTHER).
_Avoid_: Tone list, browser, sounds

**Factory preset**:
A read-only preset shipped with Pythonic: one per drum machine (505, 606, 626, 707, 727, 808, 909, CR-78), the patterns written for that machine on its factory kit, then one per genre (House, Techno, Fast, Downtempo), up to twelve patterns of that style on one factory kit. Its programs 1 to 12 hold all twelve factory kits, for the tkinter interface. Saved only as another file.
_Avoid_: Demo, template, kit

**Factory drum patch**:
One channel sound of a factory kit ("808 Kick 28"), or one of the other fitted drum patches ("TR-8 Cowbell", "808 Kick 12"), loaded into any channel by name; part of the drum patch library.
_Avoid_: Tone, sample, factory sound

**Pattern**:
One of the twelve step sequences of a preset, A to L: a lane of steps for each channel, 1 to 64 steps long, played in a loop.
_Avoid_: Sequence, bar, loop

**Selected pattern**:
The pattern being edited. It need not be the one sounding.
_Avoid_: Edited pattern, current pattern

**Playing pattern**:
The pattern sounding during playback.
_Avoid_: Current pattern, active pattern

**Chain**:
A run of neighbouring patterns linked in order, say A→B→C, that play one after another and then start again from the first.
_Avoid_: Song, playlist, sequence

**Queued pattern**:
A pattern picked during playback that takes over when the playing pattern ends, ahead of any chain.
_Avoid_: Next pattern, cued pattern

**Page**:
Sixteen steps of a pattern shown on the pads at once: 1-16, 17-32, 33-48 or 49-64.
_Avoid_: Bar, bank

**Matrix**:
A view of the triggers of all eight channels on one page of the selected pattern.
_Avoid_: Grid, overview

**Sound morph**:
A blend of the sounds of all eight channels between the two morph endpoints, set by the morph position.
_Avoid_: Crossfade, scene, snapshot

**Morph endpoint**:
One of the two stored sets of the eight channel sounds, A and B, that the sound morph blends between; saved in the preset. Unlike a program, it is not switched to but blended toward.
_Avoid_: Snapshot, scene, program

**Morph position**:
Where the sound morph sits between endpoint A (0 %) and endpoint B (100 %).
_Avoid_: Morph amount, crossfade

**Morph learn**:
A mode in which changes to the sounds are captured into one morph endpoint, A or B.
_Avoid_: MIDI learn, capture

**Lane**:
One channel's row of steps in a pattern.
_Avoid_: Track, row, step lane

**Step mode**:
Which step property the pads edit: trigger, accent, velocity, fill, probability or substeps.
_Avoid_: Lane mode, lane, layer

**Mute**:
A channel switched off from playback; its steps stay.
_Avoid_: Solo, bypass

**Step rate**:
The note length of one step: 1/8, 1/8T, 1/16, 1/16T or 1/32.
_Avoid_: Resolution, scale, speed

**Fill rate**:
How many hits a fill step plays within the step, 2 to 8.
_Avoid_: Roll rate, ratchet count

**Swing**:
How late the second sixteenth of every eighth note plays, giving a shuffle feel.
_Avoid_: Shuffle, groove

**MIDI learn**:
Mapping a hardware controller to a control by touching the control and then moving the controller.
_Avoid_: Morph learn, assign, map

**Pickup**:
A mapped hardware controller moves its control only once it has reached or crossed the control's current value; after any other change to the value it lets go again until the next crossing.
_Avoid_: Soft takeover, catch, scaling

**Edit all**:
A mode in which a change to any sound parameter of the selected channel is applied to every unmuted channel as well. It does not reach pattern steps.
_Avoid_: Link, gang, global edit

**Step**:
One position in a channel's lane of a pattern, 1 to 64 per pattern. A step holds its trigger, accent, velocity, fill, probability and substeps.
_Avoid_: Beat, tick, note

**Accent**:
A step flag that plays the hit at full strength, whatever the step's velocity.
_Avoid_: Strong beat

**Velocity**:
How hard an unaccented step hits, from 1 to 127.
_Avoid_: Level, volume, dynamics

**Fill**:
A step flag that repeats the hit at the fill rate until the next step, each repeat softer than the last.
_Avoid_: Roll, flam, ratchet

**Probability**:
The chance, from 0 to 100 %, that a triggered step plays on a given pass.
_Avoid_: Chance, likelihood

**Substeps**:
A step split into equal parts, each part either played or silent.
_Avoid_: Ratchet, sub-division, flam
