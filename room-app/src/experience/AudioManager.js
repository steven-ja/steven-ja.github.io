import { Howl } from 'howler';

/**
 * Safari/iOS-safe AudioManager:
 * - Quiet (muted) by default until the visitor toggles the HUD sound button
 * - Plays a relaxing, futuristic procedural ambient soundtrack:
 *   1) Warm evolving space-ambient pad progression (Dm9 -> Bbmaj7 -> Fmaj9 -> C6/9)
 *   2) Crystalline shimmering pentatonic/Lydian arpeggio melody through stereo ping-pong echo
 *   3) Soft grounded sub-bass pulse
 * - Synthesizes crisp sci-fi UI hover ticks, modal chimes, and electric guitar Em9 strums
 * - Also supports loading a custom local MP3 track via Howler.js if desired
 */
export class AudioManager {
  constructor() {
    this.muted = true;
    this.ctx = null;
    this.musicBus = null;
    this.delayLeft = null;
    this.delayRight = null;
    this.melodyTimer = null;
    this.padTimer = null;
    this.chordIndex = 0;
    this.stepIndex = 0;
    this.activeOscs = new Set();
    this.customHowl = null;

    // Lush relaxing futuristic progression (frequencies in Hz)
    this.chords = [
      // Dm9: D3, F3, A3, C4, E4
      { root: 73.42, pad: [146.83, 220.0, 261.63, 329.63], arp: [587.33, 659.25, 880.0, 523.25, 659.25, 783.99] },
      // Bbmaj7#11: Bb2, D3, F3, A3, E4
      { root: 58.27, pad: [116.54, 174.61, 220.0, 329.63], arp: [587.33, 698.46, 880.0, 659.25, 587.33, 523.25] },
      // Fmaj9: F2, C3, E3, G3, A3
      { root: 87.31, pad: [174.61, 261.63, 329.63, 392.0], arp: [659.25, 783.99, 1046.5, 880.0, 659.25, 523.25] },
      // C6/9: C3, G3, A3, D4, E4
      { root: 65.41, pad: [130.81, 196.0, 220.0, 293.66], arp: [523.25, 659.25, 783.99, 880.0, 659.25, 587.33] },
    ];
  }

  _ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  async toggleMute() {
    this.muted = !this.muted;
    if (!this.muted) {
      this._ensureContext();
      this._startSoundtrack();
    } else {
      this._stopSoundtrack();
    }
    return this.muted;
  }

  _setupMusicBus(ctx) {
    if (this.musicBus) return this.musicBus;

    const master = ctx.createGain();
    master.gain.setValueAtTime(0.0001, ctx.currentTime);
    master.connect(ctx.destination);

    // Stereo ping-pong echo network for futuristic spaciousness
    const delayL = ctx.createDelay(1.2);
    const delayR = ctx.createDelay(1.2);
    delayL.delayTime.value = 0.42;
    delayR.delayTime.value = 0.56;

    const fbL = ctx.createGain();
    const fbR = ctx.createGain();
    fbL.gain.value = 0.34;
    fbR.gain.value = 0.34;

    const wetFilter = ctx.createBiquadFilter();
    wetFilter.type = 'lowpass';
    wetFilter.frequency.value = 2100;

    const panL = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
    const panR = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
    if (panL && panR) {
      panL.pan.value = -0.45;
      panR.pan.value = 0.45;
      delayL.connect(fbL);
      fbL.connect(delayR);
      delayR.connect(fbR);
      fbR.connect(wetFilter);
      wetFilter.connect(delayL);

      delayL.connect(panL);
      delayR.connect(panR);
      panL.connect(master);
      panR.connect(master);
    } else {
      delayL.connect(fbL);
      fbL.connect(wetFilter);
      wetFilter.connect(delayL);
      delayL.connect(master);
    }

    this.musicBus = master;
    this.delayLeft = delayL;
    this.delayRight = delayR;
    return master;
  }

  _startSoundtrack() {
    if (this.customHowl) {
      this.customHowl.play();
      return;
    }

    const ctx = this._ensureContext();
    if (!ctx) return;

    const bus = this._setupMusicBus(ctx);
    const now = ctx.currentTime;
    bus.gain.cancelScheduledValues(now);
    bus.gain.setValueAtTime(Math.max(bus.gain.value, 0.0001), now);
    bus.gain.exponentialRampToValueAtTime(0.85, now + 1.4);

    if (this.padTimer || this.melodyTimer) return;

    this.chordIndex = 0;
    this.stepIndex = 0;

    // Trigger opening chord immediately, then progress every 6.4 seconds
    this._triggerPadChord();
    this.padTimer = setInterval(() => {
      if (this.muted) return;
      this.chordIndex = (this.chordIndex + 1) % this.chords.length;
      this._triggerPadChord();
    }, 6400);

    // Gentle crystalline melody pulses every 800ms with organic breathing rests
    setTimeout(() => {
      if (this.muted) return;
      this._triggerMelodyNote();
      this.melodyTimer = setInterval(() => {
        if (this.muted) return;
        this._triggerMelodyNote();
      }, 800);
    }, 500);
  }

  _triggerPadChord() {
    const ctx = this.ctx;
    if (!ctx || !this.musicBus || this.muted) return;

    const chord = this.chords[this.chordIndex];
    const now = ctx.currentTime;
    const duration = 7.4;

    // Filter sweeps gently upward and back down like a breathing horizon
    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(340, now);
    filter.frequency.exponentialRampToValueAtTime(920, now + 3.0);
    filter.frequency.exponentialRampToValueAtTime(380, now + duration);
    filter.Q.value = 0.8;
    filter.connect(this.musicBus);

    // Soft detuned warm pad voices
    chord.pad.forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = idx % 2 === 0 ? 'sine' : 'triangle';
      osc.frequency.setValueAtTime(freq, now);
      osc.detune.setValueAtTime((idx - 1.5) * 4.5, now);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.032, now + 2.1);
      gain.gain.linearRampToValueAtTime(0.024, now + 4.8);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

      osc.connect(gain);
      gain.connect(filter);

      this.activeOscs.add(osc);
      osc.onended = () => this.activeOscs.delete(osc);
      osc.start(now);
      osc.stop(now + duration + 0.1);
    });

    // Soft warm sub-bass root foundation
    const subOsc = ctx.createOscillator();
    const subGain = ctx.createGain();
    subOsc.type = 'sine';
    subOsc.frequency.setValueAtTime(chord.root, now);
    subGain.gain.setValueAtTime(0.0001, now);
    subGain.gain.linearRampToValueAtTime(0.048, now + 1.5);
    subGain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    subOsc.connect(subGain);
    subGain.connect(this.musicBus);
    this.activeOscs.add(subOsc);
    subOsc.onended = () => this.activeOscs.delete(subOsc);
    subOsc.start(now);
    subOsc.stop(now + duration + 0.1);
  }

  _triggerMelodyNote() {
    const ctx = this.ctx;
    if (!ctx || !this.musicBus || this.muted) return;

    // 8-beat phrase with natural rests on beats 3 & 7 for a calm, unhurried melody
    const beat = this.stepIndex % 8;
    this.stepIndex += 1;
    if (beat === 3 || beat === 7) return;

    const chord = this.chords[this.chordIndex];
    const arpIdx = (beat + Math.floor(this.stepIndex / 8)) % chord.arp.length;
    const freq = chord.arp[arpIdx];
    const now = ctx.currentTime;

    // Crystalline futuristic glass-bell tone (fundamental sine + soft 2nd harmonic)
    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    const env = ctx.createGain();
    const shimmer = ctx.createGain();

    osc1.type = 'sine';
    osc1.frequency.setValueAtTime(freq, now);

    osc2.type = 'triangle';
    osc2.frequency.setValueAtTime(freq * 2, now);
    shimmer.gain.value = 0.16;

    const peak = beat === 0 ? 0.044 : 0.032;
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(peak, now + 0.035);
    env.gain.exponentialRampToValueAtTime(0.0001, now + 1.9);

    osc1.connect(env);
    osc2.connect(shimmer);
    shimmer.connect(env);

    // Dry + stereo ping-pong echo send
    env.connect(this.musicBus);
    if (this.delayLeft && this.delayRight) {
      env.connect(beat % 2 === 0 ? this.delayLeft : this.delayRight);
    }

    this.activeOscs.add(osc1);
    this.activeOscs.add(osc2);
    osc1.onended = () => this.activeOscs.delete(osc1);
    osc2.onended = () => this.activeOscs.delete(osc2);

    osc1.start(now);
    osc2.start(now);
    osc1.stop(now + 2.0);
    osc2.stop(now + 2.0);
  }

  _stopSoundtrack() {
    if (this.customHowl) {
      this.customHowl.pause();
    }
    if (this.padTimer) {
      clearInterval(this.padTimer);
      this.padTimer = null;
    }
    if (this.melodyTimer) {
      clearInterval(this.melodyTimer);
      this.melodyTimer = null;
    }
    if (!this.ctx || !this.musicBus) return;
    const now = this.ctx.currentTime;
    try {
      this.musicBus.gain.cancelScheduledValues(now);
      this.musicBus.gain.setValueAtTime(Math.max(this.musicBus.gain.value, 0.0001), now);
      this.musicBus.gain.exponentialRampToValueAtTime(0.0001, now + 0.45);
    } catch {
      // ignore
    }
    const oscs = Array.from(this.activeOscs);
    this.activeOscs.clear();
    setTimeout(() => {
      oscs.forEach((o) => {
        try {
          o.stop();
          o.disconnect();
        } catch {
          // ignore
        }
      });
    }, 520);
  }

  /** Optional hook if user wants to load a local MP3 via Howler */
  loadCustomTrack(mp3Url) {
    this.customHowl = new Howl({
      src: [mp3Url],
      loop: true,
      volume: 0.28,
    });
  }

  playHoverTick() {
    if (this.muted) return;
    const ctx = this._ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(720, now);
    osc.frequency.exponentialRampToValueAtTime(980, now + 0.045);

    gain.gain.setValueAtTime(0.032, now);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.06);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.065);
  }

  playChime() {
    if (this.muted) return;
    const ctx = this._ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    [523.25, 659.25, 783.99].forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, now + idx * 0.045);

      gain.gain.setValueAtTime(0.04, now + idx * 0.045);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.045 + 0.28);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + idx * 0.045);
      osc.stop(now + idx * 0.045 + 0.3);
    });
  }

  playGuitarStrum() {
    if (this.muted) return;
    const ctx = this._ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const notes = [164.81, 246.94, 293.66, 369.99, 493.88];
    notes.forEach((freq, idx) => {
      const t0 = now + idx * 0.035;
      const osc = ctx.createOscillator();
      const filter = ctx.createBiquadFilter();
      const gain = ctx.createGain();

      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, t0);

      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(2200, t0);
      filter.frequency.exponentialRampToValueAtTime(480, t0 + 0.55);

      gain.gain.setValueAtTime(0.035, t0);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.65);

      osc.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t0);
      osc.stop(t0 + 0.7);
    });
  }
}
