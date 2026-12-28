import { Howl } from 'howler';

/**
 * Safari/iOS-safe AudioManager:
 * - Synthesizes crisp sci-fi UI clicks, modal chimes, electric guitar chord plucks,
 *   and an optional soft dark-ambient synth drone via Web Audio API (zero 404s, works offline).
 * - Also exposes Howler.js hook if the user drops a custom `./audio/ambient.mp3` track later.
 */
export class AudioManager {
  constructor() {
    this.muted = true;
    this.ctx = null;
    this.ambientGain = null;
    this.ambientNodes = [];
    this.customHowl = null;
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
      this._startAmbient();
      this.playChime();
    } else {
      this._stopAmbient();
    }
    return this.muted;
  }

  enableAudio() {
    if (!this.muted) return;
    this.muted = false;
    this._ensureContext();
    this._startAmbient();
  }

  _startAmbient() {
    if (this.customHowl) {
      this.customHowl.play();
      return;
    }

    const ctx = this._ensureContext();
    if (!ctx || this.ambientNodes.length > 0) return;

    // Warm midnight-blue ambient synth pad (C2 + G2 + D3 detuned sine/triangle)
    const master = ctx.createGain();
    master.gain.setValueAtTime(0.0001, ctx.currentTime);
    master.gain.exponentialRampToValueAtTime(0.032, ctx.currentTime + 1.4);

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 420;
    filter.connect(master);
    master.connect(ctx.destination);

    const freqs = [65.41, 98.0, 146.83, 196.0];
    this.ambientNodes = freqs.map((f, idx) => {
      const osc = ctx.createOscillator();
      osc.type = idx % 2 === 0 ? 'sine' : 'triangle';
      osc.frequency.value = f + (idx - 1.5) * 0.25;
      osc.connect(filter);
      osc.start();
      return osc;
    });

    this.ambientGain = master;
  }

  _stopAmbient() {
    if (this.customHowl) {
      this.customHowl.pause();
    }
    if (!this.ctx || !this.ambientGain) return;
    const now = this.ctx.currentTime;
    try {
      this.ambientGain.gain.cancelScheduledValues(now);
      this.ambientGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.35);
    } catch {
      // ignore
    }
    const nodes = this.ambientNodes;
    this.ambientNodes = [];
    this.ambientGain = null;
    setTimeout(() => {
      nodes.forEach((n) => {
        try {
          n.stop();
          n.disconnect();
        } catch {
          // ignore
        }
      });
    }, 420);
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

    gain.gain.setValueAtTime(0.035, now);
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

      gain.gain.setValueAtTime(0.045, now + idx * 0.045);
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

    // Clean electric-guitar Em9 arpeggio strum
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

      gain.gain.setValueAtTime(0.038, t0);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.65);

      osc.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t0);
      osc.stop(t0 + 0.7);
    });
  }
}
