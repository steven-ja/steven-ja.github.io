import gsap from 'gsap';

/**
 * Futuristic midnight-blue preloader screen modeled on `sooahs-room-folio`.
 * Lets the user enter with sound or muted, unlocking Web Audio cleanly on click.
 */
export class LoadingScreen {
  constructor(rootEl, { authorName, designation, onEnter }) {
    this.rootEl = rootEl;
    this.onEnter = onEnter || (() => {});
    this.isReady = false;
    this.hasEntered = false;

    this.rootEl.innerHTML = `
      <div class="loading-card">
        <div class="loading-eyebrow">QUANTUM STUDIO // 3D PORTFOLIO</div>
        <h1 class="loading-title">${authorName || 'Stefano Giannini'}</h1>
        <p class="loading-subtitle">${designation || 'PhD Physicist • Data Scientist • ML Engineer'}</p>
        <div class="loading-bar-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
          <div class="loading-bar-fill"></div>
        </div>
        <div class="loading-status">INITIALIZING 3D ENVIRONMENT...</div>
        <div class="loading-actions">
          <button type="button" class="btn-enter btn-primary" data-enter-sound="true" disabled>
            <span>Enter Room</span>
            <span class="btn-tag">With Audio</span>
          </button>
          <button type="button" class="btn-enter btn-ghost" data-enter-sound="false" disabled>
            Enter Quietly
          </button>
        </div>
      </div>
    `;

    this.barFill = this.rootEl.querySelector('.loading-bar-fill');
    this.barTrack = this.rootEl.querySelector('.loading-bar-track');
    this.statusEl = this.rootEl.querySelector('.loading-status');
    this.enterButtons = Array.from(this.rootEl.querySelectorAll('.btn-enter'));

    this.enterButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        if (!this.isReady || this.hasEntered) return;
        const withAudio = btn.dataset.enterSound === 'true';
        this.dismiss(withAudio);
      });
    });
  }

  setProgress(ratio) {
    const pct = Math.round(Math.max(0, Math.min(1, ratio)) * 100);
    this.barFill.style.width = `${pct}%`;
    this.barTrack.setAttribute('aria-valuenow', String(pct));
    if (pct >= 100 && !this.isReady) {
      this.isReady = true;
      this.statusEl.textContent = 'SYSTEM READY — CLICK OBJECTS INSIDE THE ROOM TO EXPLORE';
      this.enterButtons.forEach((b) => {
        b.disabled = false;
      });
      this.rootEl.classList.add('is-ready');
    } else if (!this.isReady) {
      this.statusEl.textContent = `LOADING SCENE... ${pct}%`;
    }
  }

  dismiss(withAudio = false) {
    if (this.hasEntered) return;
    this.hasEntered = true;
    this.onEnter({ withAudio });

    gsap.to(this.rootEl, {
      opacity: 0,
      duration: 0.65,
      ease: 'power2.inOut',
      onComplete: () => {
        this.rootEl.style.display = 'none';
        this.rootEl.setAttribute('aria-hidden', 'true');
      },
    });
  }
}
