import gsap from 'gsap';

/**
 * Non-blocking futuristic preloader screen:
 * Automatically transitions into the 3D room once assets are ready (quiet by default).
 */
export class LoadingScreen {
  constructor(rootEl, { authorName, designation, onReady }) {
    this.rootEl = rootEl;
    this.onReady = onReady || (() => {});
    this.hasDismissed = false;

    this.rootEl.innerHTML = `
      <div class="loading-card">
        <div class="loading-eyebrow">QUANTUM STUDIO // 3D PORTFOLIO</div>
        <h1 class="loading-title">${authorName || 'Stefano Giannini'}</h1>
        <p class="loading-subtitle">${designation || 'PhD Physicist • Data Scientist • ML Engineer'}</p>
        <div class="loading-bar-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
          <div class="loading-bar-fill"></div>
        </div>
        <div class="loading-status">INITIALIZING 3D ENVIRONMENT...</div>
      </div>
    `;

    this.barFill = this.rootEl.querySelector('.loading-bar-fill');
    this.barTrack = this.rootEl.querySelector('.loading-bar-track');
    this.statusEl = this.rootEl.querySelector('.loading-status');
  }

  setProgress(ratio) {
    const pct = Math.round(Math.max(0, Math.min(1, ratio)) * 100);
    this.barFill.style.width = `${pct}%`;
    this.barTrack.setAttribute('aria-valuenow', String(pct));

    if (pct >= 100 && !this.hasDismissed) {
      this.statusEl.textContent = 'ENTERING STUDIO...';
      // Brief pause so the 100% bar feels crisp, then fade straight into the room quietly
      setTimeout(() => this.dismiss(), 260);
    } else if (!this.hasDismissed) {
      this.statusEl.textContent = `LOADING SCENE... ${pct}%`;
    }
  }

  dismiss() {
    if (this.hasDismissed) return;
    this.hasDismissed = true;
    this.onReady();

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
