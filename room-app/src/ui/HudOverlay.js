/**
 * Minimalist dual-theme glassmorphism HUD framing the 3D canvas:
 * - Top-left: Theme toggle button (Sun/Moon) + Identity badge
 * - Top-right: Direct Blog link, Resume PDF, Reset Camera, Ambient Melody toggle
 * - Bottom: Interactive quick-jump pills + orbit hint
 */
export class HudOverlay {
  constructor(rootEl, { data, onOpenModal, onToggleAudio, onToggleTheme, onResetCamera }) {
    this.rootEl = rootEl;
    this.onOpenModal = onOpenModal;
    this.onToggleAudio = onToggleAudio;
    this.onToggleTheme = onToggleTheme;
    this.onResetCamera = onResetCamera;

    const name = data.author?.name || 'Stefano Giannini';
    const designation = data.author?.designation || 'PhD Physicist • ML Engineer • Quant';
    const postsUrl = data.postsUrl || '/posts/';
    const resumeUrl = data.resumeUrl || '/files/Stefano_Giannini.pdf';

    this.rootEl.innerHTML = `
      <header class="hud-top">
        <div class="hud-left">
          <button type="button" class="hud-btn hud-btn--icon hud-theme-toggle" id="btn-theme-toggle" title="Switch light / dark theme" aria-label="Switch light or dark theme">
            <svg class="icon-sun" viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <circle cx="12" cy="12" r="5"></circle>
              <line x1="12" y1="1" x2="12" y2="3"></line>
              <line x1="12" y1="21" x2="12" y2="23"></line>
              <line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line>
              <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line>
              <line x1="1" y1="12" x2="3" y2="12"></line>
              <line x1="21" y1="12" x2="23" y2="12"></line>
              <line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line>
              <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line>
            </svg>
            <svg class="icon-moon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
            </svg>
          </button>

          <div class="hud-brand">
            <div class="hud-dot" aria-hidden="true"></div>
            <div>
              <div class="hud-name">${name}</div>
              <div class="hud-role">${designation}</div>
            </div>
          </div>
        </div>

        <div class="hud-controls">
          <a class="hud-btn hud-btn--accent" href="${postsUrl}">
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path>
              <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path>
            </svg>
            <span>Blog</span>
          </a>
          <a class="hud-btn" href="${resumeUrl}" target="_blank" rel="noopener noreferrer">
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
              <polyline points="14 2 14 8 20 8"></polyline>
            </svg>
            <span>CV</span>
          </a>
          <button type="button" class="hud-btn hud-btn--icon" id="btn-reset-camera" title="Reset camera view" aria-label="Reset camera view">
            <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <polyline points="1 4 1 10 7 10"></polyline>
              <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"></path>
            </svg>
          </button>
          <button type="button" class="hud-btn hud-btn--icon" id="btn-audio-toggle" title="Play relaxing ambient melody" aria-label="Toggle relaxing ambient melody" aria-pressed="false">
            <svg class="icon-muted" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
              <line x1="23" y1="9" x2="17" y2="15"></line>
              <line x1="17" y1="9" x2="23" y2="15"></line>
            </svg>
            <svg class="icon-sound" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
              <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
              <path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>
            </svg>
          </button>
        </div>
      </header>

      <footer class="hud-bottom">
        <nav class="hud-dock" aria-label="Room sections">
          <button type="button" class="dock-pill" data-modal="about">
            <span class="dock-dot"></span>About &amp; PhD
          </button>
          <button type="button" class="dock-pill" data-modal="experience">
            <span class="dock-dot"></span>Experience
          </button>
          <button type="button" class="dock-pill" data-modal="investing">
            <span class="dock-dot"></span>Investing
          </button>
          <button type="button" class="dock-pill" data-modal="music">
            <span class="dock-dot"></span>Spotify
          </button>
          <button type="button" class="dock-pill" data-modal="blog">
            <span class="dock-dot"></span>Blog &amp; Notes
          </button>
        </nav>
        <div class="hud-hint">Drag to orbit • Scroll to zoom • Click glowing objects</div>
      </footer>
    `;

    this.themeBtn = this.rootEl.querySelector('#btn-theme-toggle');
    this.audioBtn = this.rootEl.querySelector('#btn-audio-toggle');
    this.resetBtn = this.rootEl.querySelector('#btn-reset-camera');

    this.themeBtn.addEventListener('click', () => this.onToggleTheme?.());
    this.audioBtn.addEventListener('click', () => this.onToggleAudio?.());
    this.resetBtn.addEventListener('click', () => this.onResetCamera?.());

    this.rootEl.querySelectorAll('.dock-pill').forEach((pill) => {
      pill.addEventListener('click', () => {
        this.onOpenModal?.(pill.dataset.modal);
      });
    });
  }

  setAudioState(isMuted) {
    this.audioBtn.classList.toggle('is-active', !isMuted);
    this.audioBtn.setAttribute('aria-pressed', String(!isMuted));
    this.audioBtn.title = isMuted ? 'Play relaxing ambient melody' : 'Mute ambient melody';
  }

  setThemeState(theme) {
    const isLight = theme === 'light';
    this.themeBtn.dataset.themeMode = theme;
    this.themeBtn.title = isLight ? 'Switch to dark theme' : 'Switch to light theme';
    this.themeBtn.setAttribute('aria-label', isLight ? 'Switch to dark theme' : 'Switch to light theme');
  }
}
