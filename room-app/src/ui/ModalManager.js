import gsap from 'gsap';

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function cleanMarkdownText(str) {
  return escapeHtml(String(str ?? '').replace(/_([^_]+)_/g, '$1').replace(/\*\*([^*]+)\*\*/g, '$1'));
}

/**
 * Dark-blue glassmorphism ModalManager rendering dynamic Hugo portfolio & blog data.
 * Supports deep-linking via `/?modal=about|experience|investing|music|blog`.
 */
export class ModalManager {
  constructor(rootEl, { data, onOpenChange }) {
    this.rootEl = rootEl;
    this.data = data;
    this.onOpenChange = onOpenChange || (() => {});
    this.activeModalId = null;

    this.rootEl.innerHTML = `
      <div class="modal-backdrop" data-close="true"></div>
      <div class="modal-dialog" role="dialog" aria-modal="true" aria-labelledby="modal-heading">
        <div class="modal-header">
          <div>
            <div class="modal-eyebrow" id="modal-eyebrow"></div>
            <h2 class="modal-title" id="modal-heading"></h2>
          </div>
          <button type="button" class="modal-close" data-close="true" aria-label="Close modal">
            <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2">
              <line x1="18" y1="6" x2="6" y2="18"></line>
              <line x1="6" y1="6" x2="18" y2="18"></line>
            </svg>
          </button>
        </div>
        <div class="modal-body" id="modal-body"></div>
      </div>
    `;

    this.backdropEl = this.rootEl.querySelector('.modal-backdrop');
    this.dialogEl = this.rootEl.querySelector('.modal-dialog');
    this.eyebrowEl = this.rootEl.querySelector('#modal-eyebrow');
    this.titleEl = this.rootEl.querySelector('#modal-heading');
    this.bodyEl = this.rootEl.querySelector('#modal-body');

    this.rootEl.addEventListener('click', (e) => {
      if (e.target.closest('[data-close="true"]')) {
        this.close();
      }
    });

    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.activeModalId) {
        this.close();
      }
    });
  }

  open(modalId) {
    const view = this._renderContent(modalId);
    if (!view) return;

    this.activeModalId = modalId;
    this.eyebrowEl.textContent = view.eyebrow;
    this.titleEl.textContent = view.title;
    this.bodyEl.innerHTML = view.html;

    this.rootEl.classList.add('is-open');
    this.rootEl.setAttribute('aria-hidden', 'false');
    this.onOpenChange(true);

    gsap.killTweensOf([this.backdropEl, this.dialogEl]);
    gsap.fromTo(this.backdropEl, { opacity: 0 }, { opacity: 1, duration: 0.28, ease: 'power2.out' });
    gsap.fromTo(
      this.dialogEl,
      { opacity: 0, y: 24, scale: 0.96 },
      { opacity: 1, y: 0, scale: 1, duration: 0.36, ease: 'power3.out' }
    );
  }

  close() {
    if (!this.activeModalId) return;
    this.activeModalId = null;

    gsap.killTweensOf([this.backdropEl, this.dialogEl]);
    gsap.to(this.backdropEl, { opacity: 0, duration: 0.22, ease: 'power2.in' });
    gsap.to(this.dialogEl, {
      opacity: 0,
      y: 14,
      scale: 0.97,
      duration: 0.22,
      ease: 'power2.in',
      onComplete: () => {
        this.rootEl.classList.remove('is-open');
        this.rootEl.setAttribute('aria-hidden', 'true');
        this.onOpenChange(false);
      },
    });
  }

  _renderContent(id) {
    switch (id) {
      case 'about':
        return this._renderAbout();
      case 'experience':
        return this._renderExperience();
      case 'investing':
        return this._renderInvesting();
      case 'music':
        return this._renderMusic();
      case 'blog':
        return this._renderBlog();
      default:
        return null;
    }
  }

  _renderAbout() {
    const { author, education, resumeUrl, postsUrl } = this.data;
    const socials = (author?.socialLinks || [])
      .map(
        (s) => `
          <a class="chip-link" href="${escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer">
            ${escapeHtml(s.name)} ↗
          </a>
        `
      )
      .join('');

    const eduCards = (education || [])
      .map(
        (e) => `
          <div class="info-card">
            <div class="info-card__top">
              <strong>${escapeHtml(e.name)}</strong>
              <span class="badge-pill">${escapeHtml(e.timeframe)}</span>
            </div>
            <div class="info-card__sub">
              ${
                e.url
                  ? `<a href="${escapeHtml(e.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(e.institution)} ↗</a>`
                  : escapeHtml(e.institution)
              }
              ${e.grade ? ` • Grade: ${escapeHtml(e.grade)}` : ''}
            </div>
          </div>
        `
      )
      .join('');

    return {
      eyebrow: 'QUANTUM BLOCH SPHERE // PROFILE & EDUCATION',
      title: author?.name || 'Stefano Giannini',
      html: `
        <p class="modal-lead">${escapeHtml(author?.summary || '')}</p>
        <div class="chip-row">
          ${socials}
          <a class="chip-link chip-link--primary" href="${escapeHtml(resumeUrl || '/files/Stefano_Giannini.pdf')}" target="_blank" rel="noopener noreferrer">
            Download CV (PDF) ↗
          </a>
          <a class="chip-link" href="${escapeHtml(postsUrl || '/posts/')}physics/">
            Physics &amp; Quantum Posts →
          </a>
        </div>
        <h3 class="section-label">Academic Path</h3>
        <div class="card-stack">${eduCards}</div>
      `,
    };
  }

  _renderExperience() {
    const { experiences, skills } = this.data;

    const expHtml = (experiences || [])
      .map((exp) => {
        const positionsHtml = (exp.positions || [])
          .map(
            (pos) => `
              <div class="position-block">
                <div class="info-card__top">
                  <span class="position-title">${escapeHtml(pos.designation)}</span>
                  <span class="badge-pill">${escapeHtml(pos.start)} — ${escapeHtml(pos.end || 'Present')}</span>
                </div>
                ${
                  pos.responsibilities?.length
                    ? `<ul class="bullet-list">${pos.responsibilities
                        .map((r) => `<li>${cleanMarkdownText(r)}</li>`)
                        .join('')}</ul>`
                    : ''
                }
              </div>
            `
          )
          .join('');

        return `
          <div class="info-card">
            <div class="info-card__top">
              <strong>${escapeHtml(exp.company)}</strong>
              <span class="muted-meta">${escapeHtml(exp.location || '')}</span>
            </div>
            ${exp.overview ? `<p class="card-overview">${escapeHtml(exp.overview)}</p>` : ''}
            ${positionsHtml}
          </div>
        `;
      })
      .join('');

    const skillsHtml = (skills || [])
      .map(
        (sk) => `
          <div class="skill-pill" title="${escapeHtml(sk.summary || '')}">
            <strong>${escapeHtml(sk.name)}</strong>
            ${sk.summary ? `<span>${escapeHtml(sk.summary)}</span>` : ''}
          </div>
        `
      )
      .join('');

    return {
      eyebrow: 'NEURAL-NET WORKSTATION // CAREER & TECH STACK',
      title: 'Experience & Skills',
      html: `
        <h3 class="section-label">Work Experience</h3>
        <div class="card-stack">${expHtml}</div>
        <h3 class="section-label">Core Technologies</h3>
        <div class="skills-grid">${skillsHtml}</div>
      `,
    };
  }

  _renderInvesting() {
    const investing = this.data.room?.investing || {};
    const financePosts = (this.data.posts || []).filter(
      (p) =>
        (p.category || '').toLowerCase().includes('finance') ||
        (p.url || '').toLowerCase().includes('/finance/')
    );

    const accountsHtml = (investing.accounts || [])
      .map(
        (acc) => `
          <a class="info-card info-card--link" href="${escapeHtml(acc.url)}" target="_blank" rel="noopener noreferrer">
            <div class="info-card__top">
              <strong>${escapeHtml(acc.name)} ↗</strong>
              ${acc.badge ? `<span class="badge-pill">${escapeHtml(acc.badge)}</span>` : ''}
            </div>
            <p class="card-overview">${escapeHtml(acc.description || '')}</p>
          </a>
        `
      )
      .join('');

    const postsHtml = financePosts
      .slice(0, 6)
      .map(
        (p) => `
          <a class="info-card info-card--link" href="${escapeHtml(p.url)}">
            <div class="info-card__top">
              <strong>${escapeHtml(p.title)}</strong>
              <span class="muted-meta">${escapeHtml(p.date || '')}</span>
            </div>
            ${p.summary ? `<p class="card-overview">${escapeHtml(p.summary)}</p>` : ''}
          </a>
        `
      )
      .join('');

    return {
      eyebrow: 'QUANT TRADING DESK // MARKETS & FINANCE',
      title: investing.title || 'Investing & Quantitative Finance',
      html: `
        <p class="modal-lead">${escapeHtml(investing.subtitle || '')}</p>
        <h3 class="section-label">Investing Accounts &amp; Watchlists</h3>
        <div class="card-stack">${accountsHtml}</div>
        <h3 class="section-label">Quantitative Finance Blog Articles</h3>
        <div class="card-stack">
          ${postsHtml || `<a class="chip-link chip-link--primary" href="${escapeHtml(this.data.postsUrl || '/posts/')}finance/">Explore Finance Articles →</a>`}
        </div>
        <div class="chip-row" style="margin-top: 1rem;">
          <a class="chip-link chip-link--primary" href="${escapeHtml(this.data.postsUrl || '/posts/')}finance/">
            All Finance &amp; Time-Series Posts →
          </a>
        </div>
      `,
    };
  }

  _renderMusic() {
    const spotify = this.data.room?.spotify || {};
    const embedBlock = spotify.embedUrl
      ? `
        <div class="spotify-embed-wrap">
          <iframe
            src="${escapeHtml(spotify.embedUrl)}"
            width="100%"
            height="152"
            frameborder="0"
            allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture"
            loading="lazy"
            title="Spotify Player"
          ></iframe>
        </div>
      `
      : `
        <div class="info-card">
          <div class="info-card__top">
            <strong>Live Electric Guitar &amp; Dark-Synth Studio</strong>
            <span class="badge-pill">Spotify Ready</span>
          </div>
          <p class="card-overview">
            ${escapeHtml(
              spotify.tracksNote ||
                'Add your Spotify profile URL or playlist embed URL in data/en/room.yaml to show your live Spotify player right here.'
            )}
          </p>
        </div>
      `;

    return {
      eyebrow: 'ELECTRIC GUITAR & AMP // SOUNDTRACK',
      title: spotify.title || 'Music & Spotify',
      html: `
        <p class="modal-lead">${escapeHtml(spotify.subtitle || '')}</p>
        ${embedBlock}
        <div class="chip-row" style="margin-top: 1.1rem;">
          <a class="chip-link chip-link--primary" href="${escapeHtml(spotify.profileUrl || 'https://open.spotify.com/')}" target="_blank" rel="noopener noreferrer">
            ${escapeHtml(spotify.profileLabel || 'Open Spotify Profile')} ↗
          </a>
        </div>
      `,
    };
  }

  _renderBlog() {
    const { posts, categories, postsUrl, notesUrl } = this.data;

    const catPills = (categories || [])
      .map(
        (c) => `
          <a class="chip-link" href="${escapeHtml(c.url)}">
            ${escapeHtml(c.name)}${c.count ? ` (${escapeHtml(c.count)})` : ''} →
          </a>
        `
      )
      .join('');

    const postsHtml = (posts || [])
      .slice(0, 8)
      .map(
        (p) => `
          <a class="info-card info-card--link" href="${escapeHtml(p.url)}">
            <div class="info-card__top">
              <strong>${escapeHtml(p.title)}</strong>
              ${p.category ? `<span class="badge-pill">${escapeHtml(p.category)}</span>` : ''}
            </div>
            ${p.summary ? `<p class="card-overview">${escapeHtml(p.summary)}</p>` : ''}
            <div class="muted-meta">${escapeHtml(p.date || '')}</div>
          </a>
        `
      )
      .join('');

    return {
      eyebrow: 'CYBER BOOKSHELF // TECHNICAL WRITING',
      title: 'Blog & Study Notes',
      html: `
        <p class="modal-lead">
          Deep dives into quantitative finance, time-series forecasting, deep learning, quantum computing, and physics — powered by Hugo with full LaTeX math and code notebooks.
        </p>
        <div class="chip-row">
          <a class="chip-link chip-link--primary" href="${escapeHtml(postsUrl || '/posts/')}">All Blog Posts →</a>
          <a class="chip-link" href="${escapeHtml(notesUrl || '/notes/')}">Technical Notes →</a>
          ${catPills}
        </div>
        <h3 class="section-label">Recent Articles</h3>
        <div class="card-stack">${postsHtml}</div>
      `,
    };
  }
}
