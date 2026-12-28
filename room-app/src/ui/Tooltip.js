/**
 * Cursor-following futuristic neon tooltip shown when hovering interactive 3D objects.
 */
export class Tooltip {
  constructor(el) {
    this.el = el;
    this.visible = false;
  }

  update(meta, clientPos) {
    if (!meta) {
      if (this.visible) {
        this.visible = false;
        this.el.classList.remove('is-visible');
        this.el.setAttribute('aria-hidden', 'true');
      }
      return;
    }

    this.el.innerHTML = `
      <span class="tooltip-badge">${meta.badge}</span>
      <span class="tooltip-title">${meta.label}</span>
      <span class="tooltip-hint">${meta.hint}</span>
    `;

    const offsetX = 18;
    const offsetY = 18;
    const maxX = window.innerWidth - 230;
    const maxY = window.innerHeight - 90;
    const x = Math.min(Math.max(12, clientPos.x + offsetX), maxX);
    const y = Math.min(Math.max(12, clientPos.y + offsetY), maxY);

    this.el.style.transform = `translate3d(${x}px, ${y}px, 0)`;

    if (!this.visible) {
      this.visible = true;
      this.el.classList.add('is-visible');
      this.el.setAttribute('aria-hidden', 'false');
    }
  }
}
