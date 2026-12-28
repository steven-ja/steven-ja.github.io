import './styles/main.scss';

import { FALLBACK_DATA } from './data/fallbackData.js';
import { AudioManager } from './experience/AudioManager.js';
import { Experience } from './experience/Experience.js';
import { LoadingScreen } from './ui/LoadingScreen.js';
import { HudOverlay } from './ui/HudOverlay.js';
import { ModalManager } from './ui/ModalManager.js';
import { Tooltip } from './ui/Tooltip.js';

function loadPortfolioData() {
  const scriptEl = document.getElementById('portfolio-data');
  if (!scriptEl) return FALLBACK_DATA;

  try {
    const parsed = JSON.parse(scriptEl.textContent || '{}');
    return {
      ...FALLBACK_DATA,
      ...parsed,
      author: { ...FALLBACK_DATA.author, ...(parsed.author || {}) },
      room: {
        spotify: { ...FALLBACK_DATA.room.spotify, ...(parsed.room?.spotify || {}) },
        investing: { ...FALLBACK_DATA.room.investing, ...(parsed.room?.investing || {}) },
      },
    };
  } catch (err) {
    console.warn('[RoomFolio] Failed to parse #portfolio-data JSON, using fallback:', err);
    return FALLBACK_DATA;
  }
}

async function bootstrap() {
  const canvas = document.getElementById('experience-canvas');
  const loadingEl = document.getElementById('loading-screen');
  const hudEl = document.getElementById('hud-overlay');
  const tooltipEl = document.getElementById('hover-tooltip');
  const modalEl = document.getElementById('modal-root');

  if (!canvas) return;

  const data = loadPortfolioData();
  const audioManager = new AudioManager();
  const tooltip = new Tooltip(tooltipEl);

  let experience = null;

  const modalManager = new ModalManager(modalEl, {
    data,
    onOpenChange: (isOpen) => {
      experience?.setInteractiveEnabled(!isOpen);
      if (isOpen) tooltip.update(null, { x: 0, y: 0 });
    },
  });

  const hud = new HudOverlay(hudEl, {
    data,
    onOpenModal: (modalId) => {
      audioManager.playChime();
      modalManager.open(modalId);
    },
    onToggleAudio: async () => {
      const muted = await audioManager.toggleMute();
      hud.setAudioState(muted);
    },
    onResetCamera: () => {
      audioManager.playHoverTick();
      experience?.resetCamera();
    },
  });
  hud.setAudioState(true);

  const loadingScreen = new LoadingScreen(loadingEl, {
    authorName: data.author?.name,
    designation: data.author?.designation,
    onEnter: ({ withAudio }) => {
      if (withAudio) {
        audioManager.enableAudio();
        hud.setAudioState(false);
        audioManager.playChime();
      }
      experience?.playIntro(() => {
        // Support deep-links like /?modal=about from blog navbar
        const params = new URLSearchParams(window.location.search);
        const requestedModal = params.get('modal');
        if (requestedModal) {
          modalManager.open(requestedModal);
        }
      });
    },
  });

  experience = new Experience({
    canvas,
    audioManager,
    onProgress: (ratio) => loadingScreen.setProgress(ratio),
    onHoverChange: (meta, pos) => tooltip.update(meta, pos),
    onSelect: (meta) => {
      if (meta.isToy) return;
      if (meta.id === 'resume') {
        window.open(data.resumeUrl || '/files/Stefano_Giannini.pdf', '_blank', 'noopener,noreferrer');
        return;
      }
      modalManager.open(meta.id);
    },
  });

  await experience.init();
}

bootstrap();
