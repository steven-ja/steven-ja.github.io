// Interactive object metadata & default fallback links (overridden by Hugo data/en/room.yaml)
export const INTERACTIVE_OBJECTS = {
  guitar: {
    id: 'music',
    label: 'Electric Guitar & Amp',
    hint: 'Music & Spotify',
    badge: 'AUDIO / SPOTIFY',
  },
  monitors: {
    id: 'investing',
    label: 'Quant Trading Desk',
    hint: 'Investing & Finance Blog',
    badge: 'MARKETS / QUANT',
  },
  quantum: {
    id: 'about',
    label: 'Quantum Bloch Sphere',
    hint: 'About & Education',
    badge: 'PHYSICS / PROFILE',
  },
  bookshelf: {
    id: 'blog',
    label: 'Cyber Bookshelf',
    hint: 'Blog Posts & Notes',
    badge: 'KNOWLEDGE HUB',
  },
  laptop: {
    id: 'experience',
    label: 'Neural-Net Workstation',
    hint: 'Experience & Skills',
    badge: 'CAREER / AI STACK',
  },
  clipboard: {
    id: 'resume',
    label: 'CV Datapad',
    hint: 'Open Resume PDF',
    badge: 'RESUME',
  },
  chair: {
    id: 'chair',
    label: 'Ergo Chair',
    hint: 'Click to spin',
    badge: 'INTERACTIVE',
    isToy: true,
  },
};
