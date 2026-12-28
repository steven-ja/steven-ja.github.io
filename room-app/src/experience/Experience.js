import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import gsap from 'gsap';

import { THEMES } from '../config/palette.js';
import { AssetLoader } from './AssetLoader.js';
import { setupEnvironment } from './Environment.js';
import { createBackdrop } from './Backdrop.js';
import { buildRoomShell } from './RoomBuilder.js';
import { createGuitarProp } from './props/GuitarProp.js';
import { createStockMonitorsProp } from './props/StockMonitorsProp.js';
import { createQuantumSphereProp } from './props/QuantumSphereProp.js';
import { createBookshelfProp } from './props/BookshelfProp.js';
import { createDevLaptopProp } from './props/DevLaptopProp.js';
import { RaycasterManager } from './RaycasterManager.js';
import { runIntroAnimation } from './IntroAnimator.js';

/**
 * Main Three.js Experience orchestrator for Stefano's Futuristic 3D Room Portfolio.
 */
export class Experience {
  constructor({ canvas, onProgress, onHoverChange, onSelect, audioManager, initialTheme = 'dark' }) {
    this.canvas = canvas;
    this.onProgress = onProgress || (() => {});
    this.onHoverChange = onHoverChange || (() => {});
    this.onSelect = onSelect || (() => {});
    this.audioManager = audioManager;
    this.theme = initialTheme;

    this.prefersReducedMotion =
      window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    this.sizes = {
      width: window.innerWidth,
      height: window.innerHeight,
    };

    this.scene = new THREE.Scene();
    this.clock = new THREE.Clock();
    this.updaters = [];
    this.introTargets = [];
    this.interactiveEntries = [];
    this.rafId = null;

    this._initCamera();
    this._initRenderer();
    this._initControls();

    this.environment = setupEnvironment(this.scene, this.theme);
    this.updaters.push((t) => this.environment.update(t));

    this.backdrop = createBackdrop(this.scene, this.prefersReducedMotion, this.theme);
    this.updaters.push((t) => this.backdrop.update(t));

    this._bindEvents();
  }

  _getDefaultCameraPosition() {
    const isPortrait = this.sizes.width / this.sizes.height < 0.9;
    return isPortrait
      ? new THREE.Vector3(14.8, 11.4, 14.8)
      : new THREE.Vector3(9.2, 7.3, 9.2);
  }

  _getDefaultTarget() {
    return new THREE.Vector3(0.05, 1.15, -0.05);
  }

  _initCamera() {
    this.camera = new THREE.PerspectiveCamera(
      34,
      this.sizes.width / this.sizes.height,
      0.1,
      120
    );
    this.camera.position.copy(this._getDefaultCameraPosition());
    this.scene.add(this.camera);
  }

  _initRenderer() {
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setSize(this.sizes.width, this.sizes.height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = (THEMES[this.theme] || THEMES.dark).exposure;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  }

  _initControls() {
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.055;
    this.controls.target.copy(this._getDefaultTarget());

    // Bounded isometric orbit constraints (matching sooahs-room-folio feel)
    this.controls.minAzimuthAngle = 0.08;
    this.controls.maxAzimuthAngle = Math.PI / 2 - 0.08;
    this.controls.minPolarAngle = 0.42;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.12;
    this.controls.minDistance = 6.2;
    this.controls.maxDistance = 26.0;
    this.controls.enablePan = false;
    this.controls.update();
  }

  async init() {
    this.assetLoader = new AssetLoader({
      onProgress: (ratio) => this.onProgress(Math.min(0.85, ratio * 0.85)),
    });

    // Check for optional drop-in custom Blender GLB override (public/models/room.glb)
    const customGltf = await this.assetLoader.loadOptionalCustomRoom('./models/room.glb');

    if (customGltf) {
      this._mountCustomBlenderRoom(customGltf);
    } else {
      this._buildProceduralRoom();
    }

    this.onProgress(1);

    this.raycasterManager = new RaycasterManager({
      camera: this.camera,
      domElement: this.canvas,
      entries: this.interactiveEntries,
      onHoverChange: (meta, pos, key) => {
        if (meta) this.audioManager?.playHoverTick();
        this.onHoverChange(meta, pos, key);
      },
      onSelect: (meta, key) => {
        if (key === 'guitar') {
          this.audioManager?.playGuitarStrum();
        } else {
          this.audioManager?.playChime();
        }
        this.onSelect(meta, key);
      },
    });

    this._startLoop();
  }

  _buildProceduralRoom() {
    const shell = buildRoomShell(this.scene, this.theme);
    this.roomShell = shell;
    this.roomGroup = shell.roomGroup;
    this.updaters.push((t) => shell.update(t));
    this.interactiveEntries.push(...shell.interactiveEntries);

    const guitar = createGuitarProp(this.roomGroup);
    const monitors = createStockMonitorsProp(this.roomGroup);
    const quantum = createQuantumSphereProp(this.roomGroup);
    const bookshelf = createBookshelfProp(this.roomGroup);
    const laptop = createDevLaptopProp(this.roomGroup);

    const props = [monitors, laptop, bookshelf, guitar, quantum];
    props.forEach((p) => {
      this.introTargets.push(p.root);
      this.interactiveEntries.push(p.interactiveEntry);
      this.updaters.push((t) => p.update(t));
    });
  }

  /**
   * Plug-and-play Blender GLB integration matching `sooahs-room-folio` naming conventions:
   * Meshes/groups named Guitar_Raycaster, Monitors_Raycaster, QuantumSphere_Raycaster,
   * Bookshelf_Raycaster, Laptop_Raycaster, Clipboard_Raycaster, or Chair_Hover are auto-wired.
   */
  _mountCustomBlenderRoom(gltf) {
    this.roomGroup = gltf.scene;
    const keyMap = [
      ['guitar', 'guitar'],
      ['monitor', 'monitors'],
      ['quantum', 'quantum'],
      ['bookshelf', 'bookshelf'],
      ['laptop', 'laptop'],
      ['clipboard', 'clipboard'],
      ['chair', 'chair'],
    ];

    this.roomGroup.traverse((child) => {
      if (child.isMesh) {
        child.castShadow = true;
        child.receiveShadow = true;
      }
      const lower = (child.name || '').toLowerCase();
      if (lower.includes('raycaster') || lower.includes('hover')) {
        const match = keyMap.find(([prefix]) => lower.includes(prefix));
        if (match) {
          const [, key] = match;
          child.userData.interactiveKey = key;
          this.interactiveEntries.push({
            key,
            hitbox: child,
            visual: child,
            baseY: child.position.y,
            isChair: key === 'chair',
          });
          this.introTargets.push(child);
        }
      }
    });

    this.scene.add(this.roomGroup);
  }

  playIntro(onComplete) {
    runIntroAnimation({
      roomGroup: this.roomGroup,
      propRoots: this.introTargets,
      camera: this.camera,
      controls: this.controls,
      defaultCameraPos: this._getDefaultCameraPosition(),
      defaultTarget: this._getDefaultTarget(),
      prefersReducedMotion: this.prefersReducedMotion,
      onComplete: () => {
        this.raycasterManager?.setEnabled(true);
        onComplete?.();
      },
    });
  }

  resetCamera() {
    const pos = this._getDefaultCameraPosition();
    const target = this._getDefaultTarget();
    gsap.to(this.camera.position, {
      x: pos.x,
      y: pos.y,
      z: pos.z,
      duration: 0.9,
      ease: 'power3.out',
    });
    gsap.to(this.controls.target, {
      x: target.x,
      y: target.y,
      z: target.z,
      duration: 0.9,
      ease: 'power3.out',
      onUpdate: () => this.controls.update(),
    });
  }

  setTheme(themeName) {
    this.theme = themeName;
    const cfg = THEMES[themeName] || THEMES.dark;
    this.environment.setTheme(themeName);
    this.backdrop.setTheme(themeName);
    this.roomShell?.setTheme(themeName);
    gsap.to(this.renderer, {
      toneMappingExposure: cfg.exposure,
      duration: 0.55,
      ease: 'power2.out',
    });
  }

  setInteractiveEnabled(flag) {
    this.raycasterManager?.setEnabled(flag);
  }

  _bindEvents() {
    this._wasPortrait = this.sizes.width / this.sizes.height < 0.9;
    this._onResize = () => {
      this.sizes.width = window.innerWidth;
      this.sizes.height = window.innerHeight;
      this.camera.aspect = this.sizes.width / this.sizes.height;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(this.sizes.width, this.sizes.height);
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.backdrop.onResize();

      const nowPortrait = this.sizes.width / this.sizes.height < 0.9;
      if (nowPortrait !== this._wasPortrait) {
        this._wasPortrait = nowPortrait;
        this.resetCamera();
      }
    };

    this._onWindowPointerMove = (e) => {
      const ndcX = (e.clientX / window.innerWidth) * 2 - 1;
      const ndcY = -(e.clientY / window.innerHeight) * 2 + 1;
      this.backdrop.setPointer(ndcX, ndcY);
    };

    window.addEventListener('resize', this._onResize);
    window.addEventListener('pointermove', this._onWindowPointerMove, { passive: true });
  }

  _startLoop() {
    const tick = () => {
      const elapsedTime = this.clock.getElapsedTime();
      for (const fn of this.updaters) {
        fn(elapsedTime);
      }
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
      this.rafId = requestAnimationFrame(tick);
    };
    tick();
  }

  dispose() {
    if (this.rafId) cancelAnimationFrame(this.rafId);
    window.removeEventListener('resize', this._onResize);
    window.removeEventListener('pointermove', this._onWindowPointerMove);
    this.raycasterManager?.dispose();
    this.assetLoader?.dispose();
    this.controls.dispose();
    this.renderer.dispose();
  }
}
