import * as THREE from 'three';
import gsap from 'gsap';
import { PALETTE, THEMES } from '../config/palette.js';

function tweenColor(targetColor, hex, duration = 0.55) {
  const next = new THREE.Color(hex);
  gsap.to(targetColor, { r: next.r, g: next.g, b: next.b, duration, ease: 'power2.out' });
}

/**
 * Sets up dual-theme futuristic lighting (Midnight Quantum Dark <-> Arctic Daylight Lab)
 */
export function setupEnvironment(scene, initialTheme = 'dark') {
  const lightsGroup = new THREE.Group();
  lightsGroup.name = 'StudioLights';

  const cfg = THEMES[initialTheme] || THEMES.dark;
  let pointScale = cfg.pointScale;

  const hemiLight = new THREE.HemisphereLight(cfg.hemiSky, cfg.hemiGround, cfg.hemiIntensity);
  hemiLight.position.set(0, 12, 0);
  lightsGroup.add(hemiLight);

  const dirLight = new THREE.DirectionalLight(cfg.dirColor, cfg.dirIntensity);
  dirLight.position.set(7.5, 11.5, 6.5);
  dirLight.castShadow = true;
  dirLight.shadow.mapSize.set(2048, 2048);
  dirLight.shadow.camera.near = 1;
  dirLight.shadow.camera.far = 28;
  const d = 6.2;
  dirLight.shadow.camera.left = -d;
  dirLight.shadow.camera.right = d;
  dirLight.shadow.camera.top = d;
  dirLight.shadow.camera.bottom = -d;
  dirLight.shadow.bias = -0.0004;
  dirLight.shadow.normalBias = 0.025;
  lightsGroup.add(dirLight);

  const rimLight = new THREE.DirectionalLight(cfg.rimColor, cfg.rimIntensity);
  rimLight.position.set(-8, 6, -7);
  lightsGroup.add(rimLight);

  const monitorLight = new THREE.PointLight(PALETTE.cyanGlow, 2.2 * pointScale, 6.5, 1.6);
  monitorLight.position.set(0.35, 1.75, -1.75);
  lightsGroup.add(monitorLight);

  const quantumLight = new THREE.PointLight(PALETTE.cyanBright, 1.8 * pointScale, 5.0, 1.6);
  quantumLight.position.set(2.25, 1.85, 1.45);
  lightsGroup.add(quantumLight);

  const windowLight = new THREE.PointLight(0x60a5fa, 1.5 * pointScale, 6.0, 1.5);
  windowLight.position.set(-2.35, 2.2, -0.55);
  lightsGroup.add(windowLight);

  scene.add(lightsGroup);

  return {
    lightsGroup,
    setTheme(themeName, instant = false) {
      const t = THEMES[themeName] || THEMES.dark;
      const dur = instant ? 0 : 0.55;
      pointScale = t.pointScale;

      tweenColor(hemiLight.color, t.hemiSky, dur);
      tweenColor(hemiLight.groundColor, t.hemiGround, dur);
      gsap.to(hemiLight, { intensity: t.hemiIntensity, duration: dur, ease: 'power2.out' });

      tweenColor(dirLight.color, t.dirColor, dur);
      gsap.to(dirLight, { intensity: t.dirIntensity, duration: dur, ease: 'power2.out' });

      tweenColor(rimLight.color, t.rimColor, dur);
      gsap.to(rimLight, { intensity: t.rimIntensity, duration: dur, ease: 'power2.out' });

      gsap.to(windowLight, { intensity: 1.5 * pointScale, duration: dur, ease: 'power2.out' });
    },
    update(elapsedTime) {
      quantumLight.intensity = (1.65 + Math.sin(elapsedTime * 2.1) * 0.25) * pointScale;
      monitorLight.intensity = (2.1 + Math.sin(elapsedTime * 1.3 + 0.8) * 0.12) * pointScale;
    },
  };
}
