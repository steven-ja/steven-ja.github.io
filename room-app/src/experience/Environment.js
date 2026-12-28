import * as THREE from 'three';
import { PALETTE } from '../config/palette.js';

/**
 * Sets up stylized dark-blue futuristic lighting (no pink tones):
 * - Cool midnight hemisphere fill
 * - Soft moonlight directional key light with crisp shadows
 * - Electric cyan & indigo rim/accent point lights inside the studio
 */
export function setupEnvironment(scene) {
  const lightsGroup = new THREE.Group();
  lightsGroup.name = 'StudioLights';

  // Soft cool ambient/hemisphere base so dark materials remain readable
  const hemiLight = new THREE.HemisphereLight(0x7dd3fc, 0x091326, 0.95);
  hemiLight.position.set(0, 12, 0);
  lightsGroup.add(hemiLight);

  // Main key light from upper front-right isometric angle
  const dirLight = new THREE.DirectionalLight(0xcceeff, 1.55);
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

  // Indigo rim light from back-left for futuristic edge separation
  const rimLight = new THREE.DirectionalLight(PALETTE.indigoRim, 0.85);
  rimLight.position.set(-8, 6, -7);
  lightsGroup.add(rimLight);

  // Soft cyan glow emanating from trading monitors onto desk & chair
  const monitorLight = new THREE.PointLight(PALETTE.cyanGlow, 2.2, 6.5, 1.6);
  monitorLight.position.set(0.35, 1.75, -1.75);
  lightsGroup.add(monitorLight);

  // Subtle electric blue glow around the Quantum Bloch Sphere pedestal
  const quantumLight = new THREE.PointLight(PALETTE.cyanBright, 1.8, 5.0, 1.6);
  quantumLight.position.set(2.25, 1.85, 1.45);
  lightsGroup.add(quantumLight);

  // Soft window moonlight spill from back-left window
  const windowLight = new THREE.PointLight(0x60a5fa, 1.5, 6.0, 1.5);
  windowLight.position.set(-2.35, 2.2, -0.55);
  lightsGroup.add(windowLight);

  scene.add(lightsGroup);

  return {
    lightsGroup,
    update(elapsedTime) {
      // Gentle breathing pulse on holographic & monitor lights
      quantumLight.intensity = 1.65 + Math.sin(elapsedTime * 2.1) * 0.25;
      monitorLight.intensity = 2.1 + Math.sin(elapsedTime * 1.3 + 0.8) * 0.12;
    },
  };
}
