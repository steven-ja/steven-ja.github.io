import * as THREE from 'three';
import { PALETTE } from '../../config/palette.js';

/**
 * Floating Holographic Quantum Bloch Sphere on a Futuristic Hexagonal Pedestal
 * Represents Stefano's PhD in Physics (Stockholm University) & Quantum Computing work.
 * Clicking opens the About & Education modal.
 */
export function createQuantumSphereProp(parent) {
  const root = new THREE.Group();
  root.name = 'QuantumSphere_Raycaster';
  root.position.set(2.2, 0, 1.55);

  const visual = new THREE.Group();

  const matPedestal = new THREE.MeshStandardMaterial({
    color: PALETTE.metalDark,
    roughness: 0.32,
    metalness: 0.78,
  });
  const matCyanGlow = new THREE.MeshStandardMaterial({
    color: PALETTE.quantumCore,
    emissive: PALETTE.quantumCore,
    emissiveIntensity: 1.8,
    roughness: 0.15,
  });

  // ── Futuristic Hexagonal Projector Pedestal ─────────────────────────────
  const baseHex = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.5, 0.14, 6), matPedestal);
  baseHex.position.y = 0.07;
  baseHex.castShadow = true;
  baseHex.receiveShadow = true;
  visual.add(baseHex);

  const pillar = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.34, 0.66, 6), matPedestal);
  pillar.position.y = 0.47;
  pillar.castShadow = true;
  visual.add(pillar);

  const topEmitter = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.28, 0.08, 6), matPedestal);
  topEmitter.position.y = 0.84;
  visual.add(topEmitter);

  const emitterRing = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.016, 10, 32), matCyanGlow);
  emitterRing.rotation.x = Math.PI / 2;
  emitterRing.position.y = 0.89;
  visual.add(emitterRing);

  // Subtle holographic projection cone
  const beam = new THREE.Mesh(
    new THREE.CylinderGeometry(0.42, 0.18, 0.56, 24, 1, true),
    new THREE.MeshBasicMaterial({
      color: PALETTE.cyanGlow,
      transparent: true,
      opacity: 0.11,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    })
  );
  beam.position.y = 1.16;
  visual.add(beam);

  // ── Floating Bloch Sphere Assembly ──────────────────────────────────────
  const holoGroup = new THREE.Group();
  holoGroup.position.y = 1.56;

  // Inner glowing qubit core
  const core = new THREE.Mesh(new THREE.IcosahedronGeometry(0.14, 2), matCyanGlow);
  holoGroup.add(core);

  // Translucent wireframe Bloch sphere
  const sphereWire = new THREE.Mesh(
    new THREE.SphereGeometry(0.44, 18, 14),
    new THREE.MeshBasicMaterial({
      color: PALETTE.quantumWire,
      wireframe: true,
      transparent: true,
      opacity: 0.32,
    })
  );
  holoGroup.add(sphereWire);

  // Equator & meridian orbital rings
  const ring1 = new THREE.Mesh(
    new THREE.TorusGeometry(0.48, 0.012, 10, 48),
    new THREE.MeshBasicMaterial({ color: PALETTE.cyanBright })
  );
  ring1.rotation.x = Math.PI / 2;
  holoGroup.add(ring1);

  const ring2 = new THREE.Mesh(
    new THREE.TorusGeometry(0.55, 0.01, 10, 48),
    new THREE.MeshBasicMaterial({ color: PALETTE.quantumRing, transparent: true, opacity: 0.85 })
  );
  ring2.rotation.set(0.65, 0.4, 0.25);
  holoGroup.add(ring2);

  const ring3 = new THREE.Mesh(
    new THREE.TorusGeometry(0.6, 0.008, 10, 48),
    new THREE.MeshBasicMaterial({ color: PALETTE.cyanGlow, transparent: true, opacity: 0.55 })
  );
  ring3.rotation.set(-0.7, -0.5, 0.8);
  holoGroup.add(ring3);

  // State vector |ψ⟩ arrow inside the sphere
  const stateVector = new THREE.Group();
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.38, 8), matCyanGlow);
  shaft.position.y = 0.19;
  stateVector.add(shaft);

  const tip = new THREE.Mesh(new THREE.ConeGeometry(0.04, 0.1, 10), matCyanGlow);
  tip.position.y = 0.41;
  stateVector.add(tip);
  stateVector.rotation.z = -0.45;
  holoGroup.add(stateVector);

  // Orbiting electron / photon bead
  const electron = new THREE.Mesh(new THREE.SphereGeometry(0.042, 12, 12), matCyanGlow);
  electron.position.set(0.55, 0, 0);
  ring2.add(electron);

  visual.add(holoGroup);
  root.add(visual);

  // Static hitbox
  const hitbox = new THREE.Mesh(
    new THREE.CylinderGeometry(0.66, 0.66, 2.25, 12),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  hitbox.position.y = 1.12;
  hitbox.userData.interactiveKey = 'quantum';
  root.add(hitbox);

  parent.add(root);

  return {
    root,
    interactiveEntry: {
      key: 'quantum',
      hitbox,
      visual,
      baseY: 0,
    },
    update(elapsedTime) {
      holoGroup.position.y = 1.56 + Math.sin(elapsedTime * 1.9) * 0.07;
      sphereWire.rotation.y = elapsedTime * 0.45;
      ring1.rotation.z = elapsedTime * 0.8;
      ring2.rotation.z = -elapsedTime * 1.1;
      ring3.rotation.y = elapsedTime * 0.65;
      stateVector.rotation.y = elapsedTime * 1.4;
      core.scale.setScalar(0.95 + Math.sin(elapsedTime * 3.0) * 0.08);
    },
  };
}
