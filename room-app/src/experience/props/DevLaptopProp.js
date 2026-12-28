import * as THREE from 'three';
import { PALETTE } from '../../config/palette.js';

/**
 * Stylized code terminal texture for the Dev Laptop screen
 */
function createCodeScreenTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 384;
  canvas.height = 240;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#050c1d';
  ctx.fillRect(0, 0, 384, 240);

  ctx.fillStyle = '#0d1e3b';
  ctx.fillRect(0, 0, 384, 28);
  ctx.fillStyle = '#38bdf8';
  ctx.font = '700 12px "JetBrains Mono", monospace';
  ctx.fillText('neural_agent.py — PyTorch / LangChain', 12, 18);

  const codeLines = [
    ['import torch, torch.nn as nn', '#38bdf8'],
    ['class QuantumAgent(nn.Module):', '#818cf8'],
    ['  def forward(self, x):', '#cbd5e1'],
    ['    z = self.encoder(x)', '#10b981'],
    ['    return self.policy(z)', '#38bdf8'],
    ['# Loss: 0.0041 | F1: 0.984', '#64748b'],
  ];

  codeLines.forEach(([txt, col], idx) => {
    ctx.fillStyle = col;
    ctx.font = '500 13px "JetBrains Mono", monospace';
    ctx.fillText(txt, 14, 58 + idx * 26);
  });

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Sleek Dark Dev Laptop + Floating 3D Neural-Network Hologram
 * Clicking opens Work Experience & Technical Skills modal.
 */
export function createDevLaptopProp(parent) {
  const root = new THREE.Group();
  root.name = 'Laptop_Raycaster';
  root.position.set(-2.22, 0.82, -0.58);
  root.rotation.y = Math.PI / 2;

  const visual = new THREE.Group();

  const matChassis = new THREE.MeshStandardMaterial({
    color: PALETTE.metalBrushed,
    roughness: 0.3,
    metalness: 0.78,
  });
  const matDark = new THREE.MeshStandardMaterial({
    color: PALETTE.metalDark,
    roughness: 0.4,
    metalness: 0.65,
  });
  const matNode = new THREE.MeshStandardMaterial({
    color: PALETTE.cyanBright,
    emissive: PALETTE.cyanBright,
    emissiveIntensity: 1.7,
  });
  const matNodeAlt = new THREE.MeshStandardMaterial({
    color: PALETTE.indigoRim,
    emissive: PALETTE.indigoRim,
    emissiveIntensity: 1.4,
  });

  // Laptop base
  const base = new THREE.Mesh(new THREE.BoxGeometry(0.72, 0.032, 0.48), matChassis);
  base.position.y = 0.016;
  base.castShadow = true;
  visual.add(base);

  // Backlit keyboard inset
  const kbInset = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.008, 0.24), matDark);
  kbInset.position.set(0, 0.034, -0.04);
  visual.add(kbInset);

  // Angled lid + screen
  const lidGroup = new THREE.Group();
  lidGroup.position.set(0, 0.03, -0.23);
  lidGroup.rotation.x = -0.3;

  const lid = new THREE.Mesh(new THREE.BoxGeometry(0.72, 0.46, 0.025), matChassis);
  lid.position.set(0, 0.23, 0);
  lid.castShadow = true;
  lidGroup.add(lid);

  const screen = new THREE.Mesh(
    new THREE.PlaneGeometry(0.66, 0.4),
    new THREE.MeshBasicMaterial({ map: createCodeScreenTexture() })
  );
  screen.position.set(0, 0.23, 0.015);
  lidGroup.add(screen);
  visual.add(lidGroup);

  // ── Floating 3D Neural Network Hologram hovering above the keyboard ─────
  const nnGroup = new THREE.Group();
  nnGroup.position.set(0, 0.56, 0.1);

  const layers = [
    [
      new THREE.Vector3(-0.24, -0.1, 0),
      new THREE.Vector3(-0.24, 0.0, 0.05),
      new THREE.Vector3(-0.24, 0.1, -0.04),
    ],
    [
      new THREE.Vector3(0.0, -0.12, 0.06),
      new THREE.Vector3(0.0, -0.03, -0.06),
      new THREE.Vector3(0.0, 0.06, 0.05),
      new THREE.Vector3(0.0, 0.14, -0.03),
    ],
    [
      new THREE.Vector3(0.24, -0.06, -0.04),
      new THREE.Vector3(0.24, 0.06, 0.04),
    ],
  ];

  const nodeMeshes = [];
  const nodeGeo = new THREE.SphereGeometry(0.026, 10, 10);
  layers.forEach((layer, lIdx) => {
    layer.forEach((pos) => {
      const m = new THREE.Mesh(nodeGeo, lIdx === 1 ? matNode : matNodeAlt);
      m.position.copy(pos);
      nnGroup.add(m);
      nodeMeshes.push(m);
    });
  });

  // Connect adjacent layers with glowing translucent synaptic edges
  const linePoints = [];
  for (let l = 0; l < layers.length - 1; l++) {
    for (const a of layers[l]) {
      for (const b of layers[l + 1]) {
        linePoints.push(a.x, a.y, a.z, b.x, b.y, b.z);
      }
    }
  }
  const edgeGeo = new THREE.BufferGeometry();
  edgeGeo.setAttribute('position', new THREE.Float32BufferAttribute(linePoints, 3));
  const edges = new THREE.LineSegments(
    edgeGeo,
    new THREE.LineBasicMaterial({
      color: PALETTE.cyanGlow,
      transparent: true,
      opacity: 0.45,
    })
  );
  nnGroup.add(edges);

  visual.add(nnGroup);
  root.add(visual);

  // Static hitbox
  const hitbox = new THREE.Mesh(
    new THREE.BoxGeometry(0.95, 0.95, 0.8),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  hitbox.position.set(0, 0.46, 0);
  hitbox.userData.interactiveKey = 'laptop';
  root.add(hitbox);

  parent.add(root);

  return {
    root,
    interactiveEntry: {
      key: 'laptop',
      hitbox,
      visual,
      baseY: 0,
    },
    update(elapsedTime) {
      nnGroup.position.y = 0.56 + Math.sin(elapsedTime * 2.2) * 0.04;
      nnGroup.rotation.y = Math.sin(elapsedTime * 0.8) * 0.25;
      nodeMeshes.forEach((node, idx) => {
        const s = 0.85 + 0.35 * Math.sin(elapsedTime * 3.4 + idx * 0.7);
        node.scale.setScalar(s);
      });
    },
  };
}
