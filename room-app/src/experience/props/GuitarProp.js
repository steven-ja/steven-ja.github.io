import * as THREE from 'three';
import { PALETTE } from '../../config/palette.js';

/**
 * Midnight-Blue Electric Guitar on A-Frame Stand + Dark Glowing Mini Amp
 * Hovering pulses the equalizer & floor audio ring; clicking opens Music / Spotify modal.
 */
export function createGuitarProp(parent) {
  const root = new THREE.Group();
  root.name = 'Guitar_Raycaster';
  root.position.set(2.25, 0, -0.35);
  root.rotation.y = 0.52;

  const visual = new THREE.Group();

  const matMetal = new THREE.MeshStandardMaterial({
    color: PALETTE.metalDark,
    roughness: 0.32,
    metalness: 0.8,
  });
  const matGuitarBody = new THREE.MeshStandardMaterial({
    color: 0x1d4ed8,
    emissive: 0x0a2563,
    emissiveIntensity: 0.45,
    roughness: 0.22,
    metalness: 0.55,
  });
  const matPickguard = new THREE.MeshStandardMaterial({
    color: PALETTE.guitarPickguard,
    roughness: 0.35,
    metalness: 0.35,
  });
  const matNeck = new THREE.MeshStandardMaterial({
    color: PALETTE.guitarNeck,
    roughness: 0.5,
    metalness: 0.2,
  });
  const matCyanGlow = new THREE.MeshStandardMaterial({
    color: PALETTE.cyanBright,
    emissive: PALETTE.cyanBright,
    emissiveIntensity: 1.7,
    roughness: 0.2,
  });

  // ── A-frame stand ───────────────────────────────────────────────────────
  const standLeft = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.72, 10), matMetal);
  standLeft.position.set(-0.18, 0.34, -0.05);
  standLeft.rotation.z = -0.18;
  standLeft.rotation.x = 0.14;
  visual.add(standLeft);

  const standRight = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.72, 10), matMetal);
  standRight.position.set(0.18, 0.34, -0.05);
  standRight.rotation.z = 0.18;
  standRight.rotation.x = 0.14;
  visual.add(standRight);

  const standBack = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.72, 10), matMetal);
  standBack.position.set(0, 0.34, -0.25);
  standBack.rotation.x = -0.28;
  visual.add(standBack);

  // ── Stylized Midnight-Blue Electric Guitar ──────────────────────────────
  const guitar = new THREE.Group();
  guitar.position.set(-0.08, 0.62, 0.02);
  guitar.rotation.x = -0.14;
  guitar.rotation.z = 0.06;

  // Extruded stylized Strat-like double-cutaway silhouette
  const bodyShape = new THREE.Shape();
  bodyShape.moveTo(0, -0.42);
  bodyShape.bezierCurveTo(0.28, -0.42, 0.34, -0.16, 0.24, 0.02);
  bodyShape.bezierCurveTo(0.18, 0.12, 0.24, 0.22, 0.2, 0.31);
  bodyShape.bezierCurveTo(0.16, 0.37, 0.09, 0.26, 0.07, 0.2);
  bodyShape.lineTo(-0.07, 0.2);
  bodyShape.bezierCurveTo(-0.09, 0.3, -0.19, 0.44, -0.23, 0.35);
  bodyShape.bezierCurveTo(-0.27, 0.24, -0.18, 0.12, -0.24, 0.0);
  bodyShape.bezierCurveTo(-0.34, -0.18, -0.28, -0.42, 0, -0.42);

  const bodyGeo = new THREE.ExtrudeGeometry(bodyShape, {
    depth: 0.075,
    bevelEnabled: true,
    bevelThickness: 0.016,
    bevelSize: 0.014,
    bevelSegments: 3,
  });
  bodyGeo.center();

  const bodyMesh = new THREE.Mesh(bodyGeo, matGuitarBody);
  bodyMesh.castShadow = true;
  guitar.add(bodyMesh);

  // Pickguard & glowing electric cyan trim
  const pickguard = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.3, 0.012), matPickguard);
  pickguard.position.set(0.03, -0.04, 0.052);
  guitar.add(pickguard);

  // 3 Pickups with subtle cyan coils
  [-0.14, -0.04, 0.06].forEach((py) => {
    const pickup = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.036, 0.018), matCyanGlow);
    pickup.position.set(0, py, 0.058);
    guitar.add(pickup);
  });

  // Bridge & knobs
  const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.15, 0.05, 0.02), matMetal);
  bridge.position.set(0, -0.24, 0.056);
  guitar.add(bridge);

  // Neck & Fretboard
  const neck = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.78, 0.035), matNeck);
  neck.position.set(0, 0.64, 0.01);
  neck.castShadow = true;
  guitar.add(neck);

  // Glowing cyan fret markers
  for (let f = 0; f < 5; f++) {
    const inlay = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.006, 8), matCyanGlow);
    inlay.rotation.x = Math.PI / 2;
    inlay.position.set(0, 0.32 + f * 0.14, 0.03);
    guitar.add(inlay);
  }

  // Headstock
  const headstock = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.24, 0.032), matGuitarBody);
  headstock.position.set(0.02, 1.12, 0.006);
  headstock.rotation.z = -0.12;
  headstock.castShadow = true;
  guitar.add(headstock);

  // Strings
  const stringMat = new THREE.MeshBasicMaterial({ color: 0xbae6fd });
  for (let s = -2; s <= 2; s++) {
    const str = new THREE.Mesh(new THREE.BoxGeometry(0.003, 1.32, 0.003), stringMat);
    str.position.set(s * 0.013, 0.42, 0.062);
    guitar.add(str);
  }

  visual.add(guitar);

  // ── Dark Cyber Mini Amp with Animated Equalizer Bars ────────────────────
  const ampGroup = new THREE.Group();
  ampGroup.position.set(0.42, 0, -0.14);
  ampGroup.rotation.y = -0.25;

  const ampCabinet = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.48, 0.32), matMetal);
  ampCabinet.position.y = 0.24;
  ampCabinet.castShadow = true;
  ampCabinet.receiveShadow = true;
  ampGroup.add(ampCabinet);

  const ampGrill = new THREE.Mesh(
    new THREE.BoxGeometry(0.39, 0.3, 0.02),
    new THREE.MeshStandardMaterial({ color: PALETTE.ampGrill, roughness: 0.85 })
  );
  ampGrill.position.set(0, 0.2, 0.162);
  ampGroup.add(ampGrill);

  // Speaker cone ring glow
  const speakerRing = new THREE.Mesh(new THREE.TorusGeometry(0.1, 0.008, 10, 24), matCyanGlow);
  speakerRing.position.set(0, 0.2, 0.175);
  ampGroup.add(speakerRing);

  // Animated EQ LED bars on the top amp control strip
  const eqBars = [];
  for (let i = 0; i < 6; i++) {
    const bar = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.065, 0.015), matCyanGlow);
    bar.position.set(-0.15 + i * 0.06, 0.41, 0.165);
    ampGroup.add(bar);
    eqBars.push(bar);
  }

  visual.add(ampGroup);

  // Subtle glowing floor audio ring
  const audioRing = new THREE.Mesh(
    new THREE.RingGeometry(0.55, 0.6, 40),
    new THREE.MeshBasicMaterial({
      color: PALETTE.cyanBright,
      transparent: true,
      opacity: 0.22,
      side: THREE.DoubleSide,
    })
  );
  audioRing.rotation.x = -Math.PI / 2;
  audioRing.position.set(0.1, 0.015, -0.05);
  visual.add(audioRing);

  root.add(visual);

  // Static invisible hitbox (prevents GSAP hover twitch)
  const hitbox = new THREE.Mesh(
    new THREE.BoxGeometry(1.15, 1.85, 0.85),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  hitbox.position.set(0.12, 0.92, -0.05);
  hitbox.userData.interactiveKey = 'guitar';
  root.add(hitbox);

  parent.add(root);

  return {
    root,
    interactiveEntry: {
      key: 'guitar',
      hitbox,
      visual,
      baseY: 0,
    },
    update(elapsedTime) {
      eqBars.forEach((bar, idx) => {
        const s = 0.35 + 0.65 * Math.abs(Math.sin(elapsedTime * 3.8 + idx * 0.9));
        bar.scale.y = s;
      });
      audioRing.material.opacity = 0.16 + 0.1 * Math.sin(elapsedTime * 2.4);
    },
  };
}
