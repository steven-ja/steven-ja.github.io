import * as THREE from 'three';
import gsap from 'gsap';
import { PALETTE, THEMES } from '../config/palette.js';

function tweenColor(targetColor, hex, duration = 0.55) {
  const next = new THREE.Color(hex);
  gsap.to(targetColor, { r: next.r, g: next.g, b: next.b, duration, ease: 'power2.out' });
}

/**
 * Creates a crisp CanvasTexture for the glowing neon "STEFANO" wall sign
 */
function createNeonSignTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Subtle dark acrylic backing
  ctx.fillStyle = 'rgba(7, 15, 32, 0.85)';
  ctx.beginPath();
  ctx.roundRect(12, 16, 488, 96, 18);
  ctx.fill();

  ctx.strokeStyle = 'rgba(0, 212, 255, 0.55)';
  ctx.lineWidth = 3;
  ctx.stroke();

  // Glowing neon text
  ctx.font = '700 54px "Space Grotesk", "Inter", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.shadowColor = '#00e5ff';
  ctx.shadowBlur = 22;
  ctx.fillStyle = '#e0faff';
  ctx.fillText('STEFANO.DEV', 256, 66);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

/**
 * Creates a futuristic night-city / starfield window backdrop texture
 */
function createWindowSkylineTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 320;
  const ctx = canvas.getContext('2d');

  const grad = ctx.createLinearGradient(0, 0, 0, 320);
  grad.addColorStop(0, '#020817');
  grad.addColorStop(0.55, '#091b3b');
  grad.addColorStop(1, '#0e3562');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 320);

  // Stars
  for (let i = 0; i < 65; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 190;
    const r = 0.6 + Math.random() * 1.4;
    ctx.fillStyle = `rgba(186, 230, 253, ${0.35 + Math.random() * 0.65})`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Stylized futuristic blue skyline silhouettes
  const towers = [
    [16, 165, 42, 155],
    [66, 125, 36, 195],
    [110, 180, 52, 140],
    [170, 95, 44, 225],
    [224, 150, 56, 170],
    [290, 110, 38, 210],
    [338, 165, 48, 155],
    [396, 130, 42, 190],
    [448, 175, 48, 145],
  ];
  towers.forEach(([x, y, w, h]) => {
    ctx.fillStyle = '#061024';
    ctx.fillRect(x, y, w, h);

    // Subtle cyan top spire / rim
    ctx.fillStyle = 'rgba(0, 229, 255, 0.55)';
    ctx.fillRect(x, y, w, 2);

    // Lit blue windows
    for (let wy = y + 12; wy < 305; wy += 14) {
      for (let wx = x + 6; wx < x + w - 8; wx += 10) {
        if ((wx * 7 + wy * 13) % 5 !== 0) {
          ctx.fillStyle =
            (wx + wy) % 3 === 0 ? 'rgba(56, 189, 248, 0.72)' : 'rgba(99, 102, 241, 0.48)';
          ctx.fillRect(wx, wy, 5, 6);
        }
      }
    }
  });

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Creates a crisp resume clipboard CanvasTexture
 */
function createClipboardTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 320;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#0a162c';
  ctx.fillRect(0, 0, 256, 320);

  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 4;
  ctx.strokeRect(10, 10, 236, 300);

  ctx.fillStyle = '#38bdf8';
  ctx.font = '700 22px "Space Grotesk", sans-serif';
  ctx.fillText('CURRICULUM VITAE', 24, 50);

  ctx.fillStyle = '#94a3b8';
  ctx.font = '500 13px "JetBrains Mono", monospace';
  ctx.fillText('STEFANO GIANNINI', 24, 74);

  // Stylized document lines
  const lines = [105, 125, 145, 180, 200, 220, 255, 275];
  lines.forEach((y, idx) => {
    ctx.fillStyle = idx % 3 === 0 ? '#38bdf8' : 'rgba(148, 163, 184, 0.55)';
    const width = idx % 3 === 0 ? 110 : 175 + ((idx * 17) % 35);
    ctx.fillRect(24, y, width, idx % 3 === 0 ? 7 : 5);
  });

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Builds the dark-blue futuristic isometric room shell, L-desk, window,
 * neon LED trim, PC tower with spinning cyan fans, ergonomic chair, and CV datapad.
 */
export function buildRoomShell(scene, initialTheme = 'dark') {
  const roomGroup = new THREE.Group();
  roomGroup.name = 'RoomRoot';

  const t0 = THEMES[initialTheme] || THEMES.dark;
  const animatedFns = [];
  const introTargets = [];
  const interactiveEntries = [];

  // Shared theme-reactive materials
  const matPlinth = new THREE.MeshStandardMaterial({
    color: t0.basePlinth,
    roughness: 0.72,
    metalness: 0.35,
  });
  const matOuterWall = new THREE.MeshStandardMaterial({
    color: t0.outerWall,
    roughness: 0.65,
    metalness: 0.25,
  });
  const matInnerWall = new THREE.MeshStandardMaterial({
    color: t0.innerWall,
    roughness: 0.78,
    metalness: 0.15,
  });
  const matFloor = new THREE.MeshStandardMaterial({
    color: t0.floorMain,
    roughness: 0.58,
    metalness: 0.22,
  });
  const matDesk = new THREE.MeshStandardMaterial({
    color: t0.deskTop,
    roughness: 0.38,
    metalness: 0.45,
  });
  const matMetalDark = new THREE.MeshStandardMaterial({
    color: t0.metalDark,
    roughness: 0.35,
    metalness: 0.78,
  });
  const matCyanGlow = new THREE.MeshStandardMaterial({
    color: t0.cyanBright,
    emissive: t0.cyanBright,
    emissiveIntensity: t0.cyanEmissiveIntensity,
    roughness: 0.2,
  });
  const matBlueGlow = new THREE.MeshStandardMaterial({
    color: t0.cobalt,
    emissive: t0.cobalt,
    emissiveIntensity: 1.2,
    roughness: 0.25,
  });
  const matBaseLed = new THREE.MeshStandardMaterial({
    color: t0.cyanGlow,
    emissive: t0.cyanGlow,
    emissiveIntensity: t0.baseLedIntensity,
    roughness: 0.25,
  });
  const seamMat = new THREE.MeshStandardMaterial({
    color: t0.floorTileAccent,
    roughness: 0.5,
    metalness: 0.3,
  });
  const rugMat = new THREE.MeshStandardMaterial({
    color: t0.rugBase,
    roughness: 0.92,
    metalness: 0.05,
  });
  const panelMat = new THREE.MeshStandardMaterial({
    color: t0.wallPanel,
    roughness: 0.6,
    metalness: 0.35,
  });
  const matChairFabric = new THREE.MeshStandardMaterial({
    color: t0.chairFabric,
    roughness: 0.78,
    metalness: 0.1,
  });

  // ── 1. Base Plinth & Isometric Floor ────────────────────────────────────
  const baseGroup = new THREE.Group();
  baseGroup.name = 'RoomBase';

  const plinth = new THREE.Mesh(new THREE.BoxGeometry(6.75, 0.22, 6.75), matPlinth);
  plinth.position.set(0, -0.46, 0);
  plinth.receiveShadow = true;
  baseGroup.add(plinth);

  // Glowing cyan perimeter LED strip around the floating base (refined intensity)
  const baseLed = new THREE.Mesh(new THREE.BoxGeometry(6.78, 0.035, 6.78), matBaseLed);
  baseLed.position.set(0, -0.34, 0);
  baseGroup.add(baseLed);

  const floorSlab = new THREE.Mesh(new THREE.BoxGeometry(6.4, 0.34, 6.4), matFloor);
  floorSlab.position.set(0, -0.17, 0);
  floorSlab.receiveShadow = true;
  baseGroup.add(floorSlab);

  // Subtle floor panel seams for sci-fi architectural depth
  for (let i = -2; i <= 2; i += 2) {
    const seamX = new THREE.Mesh(new THREE.BoxGeometry(6.2, 0.008, 0.025), seamMat);
    seamX.position.set(0, 0.004, i);
    baseGroup.add(seamX);

    const seamZ = new THREE.Mesh(new THREE.BoxGeometry(0.025, 0.008, 6.2), seamMat);
    seamZ.position.set(i, 0.004, 0);
    baseGroup.add(seamZ);
  }

  // Futuristic rug with thin cyan/cobalt edge
  const rugBase = new THREE.Mesh(new THREE.BoxGeometry(3.15, 0.025, 2.55), rugMat);
  rugBase.position.set(0.2, 0.015, 0.25);
  rugBase.receiveShadow = true;
  baseGroup.add(rugBase);

  const rugBorder = new THREE.Mesh(new THREE.BoxGeometry(3.22, 0.016, 2.62), matBlueGlow);
  rugBorder.position.set(0.2, 0.01, 0.25);
  baseGroup.add(rugBorder);

  // ── 2. Cutaway Back-Left & Back-Right Walls ─────────────────────────────
  // Back-left wall (x = -3.1)
  const leftWallOuter = new THREE.Mesh(new THREE.BoxGeometry(0.24, 3.6, 6.4), matOuterWall);
  leftWallOuter.position.set(-3.12, 1.8, 0);
  leftWallOuter.castShadow = true;
  leftWallOuter.receiveShadow = true;
  baseGroup.add(leftWallOuter);

  const leftWallInner = new THREE.Mesh(new THREE.BoxGeometry(0.05, 3.55, 6.2), matInnerWall);
  leftWallInner.position.set(-2.98, 1.78, 0);
  leftWallInner.receiveShadow = true;
  baseGroup.add(leftWallInner);

  // Back-right wall (z = -3.1)
  const rightWallOuter = new THREE.Mesh(new THREE.BoxGeometry(6.4, 3.6, 0.24), matOuterWall);
  rightWallOuter.position.set(0, 1.8, -3.12);
  rightWallOuter.castShadow = true;
  rightWallOuter.receiveShadow = true;
  baseGroup.add(rightWallOuter);

  const rightWallInner = new THREE.Mesh(new THREE.BoxGeometry(6.2, 3.55, 0.05), matInnerWall);
  rightWallInner.position.set(0, 1.78, -2.98);
  rightWallInner.receiveShadow = true;
  baseGroup.add(rightWallInner);

  // Corner pillar cap
  const cornerPillar = new THREE.Mesh(new THREE.BoxGeometry(0.28, 3.62, 0.28), matOuterWall);
  cornerPillar.position.set(-3.12, 1.81, -3.12);
  baseGroup.add(cornerPillar);

  // Wall-top metallic cap & recessed cyan cove LED strips
  const ledStripRight = new THREE.Mesh(new THREE.BoxGeometry(5.95, 0.04, 0.04), matCyanGlow);
  ledStripRight.position.set(0.05, 3.38, -2.94);
  baseGroup.add(ledStripRight);

  const ledStripLeft = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.04, 5.95), matCyanGlow);
  ledStripLeft.position.set(-2.94, 3.38, 0.05);
  baseGroup.add(ledStripLeft);

  // Vertical accent light strip in the back corner
  const cornerLed = new THREE.Mesh(new THREE.BoxGeometry(0.05, 3.35, 0.05), matBlueGlow);
  cornerLed.position.set(-2.94, 1.72, -2.94);
  baseGroup.add(cornerLed);

  // ── 3. Panoramic Futuristic Night Window (Back-Left Wall) ───────────────
  const windowFrame = new THREE.Mesh(new THREE.BoxGeometry(0.12, 1.56, 2.38), matMetalDark);
  windowFrame.position.set(-2.94, 2.18, -0.55);
  baseGroup.add(windowFrame);

  const windowSky = new THREE.Mesh(
    new THREE.PlaneGeometry(2.22, 1.4),
    new THREE.MeshBasicMaterial({ map: createWindowSkylineTexture() })
  );
  windowSky.rotation.y = Math.PI / 2;
  windowSky.position.set(-2.875, 2.18, -0.55);
  baseGroup.add(windowSky);

  // Thin vertical mullion bars
  [-1.25, 0.15].forEach((zPos) => {
    const mullion = new THREE.Mesh(new THREE.BoxGeometry(0.05, 1.44, 0.045), matMetalDark);
    mullion.position.set(-2.86, 2.18, zPos);
    baseGroup.add(mullion);
  });

  // Glowing sill trim
  const windowLed = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.03, 2.26), matCyanGlow);
  windowLed.position.set(-2.87, 1.44, -0.55);
  baseGroup.add(windowLed);

  // ── 4. Neon Wall Sign ("STEFANO.DEV") on Back-Right Wall ────────────────
  const neonSign = new THREE.Mesh(
    new THREE.PlaneGeometry(2.15, 0.54),
    new THREE.MeshBasicMaterial({
      map: createNeonSignTexture(),
      transparent: true,
    })
  );
  neonSign.position.set(0.35, 2.75, -2.93);
  baseGroup.add(neonSign);
  animatedFns.push((t) => {
    // Subtle authentic neon pulse
    neonSign.material.opacity = 0.94 + Math.sin(t * 4.5) * 0.04;
  });

  // Floating decorative acoustic/hex wall panels on the right side of the back wall
  const hexPositions = [
    [2.15, 2.55],
    [2.52, 2.32],
    [2.15, 2.1],
    [2.52, 1.88],
  ];
  hexPositions.forEach(([px, py]) => {
    const hex = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.05, 6), panelMat);
    hex.rotation.x = Math.PI / 2;
    hex.position.set(px, py, -2.93);
    baseGroup.add(hex);
  });

  roomGroup.add(baseGroup);

  // ── 5. L-Shaped Futuristic Dark Titanium Desk ───────────────────────────
  const deskGroup = new THREE.Group();
  deskGroup.name = 'DeskGroup';

  // Primary wing (back-right)
  const deskMain = new THREE.Mesh(new THREE.BoxGeometry(3.85, 0.08, 1.15), matDesk);
  deskMain.position.set(0.42, 0.78, -2.28);
  deskMain.castShadow = true;
  deskMain.receiveShadow = true;
  deskGroup.add(deskMain);

  // Under-desk cyan edge glow (primary)
  const deskLedMain = new THREE.Mesh(new THREE.BoxGeometry(3.78, 0.022, 0.025), matCyanGlow);
  deskLedMain.position.set(0.42, 0.735, -1.72);
  deskGroup.add(deskLedMain);

  // Side wing (back-left)
  const deskSide = new THREE.Mesh(new THREE.BoxGeometry(1.12, 0.08, 3.15), matDesk);
  deskSide.position.set(-2.26, 0.78, -0.58);
  deskSide.castShadow = true;
  deskSide.receiveShadow = true;
  deskGroup.add(deskSide);

  // Under-desk cyan edge glow (side)
  const deskLedSide = new THREE.Mesh(new THREE.BoxGeometry(0.025, 0.022, 3.08), matCyanGlow);
  deskLedSide.position.set(-1.71, 0.735, -0.58);
  deskGroup.add(deskLedSide);

  // Corner joiner
  const deskCorner = new THREE.Mesh(new THREE.BoxGeometry(1.25, 0.08, 1.25), matDesk);
  deskCorner.position.set(-2.2, 0.78, -2.22);
  deskCorner.castShadow = true;
  deskCorner.receiveShadow = true;
  deskGroup.add(deskCorner);

  // Sleek dark metallic legs
  const legPositions = [
    [2.24, 0.37, -2.74],
    [2.24, 0.37, -1.82],
    [-2.72, 0.37, -2.74],
    [-2.72, 0.37, 0.9],
    [-1.8, 0.37, 0.9],
  ];
  legPositions.forEach(([lx, ly, lz]) => {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.74, 0.08), matMetalDark);
    leg.position.set(lx, ly, lz);
    leg.castShadow = true;
    deskGroup.add(leg);
  });

  // Under-desk drawer cabinet on the far right
  const drawerUnit = new THREE.Mesh(new THREE.BoxGeometry(0.54, 0.68, 0.85), matOuterWall);
  drawerUnit.position.set(1.94, 0.34, -2.28);
  drawerUnit.castShadow = true;
  drawerUnit.receiveShadow = true;
  deskGroup.add(drawerUnit);
  for (let i = 0; i < 3; i++) {
    const handle = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.02, 0.02), matCyanGlow);
    handle.position.set(1.94, 0.17 + i * 0.2, -1.84);
    deskGroup.add(handle);
  }

  // ── 6. Gaming / ML Workstation PC Tower with 3 Spinning Cyan Fans ───────
  const pcGroup = new THREE.Group();
  pcGroup.name = 'WorkstationPC';
  pcGroup.position.set(1.92, 0.82, -2.32);

  const pcCase = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.72, 0.76), matMetalDark);
  pcCase.position.set(0, 0.36, 0);
  pcCase.castShadow = true;
  pcGroup.add(pcCase);

  const pcGlass = new THREE.Mesh(
    new THREE.PlaneGeometry(0.68, 0.62),
    new THREE.MeshPhysicalMaterial({
      color: 0x0c2448,
      transparent: true,
      opacity: 0.48,
      roughness: 0.1,
      metalness: 0.2,
    })
  );
  pcGlass.rotation.y = -Math.PI / 2;
  pcGlass.position.set(-0.212, 0.36, 0);
  pcGroup.add(pcGlass);

  // Internal cyan LED strip & 3 spinning fans on front face (+Z)
  const fans = [];
  for (let i = 0; i < 3; i++) {
    const fanGroup = new THREE.Group();
    fanGroup.position.set(0, 0.16 + i * 0.2, 0.386);

    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.078, 0.01, 10, 24), matCyanGlow);
    fanGroup.add(ring);

    const blades = new THREE.Group();
    for (let b = 0; b < 4; b++) {
      const blade = new THREE.Mesh(
        new THREE.BoxGeometry(0.12, 0.022, 0.008),
        new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.3, metalness: 0.5 })
      );
      blade.rotation.z = (b * Math.PI) / 4;
      blades.add(blade);
    }
    fanGroup.add(blades);
    fans.push(blades);
    pcGroup.add(fanGroup);
  }

  animatedFns.push((t) => {
    fans.forEach((blades, idx) => {
      blades.rotation.z = t * (4.5 + idx * 0.4);
    });
  });

  deskGroup.add(pcGroup);
  roomGroup.add(deskGroup);
  introTargets.push(deskGroup);

  // ── 7. CV Datapad / Resume Clipboard (Interactive) ──────────────────────
  const clipboardGroup = new THREE.Group();
  clipboardGroup.name = 'Clipboard_Group';
  clipboardGroup.position.set(-2.12, 0.84, 0.62);
  clipboardGroup.rotation.y = 0.35;

  const clipVisual = new THREE.Group();
  const board = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.025, 0.6), matMetalDark);
  board.castShadow = true;
  clipVisual.add(board);

  const page = new THREE.Mesh(
    new THREE.PlaneGeometry(0.4, 0.52),
    new THREE.MeshBasicMaterial({ map: createClipboardTexture() })
  );
  page.rotation.x = -Math.PI / 2;
  page.position.y = 0.015;
  clipVisual.add(page);

  const clipTop = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.03, 0.05), matCyanGlow);
  clipTop.position.set(0, 0.022, -0.26);
  clipVisual.add(clipTop);

  clipboardGroup.add(clipVisual);

  const clipHitbox = new THREE.Mesh(
    new THREE.BoxGeometry(0.62, 0.25, 0.72),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  clipHitbox.position.y = 0.08;
  clipHitbox.userData.interactiveKey = 'clipboard';
  clipboardGroup.add(clipHitbox);

  roomGroup.add(clipboardGroup);
  introTargets.push(clipboardGroup);
  interactiveEntries.push({
    key: 'clipboard',
    hitbox: clipHitbox,
    visual: clipVisual,
    baseY: 0,
  });

  // ── 8. Ergonomic Swiveling Dark-Blue Chair (Interactive Micro-Toy) ──────
  const chairGroup = new THREE.Group();
  chairGroup.name = 'Chair_Group';
  chairGroup.position.set(0.25, 0, -0.78);
  chairGroup.rotation.y = -0.35;

  const chairSwivel = new THREE.Group();

  // 5-star caster base
  for (let i = 0; i < 5; i++) {
    const angle = (i * Math.PI * 2) / 5;
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.04, 0.38), matMetalDark);
    arm.position.set(Math.sin(angle) * 0.18, 0.06, Math.cos(angle) * 0.18);
    arm.rotation.y = angle;
    chairGroup.add(arm);

    const wheel = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.03, 12), matMetalDark);
    wheel.rotation.z = Math.PI / 2;
    wheel.position.set(Math.sin(angle) * 0.34, 0.032, Math.cos(angle) * 0.34);
    chairGroup.add(wheel);
  }
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.045, 0.42, 12), matMetalDark);
  stem.position.y = 0.27;
  chairGroup.add(stem);

  // Swiveling upper seat & backrest
  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.66, 0.1, 0.64), matChairFabric);
  seat.position.set(0, 0.5, 0);
  seat.castShadow = true;
  chairSwivel.add(seat);

  const backrest = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.82, 0.1), matChairFabric);
  backrest.position.set(0, 0.94, 0.28);
  backrest.rotation.x = -0.08;
  backrest.castShadow = true;
  chairSwivel.add(backrest);

  // Cyan headrest accent bar
  const headrestAccent = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.035, 0.03), matCyanGlow);
  headrestAccent.position.set(0, 1.24, 0.23);
  chairSwivel.add(headrestAccent);

  // Armrests
  [-0.36, 0.36].forEach((ax) => {
    const support = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.24, 0.05), matMetalDark);
    support.position.set(ax, 0.62, 0.02);
    chairSwivel.add(support);

    const pad = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.04, 0.38), matMetalDark);
    pad.position.set(ax, 0.74, -0.02);
    chairSwivel.add(pad);
  });

  chairGroup.add(chairSwivel);

  const chairHitbox = new THREE.Mesh(
    new THREE.BoxGeometry(0.85, 1.4, 0.85),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  chairHitbox.position.y = 0.7;
  chairHitbox.userData.interactiveKey = 'chair';
  chairGroup.add(chairHitbox);

  roomGroup.add(chairGroup);
  introTargets.push(chairGroup);
  interactiveEntries.push({
    key: 'chair',
    hitbox: chairHitbox,
    visual: chairSwivel,
    baseY: 0,
    isChair: true,
  });

  animatedFns.push((t) => {
    // Gentle idle chair sway (same cozy detail as sooahs-room-folio)
    if (!chairSwivel.userData.isSpinning) {
      chairSwivel.rotation.y = Math.sin(t * 0.65) * 0.08;
    }
  });

  scene.add(roomGroup);

  return {
    roomGroup,
    introTargets,
    interactiveEntries,
    setTheme(themeName, instant = false) {
      const t = THEMES[themeName] || THEMES.dark;
      const dur = instant ? 0 : 0.55;
      tweenColor(matPlinth.color, t.basePlinth, dur);
      tweenColor(matOuterWall.color, t.outerWall, dur);
      tweenColor(matInnerWall.color, t.innerWall, dur);
      tweenColor(matFloor.color, t.floorMain, dur);
      tweenColor(seamMat.color, t.floorTileAccent, dur);
      tweenColor(rugMat.color, t.rugBase, dur);
      tweenColor(matDesk.color, t.deskTop, dur);
      tweenColor(matMetalDark.color, t.metalDark, dur);
      tweenColor(panelMat.color, t.wallPanel, dur);
      tweenColor(matChairFabric.color, t.chairFabric, dur);
      tweenColor(matCyanGlow.color, t.cyanBright, dur);
      tweenColor(matCyanGlow.emissive, t.cyanBright, dur);
      gsap.to(matCyanGlow, { emissiveIntensity: t.cyanEmissiveIntensity, duration: dur });
      tweenColor(matBaseLed.color, t.cyanGlow, dur);
      tweenColor(matBaseLed.emissive, t.cyanGlow, dur);
      gsap.to(matBaseLed, { emissiveIntensity: t.baseLedIntensity, duration: dur });
    },
    update(elapsedTime) {
      for (const fn of animatedFns) fn(elapsedTime);
    },
  };
}
