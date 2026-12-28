import * as THREE from 'three';
import { PALETTE } from '../../config/palette.js';

/**
 * Sleek Dark-Steel Cyber Bookshelf with Glowing Cyan Book Spines & Floating Datapad
 * Clicking opens the Blog & Notes Hub modal (populated dynamically from Hugo posts).
 */
export function createBookshelfProp(parent) {
  const root = new THREE.Group();
  root.name = 'Bookshelf_Raycaster';
  root.position.set(-2.52, 0, 2.02);
  root.rotation.y = Math.PI / 2;

  const visual = new THREE.Group();

  const matFrame = new THREE.MeshStandardMaterial({
    color: PALETTE.metalDark,
    roughness: 0.35,
    metalness: 0.72,
  });
  const matShelf = new THREE.MeshStandardMaterial({
    color: PALETTE.deskTop,
    roughness: 0.45,
    metalness: 0.4,
  });
  const matCyanGlow = new THREE.MeshStandardMaterial({
    color: PALETTE.cyanBright,
    emissive: PALETTE.cyanBright,
    emissiveIntensity: 1.45,
  });
  const matBlueGlow = new THREE.MeshStandardMaterial({
    color: PALETTE.electricBlue,
    emissive: PALETTE.cobalt,
    emissiveIntensity: 1.2,
  });

  // Side uprights & back panel
  const width = 1.38;
  const height = 2.08;
  const depth = 0.46;

  [-width / 2, width / 2].forEach((sx) => {
    const upright = new THREE.Mesh(new THREE.BoxGeometry(0.06, height, depth), matFrame);
    upright.position.set(sx, height / 2, 0);
    upright.castShadow = true;
    upright.receiveShadow = true;
    visual.add(upright);
  });

  const backBoard = new THREE.Mesh(new THREE.BoxGeometry(width, height, 0.03), matFrame);
  backBoard.position.set(0, height / 2, -depth / 2 + 0.015);
  visual.add(backBoard);

  // 5 Horizontal shelves + thin cyan LED edge under top shelf
  const shelfYs = [0.06, 0.56, 1.06, 1.56, 2.04];
  shelfYs.forEach((sy) => {
    const shelf = new THREE.Mesh(new THREE.BoxGeometry(width, 0.045, depth), matShelf);
    shelf.position.set(0, sy, 0);
    shelf.castShadow = true;
    shelf.receiveShadow = true;
    visual.add(shelf);
  });

  const topLed = new THREE.Mesh(new THREE.BoxGeometry(width - 0.1, 0.02, 0.02), matCyanGlow);
  topLed.position.set(0, 2.01, depth / 2 - 0.02);
  visual.add(topLed);

  // Stylized dark-navy & cobalt books with glowing spine strips across 3 shelves
  const bookColors = [0x0f2547, 0x16325c, 0x1e3a6e, 0x122645, 0x1e293b];
  const shelfConfigs = [
    { y: 0.585, count: 9, leanLast: true },
    { y: 1.085, count: 8, leanLast: false },
    { y: 1.585, count: 7, leanLast: true },
  ];

  shelfConfigs.forEach((cfg, sIdx) => {
    let cursorX = -width / 2 + 0.12;
    for (let i = 0; i < cfg.count; i++) {
      const bw = 0.075 + ((i + sIdx) % 3) * 0.018;
      const bh = 0.3 + ((i * 7 + sIdx * 3) % 4) * 0.032;
      const bd = 0.28 + ((i + sIdx) % 2) * 0.04;

      const bookGroup = new THREE.Group();
      const bookMat = new THREE.MeshStandardMaterial({
        color: bookColors[(i + sIdx) % bookColors.length],
        roughness: 0.6,
        metalness: 0.2,
      });
      const book = new THREE.Mesh(new THREE.BoxGeometry(bw, bh, bd), bookMat);
      book.castShadow = true;
      bookGroup.add(book);

      // Glowing thin spine indicator (cyan or cobalt)
      if ((i + sIdx) % 2 === 0) {
        const spine = new THREE.Mesh(
          new THREE.BoxGeometry(bw * 0.65, 0.024, 0.012),
          (i + sIdx) % 4 === 0 ? matCyanGlow : matBlueGlow
        );
        spine.position.set(0, bh * 0.22, bd / 2 + 0.004);
        bookGroup.add(spine);
      }

      bookGroup.position.set(cursorX + bw / 2, cfg.y + bh / 2, 0.02);
      if (cfg.leanLast && i === cfg.count - 1) {
        bookGroup.rotation.z = -0.22;
        bookGroup.position.x += 0.06;
      }
      visual.add(bookGroup);
      cursorX += bw + 0.024;
    }
  });

  // Glowing Floating Blog Datapad hovering above the top shelf
  const datapad = new THREE.Group();
  datapad.position.set(0, 2.34, 0.04);

  const tabletBody = new THREE.Mesh(new THREE.BoxGeometry(0.54, 0.36, 0.03), matFrame);
  tabletBody.rotation.x = -0.18;
  datapad.add(tabletBody);

  const tabletScreen = new THREE.Mesh(
    new THREE.PlaneGeometry(0.48, 0.3),
    new THREE.MeshBasicMaterial({ color: 0x0b254a })
  );
  tabletScreen.position.set(0, 0, 0.018);
  tabletBody.add(tabletScreen);

  // Mini glowing article bars on datapad
  for (let l = 0; l < 4; l++) {
    const line = new THREE.Mesh(new THREE.PlaneGeometry(0.36 - l * 0.04, 0.024), matCyanGlow);
    line.position.set(-0.02, 0.08 - l * 0.055, 0.021);
    tabletBody.add(line);
  }

  visual.add(datapad);
  root.add(visual);

  // Static hitbox
  const hitbox = new THREE.Mesh(
    new THREE.BoxGeometry(1.55, 2.65, 0.72),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  hitbox.position.set(0, 1.32, 0.05);
  hitbox.userData.interactiveKey = 'bookshelf';
  root.add(hitbox);

  parent.add(root);

  return {
    root,
    interactiveEntry: {
      key: 'bookshelf',
      hitbox,
      visual,
      baseY: 0,
    },
    update(elapsedTime) {
      datapad.position.y = 2.34 + Math.sin(elapsedTime * 2.1 + 0.6) * 0.045;
      datapad.rotation.y = Math.sin(elapsedTime * 0.9) * 0.14;
    },
  };
}
