import * as THREE from 'three';
import { PALETTE } from '../../config/palette.js';

/**
 * Live animated HTML5 CanvasTexture rendering dark-blue candlesticks + ARIMA forecast curve
 */
function createStockChartCanvas() {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');

  // Seed initial synthetic price series
  const candles = [];
  let price = 148;
  for (let i = 0; i < 34; i++) {
    const open = price;
    const delta = (Math.sin(i * 0.45) * 3.2) + (Math.cos(i * 0.17) * 2.4) + (Math.random() - 0.46) * 6;
    const close = Math.max(95, Math.min(205, open + delta));
    const high = Math.max(open, close) + 2 + Math.random() * 6;
    const low = Math.min(open, close) - 2 - Math.random() * 6;
    candles.push({ open, close, high, low });
    price = close;
  }

  let lastUpdate = 0;

  function draw(elapsedTime) {
    // Update candlesticks smoothly ~6 times/sec for lively yet cheap GPU uploads
    if (elapsedTime - lastUpdate < 0.18 && lastUpdate !== 0) return false;
    lastUpdate = elapsedTime;

    // Subtle live tick on the newest candle
    const last = candles[candles.length - 1];
    const nudge = Math.sin(elapsedTime * 2.7) * 1.4 + (Math.random() - 0.48) * 2.2;
    last.close = Math.max(100, Math.min(205, last.close + nudge));
    last.high = Math.max(last.high, last.close + 1.5);
    last.low = Math.min(last.low, last.close - 1.5);

    // Every ~3.2s shift a fresh candle in
    if (Math.floor(elapsedTime / 3.2) !== Math.floor((elapsedTime - 0.18) / 3.2)) {
      candles.shift();
      const open = last.close;
      const close = Math.max(105, Math.min(198, open + (Math.random() - 0.46) * 8));
      candles.push({
        open,
        close,
        high: Math.max(open, close) + 3,
        low: Math.min(open, close) - 3,
      });
    }

    // Background
    ctx.fillStyle = PALETTE.screenBg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Subtle grid
    ctx.strokeStyle = PALETTE.chartGrid;
    ctx.lineWidth = 1;
    for (let gx = 32; gx < 512; gx += 48) {
      ctx.beginPath();
      ctx.moveTo(gx, 36);
      ctx.lineTo(gx, 232);
      ctx.stroke();
    }
    for (let gy = 48; gy < 232; gy += 36) {
      ctx.beginPath();
      ctx.moveTo(16, gy);
      ctx.lineTo(496, gy);
      ctx.stroke();
    }

    // Header HUD bar
    ctx.fillStyle = '#0c1b36';
    ctx.fillRect(0, 0, 512, 32);
    ctx.fillStyle = '#38bdf8';
    ctx.font = '700 14px "JetBrains Mono", monospace';
    ctx.fillText('QUANT // ARIMA + MONTE CARLO LIVE', 14, 21);

    const pct = ((last.close - candles[0].open) / candles[0].open) * 100;
    ctx.fillStyle = pct >= 0 ? PALETTE.chartBull : PALETTE.chartBear;
    ctx.textAlign = 'right';
    ctx.fillText(`${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%`, 496, 21);
    ctx.textAlign = 'left';

    const mapY = (val) => 224 - ((val - 85) / 135) * 182;

    // Draw candles
    candles.forEach((c, idx) => {
      const x = 22 + idx * 11.4;
      const isBull = c.close >= c.open;
      ctx.strokeStyle = isBull ? PALETTE.chartBull : PALETTE.chartBear;
      ctx.fillStyle = isBull ? PALETTE.chartBull : PALETTE.chartBear;
      ctx.lineWidth = 1.6;

      // Wick
      ctx.beginPath();
      ctx.moveTo(x + 3.5, mapY(c.high));
      ctx.lineTo(x + 3.5, mapY(c.low));
      ctx.stroke();

      // Body
      const yTop = mapY(Math.max(c.open, c.close));
      const yBot = mapY(Math.min(c.open, c.close));
      ctx.fillRect(x, yTop, 7, Math.max(3, yBot - yTop));
    });

    // Cyan moving-average & dashed ARIMA forecast projection on right side
    ctx.strokeStyle = PALETTE.chartForecast;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    candles.forEach((c, idx) => {
      const x = 25.5 + idx * 11.4;
      const y = mapY((c.open + c.close) * 0.5);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Forecast cone
    const startX = 25.5 + (candles.length - 1) * 11.4;
    const startY = mapY(last.close);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(494, startY - 34);
    ctx.lineTo(494, startY + 26);
    ctx.closePath();
    ctx.fill();

    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = '#00e5ff';
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(494, startY - 12 + Math.sin(elapsedTime) * 6);
    ctx.stroke();
    ctx.setLineDash([]);

    return true;
  }

  draw(0);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return { texture, draw };
}

/**
 * Secondary vertical ticker / portfolio allocation screen texture
 */
function createTickerCanvas() {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 384;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#050c1d';
  ctx.fillRect(0, 0, 256, 384);

  ctx.fillStyle = '#0d1e3d';
  ctx.fillRect(0, 0, 256, 40);
  ctx.fillStyle = '#38bdf8';
  ctx.font = '700 15px "JetBrains Mono", monospace';
  ctx.fillText('PORTFOLIO TELEMETRY', 18, 25);

  const tickers = [
    ['NVDA', '+3.42%', '#10b981'],
    ['AAPL', '+1.18%', '#10b981'],
    ['MSFT', '+0.94%', '#10b981'],
    ['SPY ', '+0.62%', '#10b981'],
    ['BTC ', '+2.85%', '#38bdf8'],
    ['VIX ', '-4.10%', '#f43f5e'],
  ];

  tickers.forEach(([sym, chg, col], i) => {
    const y = 76 + i * 44;
    ctx.fillStyle = 'rgba(15, 31, 61, 0.9)';
    ctx.fillRect(14, y - 24, 228, 34);
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '700 15px "JetBrains Mono", monospace';
    ctx.fillText(sym, 24, y - 2);
    ctx.fillStyle = col;
    ctx.textAlign = 'right';
    ctx.fillText(chg, 230, y - 2);
    ctx.textAlign = 'left';
  });

  // Mini bar chart footer
  for (let b = 0; b < 10; b++) {
    const bh = 18 + ((b * 19) % 42);
    ctx.fillStyle = b % 2 === 0 ? '#38bdf8' : '#2563eb';
    ctx.fillRect(20 + b * 22, 368 - bh, 14, bh);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

/**
 * Dual-Monitor Quant Trading Desk + Mechanical Backlit Keyboard & Mouse
 * Clicking opens Investing & Quant Finance modal.
 */
export function createStockMonitorsProp(parent) {
  const root = new THREE.Group();
  root.name = 'Monitors_Raycaster';
  root.position.set(0.28, 0.82, -2.35);

  const visual = new THREE.Group();

  const matFrame = new THREE.MeshStandardMaterial({
    color: PALETTE.metalDark,
    roughness: 0.3,
    metalness: 0.78,
  });
  const matCyanGlow = new THREE.MeshStandardMaterial({
    color: PALETTE.cyanBright,
    emissive: PALETTE.cyanBright,
    emissiveIntensity: 1.5,
  });

  // ── Monitor Stand Arm ───────────────────────────────────────────────────
  const basePlate = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.03, 0.32), matFrame);
  basePlate.position.set(0, 0.015, -0.15);
  visual.add(basePlate);

  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.04, 0.65, 12), matFrame);
  pole.position.set(0, 0.34, -0.2);
  visual.add(pole);

  // ── Primary Ultrawide Candlestick Screen ────────────────────────────────
  const mainBezel = new THREE.Mesh(new THREE.BoxGeometry(1.62, 0.84, 0.055), matFrame);
  mainBezel.position.set(0.08, 0.72, -0.12);
  mainBezel.castShadow = true;
  visual.add(mainBezel);

  const chartScreen = createStockChartCanvas();
  const mainDisplay = new THREE.Mesh(
    new THREE.PlaneGeometry(1.52, 0.75),
    new THREE.MeshBasicMaterial({ map: chartScreen.texture })
  );
  mainDisplay.position.set(0.08, 0.72, -0.09);
  visual.add(mainDisplay);

  // Subtle cyan backlight bar behind main monitor
  const backGlow = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.04, 0.02), matCyanGlow);
  backGlow.position.set(0.08, 0.72, -0.155);
  visual.add(backGlow);

  // ── Secondary Vertical Ticker Monitor (Left angled) ─────────────────────
  const sideGroup = new THREE.Group();
  sideGroup.position.set(-1.02, 0.72, 0.02);
  sideGroup.rotation.y = 0.34;

  const sideBezel = new THREE.Mesh(new THREE.BoxGeometry(0.54, 0.82, 0.05), matFrame);
  sideBezel.castShadow = true;
  sideGroup.add(sideBezel);

  const sideDisplay = new THREE.Mesh(
    new THREE.PlaneGeometry(0.47, 0.74),
    new THREE.MeshBasicMaterial({ map: createTickerCanvas() })
  );
  sideDisplay.position.z = 0.027;
  sideGroup.add(sideDisplay);
  visual.add(sideGroup);

  // ── Desk Pad + Glowing Blue Mechanical Keyboard + Mouse ─────────────────
  const deskMat = new THREE.Mesh(
    new THREE.BoxGeometry(1.5, 0.012, 0.56),
    new THREE.MeshStandardMaterial({ color: 0x091326, roughness: 0.9 })
  );
  deskMat.position.set(0.02, 0.006, 0.25);
  visual.add(deskMat);

  const kbBody = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.032, 0.24), matFrame);
  kbBody.position.set(-0.08, 0.024, 0.26);
  kbBody.castShadow = true;
  visual.add(kbBody);

  const kbGlow = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.01, 0.18), matCyanGlow);
  kbGlow.position.set(-0.08, 0.041, 0.26);
  visual.add(kbGlow);

  const mouse = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.035, 0.16), matFrame);
  mouse.position.set(0.48, 0.024, 0.26);
  visual.add(mouse);

  const mouseLed = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.008, 0.06), matCyanGlow);
  mouseLed.position.set(0.48, 0.044, 0.24);
  visual.add(mouseLed);

  root.add(visual);

  // Static hitbox wrapping both monitors
  const hitbox = new THREE.Mesh(
    new THREE.BoxGeometry(2.35, 1.25, 0.95),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  hitbox.position.set(-0.18, 0.62, 0.02);
  hitbox.userData.interactiveKey = 'monitors';
  root.add(hitbox);

  parent.add(root);

  return {
    root,
    interactiveEntry: {
      key: 'monitors',
      hitbox,
      visual,
      baseY: 0,
    },
    update(elapsedTime) {
      if (chartScreen.draw(elapsedTime)) {
        chartScreen.texture.needsUpdate = true;
      }
    },
  };
}
