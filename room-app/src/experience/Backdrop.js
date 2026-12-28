import * as THREE from 'three';
import gsap from 'gsap';
import { THEMES } from '../config/palette.js';

function tweenColor(targetColor, hex, duration = 0.55) {
  const next = new THREE.Color(hex);
  gsap.to(targetColor, { r: next.r, g: next.g, b: next.b, duration, ease: 'power2.out' });
}

/**
 * Dual-Theme Futuristic Background:
 * 1. Gradient sky dome (Midnight Deep-Space <-> Arctic Sky Horizon)
 * 2. Animated radial-fading cyber-grid horizon beneath the floating room
 * 3. Floating quantum particle field with gentle pointer parallax
 */
export function createBackdrop(scene, prefersReducedMotion = false, initialTheme = 'dark') {
  const backdropGroup = new THREE.Group();
  backdropGroup.name = 'FuturisticBackdrop';

  const t0 = THEMES[initialTheme] || THEMES.dark;

  // 1. Gradient sky dome
  const skyGeo = new THREE.SphereGeometry(55, 32, 24);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uTime: { value: 0 },
      uZenith: { value: new THREE.Color(t0.spaceZenith) },
      uMid: { value: new THREE.Color(t0.spaceMid) },
      uHorizon: { value: new THREE.Color(t0.spaceHorizon) },
      uGlow: { value: new THREE.Color(t0.gridGlow) },
      uGlowStrength: { value: initialTheme === 'light' ? 0.07 : 0.11 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldPosition;
      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPosition = worldPos.xyz;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uZenith;
      uniform vec3 uMid;
      uniform vec3 uHorizon;
      uniform vec3 uGlow;
      uniform float uGlowStrength;
      varying vec3 vWorldPosition;

      void main() {
        vec3 dir = normalize(vWorldPosition);
        float h = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);

        vec3 col = mix(uHorizon, uMid, smoothstep(0.32, 0.58, h));
        col = mix(col, uZenith, smoothstep(0.55, 0.92, h));

        float horizonBand = exp(-pow((dir.y + 0.08) * 5.2, 2.0));
        float wave = 0.85 + 0.15 * sin(dir.x * 3.0 + uTime * 0.35);
        col += uGlow * horizonBand * uGlowStrength * wave;

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const skyDome = new THREE.Mesh(skyGeo, skyMat);
  backdropGroup.add(skyDome);

  // 2. Animated cyber-grid horizon plane
  const gridGeo = new THREE.PlaneGeometry(64, 64, 1, 1);
  gridGeo.rotateX(-Math.PI / 2);
  const gridMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: initialTheme === 'light' ? THREE.NormalBlending : THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uPrimary: { value: new THREE.Color(t0.gridGlow) },
      uSecondary: { value: new THREE.Color(t0.gridSecondary) },
      uOpacity: { value: t0.gridOpacity },
    },
    vertexShader: /* glsl */ `
      varying vec2 vWorldXZ;
      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldXZ = worldPos.xz;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uPrimary;
      uniform vec3 uSecondary;
      uniform float uOpacity;
      varying vec2 vWorldXZ;

      float gridLine(vec2 coord, float spacing, float thickness) {
        vec2 g = abs(fract(coord / spacing - 0.5) - 0.5) / fwidth(coord / spacing);
        float line = min(g.x, g.y);
        return 1.0 - min(line / thickness, 1.0);
      }

      void main() {
        float dist = length(vWorldXZ);
        float innerMask = smoothstep(3.0, 6.0, dist);
        float outerFade = 1.0 - smoothstep(10.0, 30.0, dist);

        vec2 movingCoord = vWorldXZ + vec2(0.0, uTime * 0.18);
        float minorGrid = gridLine(movingCoord, 1.25, 1.1) * 0.22;
        float majorGrid = gridLine(movingCoord, 5.0, 1.4) * 0.42;

        float pulse = exp(-pow(fract(dist * 0.06 - uTime * 0.08) * 14.0 - 1.5, 2.0));
        vec3 color = mix(uSecondary, uPrimary, clamp(majorGrid + pulse * 0.8, 0.0, 1.0));

        float alpha = (minorGrid + majorGrid + pulse * 0.16) * outerFade * (0.35 + 0.65 * innerMask);
        if (alpha < 0.005) discard;
        gl_FragColor = vec4(color, alpha * uOpacity);
      }
    `,
  });
  const cyberGrid = new THREE.Mesh(gridGeo, gridMat);
  cyberGrid.position.y = -1.65;
  backdropGroup.add(cyberGrid);

  // Concentric orbital rings
  const ring1Mat = new THREE.MeshBasicMaterial({
    color: t0.ring1Color,
    transparent: true,
    opacity: t0.ring1Opacity,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const ring1 = new THREE.Mesh(new THREE.RingGeometry(5.6, 5.65, 96), ring1Mat);
  ring1.rotation.x = -Math.PI / 2;
  ring1.position.y = -1.1;
  backdropGroup.add(ring1);

  const ring2Mat = new THREE.MeshBasicMaterial({
    color: t0.ring2Color,
    transparent: true,
    opacity: t0.ring2Opacity,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const ring2 = new THREE.Mesh(new THREE.RingGeometry(7.2, 7.24, 96), ring2Mat);
  ring2.rotation.x = -Math.PI / 2;
  ring2.position.y = -1.35;
  backdropGroup.add(ring2);

  // 3. Floating quantum particle field
  const particleCount = prefersReducedMotion ? 120 : 280;
  const positions = new Float32Array(particleCount * 3);
  const scales = new Float32Array(particleCount);
  const phases = new Float32Array(particleCount);
  const colorChoices = new Uint8Array(particleCount);
  const colors = new Float32Array(particleCount * 3);

  for (let i = 0; i < particleCount; i++) {
    const radius = 5.4 + Math.random() * 14.5;
    const theta = Math.random() * Math.PI * 2;
    const y = -2.0 + Math.random() * 11.5;

    positions[i * 3] = Math.cos(theta) * radius;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = Math.sin(theta) * radius;

    scales[i] = 0.5 + Math.random() * 1.6;
    phases[i] = Math.random() * Math.PI * 2;

    const pick = Math.random();
    colorChoices[i] = pick < 0.55 ? 0 : pick < 0.85 ? 1 : 2;
  }

  function applyParticleColors(themeName) {
    const cfg = THEMES[themeName] || THEMES.dark;
    const palette = cfg.particleColors.map((hex) => new THREE.Color(hex));
    for (let i = 0; i < particleCount; i++) {
      const c = palette[colorChoices[i]];
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }
    if (particleGeo.attributes.color) {
      particleGeo.attributes.color.needsUpdate = true;
    }
  }

  const particleGeo = new THREE.BufferGeometry();
  particleGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  particleGeo.setAttribute('aScale', new THREE.BufferAttribute(scales, 1));
  particleGeo.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));
  particleGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  applyParticleColors(initialTheme);

  const particleMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: t0.particleAdditive ? THREE.AdditiveBlending : THREE.NormalBlending,
    vertexColors: true,
    uniforms: {
      uTime: { value: 0 },
      uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
      uAlphaScale: { value: initialTheme === 'light' ? 0.62 : 0.85 },
    },
    vertexShader: /* glsl */ `
      attribute float aScale;
      attribute float aPhase;
      uniform float uTime;
      uniform float uPixelRatio;
      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vColor = color;
        vec3 pos = position;
        pos.y += sin(uTime * 0.45 + aPhase) * 0.35;
        pos.x += cos(uTime * 0.25 + aPhase * 1.3) * 0.18;

        vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
        gl_Position = projectionMatrix * mvPosition;
        gl_PointSize = aScale * 34.0 * uPixelRatio * (1.0 / max(-mvPosition.z, 1.0));
        vAlpha = 0.45 + 0.45 * sin(uTime * 1.2 + aPhase);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uAlphaScale;
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - vec2(0.5));
        if (d > 0.5) discard;
        float strength = pow(1.0 - d * 2.0, 2.2);
        gl_FragColor = vec4(vColor, strength * vAlpha * uAlphaScale);
      }
    `,
  });

  const particles = new THREE.Points(particleGeo, particleMat);
  backdropGroup.add(particles);

  scene.add(backdropGroup);

  const targetParallax = { x: 0, y: 0 };

  return {
    backdropGroup,
    setPointer(ndcX, ndcY) {
      targetParallax.x = ndcX * 0.35;
      targetParallax.y = ndcY * 0.22;
    },
    setTheme(themeName, instant = false) {
      const cfg = THEMES[themeName] || THEMES.dark;
      const dur = instant ? 0 : 0.55;

      tweenColor(skyMat.uniforms.uZenith.value, cfg.spaceZenith, dur);
      tweenColor(skyMat.uniforms.uMid.value, cfg.spaceMid, dur);
      tweenColor(skyMat.uniforms.uHorizon.value, cfg.spaceHorizon, dur);
      tweenColor(skyMat.uniforms.uGlow.value, cfg.gridGlow, dur);
      gsap.to(skyMat.uniforms.uGlowStrength, {
        value: themeName === 'light' ? 0.07 : 0.11,
        duration: dur,
      });

      gridMat.blending = themeName === 'light' ? THREE.NormalBlending : THREE.AdditiveBlending;
      gridMat.needsUpdate = true;
      tweenColor(gridMat.uniforms.uPrimary.value, cfg.gridGlow, dur);
      tweenColor(gridMat.uniforms.uSecondary.value, cfg.gridSecondary, dur);
      gsap.to(gridMat.uniforms.uOpacity, { value: cfg.gridOpacity, duration: dur });

      tweenColor(ring1Mat.color, cfg.ring1Color, dur);
      gsap.to(ring1Mat, { opacity: cfg.ring1Opacity, duration: dur });
      tweenColor(ring2Mat.color, cfg.ring2Color, dur);
      gsap.to(ring2Mat, { opacity: cfg.ring2Opacity, duration: dur });

      applyParticleColors(themeName);
      particleMat.blending = cfg.particleAdditive ? THREE.AdditiveBlending : THREE.NormalBlending;
      particleMat.needsUpdate = true;
      gsap.to(particleMat.uniforms.uAlphaScale, {
        value: themeName === 'light' ? 0.62 : 0.85,
        duration: dur,
      });
    },
    update(elapsedTime) {
      const t = prefersReducedMotion ? elapsedTime * 0.2 : elapsedTime;
      skyMat.uniforms.uTime.value = t;
      gridMat.uniforms.uTime.value = t;
      particleMat.uniforms.uTime.value = t;

      particles.rotation.y += (targetParallax.x * 0.12 - particles.rotation.y) * 0.03;
      particles.position.y += (targetParallax.y * 0.25 - particles.position.y) * 0.03;
      ring1.rotation.z = t * 0.04;
      ring2.rotation.z = -t * 0.025;
    },
    onResize() {
      particleMat.uniforms.uPixelRatio.value = Math.min(window.devicePixelRatio || 1, 2);
    },
  };
}
