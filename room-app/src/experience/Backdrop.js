import * as THREE from 'three';
import { PALETTE } from '../config/palette.js';

/**
 * Futuristic Background:
 * 1. Deep-space midnight gradient sky dome (custom GLSL)
 * 2. Animated radial-fading cyber-grid horizon beneath the floating room (custom GLSL)
 * 3. Floating cyan & indigo quantum particle field with gentle pointer parallax
 */
export function createBackdrop(scene, prefersReducedMotion = false) {
  const backdropGroup = new THREE.Group();
  backdropGroup.name = 'FuturisticBackdrop';

  // 1. Deep-space gradient sky dome
  const skyGeo = new THREE.SphereGeometry(55, 32, 24);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uTime: { value: 0 },
      uZenith: { value: new THREE.Color(PALETTE.spaceZenith) },
      uMid: { value: new THREE.Color(PALETTE.spaceMid) },
      uHorizon: { value: new THREE.Color(PALETTE.spaceHorizon) },
      uGlow: { value: new THREE.Color(PALETTE.gridGlow) },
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
      varying vec3 vWorldPosition;

      void main() {
        vec3 dir = normalize(vWorldPosition);
        float h = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);

        // Smooth vertical midnight gradient
        vec3 col = mix(uHorizon, uMid, smoothstep(0.32, 0.58, h));
        col = mix(col, uZenith, smoothstep(0.55, 0.92, h));

        // Subtle animated atmospheric horizon band
        float horizonBand = exp(-pow((dir.y + 0.08) * 5.2, 2.0));
        float wave = 0.85 + 0.15 * sin(dir.x * 3.0 + uTime * 0.35);
        col += uGlow * horizonBand * 0.11 * wave;

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const skyDome = new THREE.Mesh(skyGeo, skyMat);
  backdropGroup.add(skyDome);

  // 2. Animated cyber-grid horizon plane floating below the room
  const gridGeo = new THREE.PlaneGeometry(64, 64, 1, 1);
  gridGeo.rotateX(-Math.PI / 2);
  const gridMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uPrimary: { value: new THREE.Color(PALETTE.gridGlow) },
      uSecondary: { value: new THREE.Color(PALETTE.gridSecondary) },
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
      varying vec2 vWorldXZ;

      float gridLine(vec2 coord, float spacing, float thickness) {
        vec2 g = abs(fract(coord / spacing - 0.5) - 0.5) / fwidth(coord / spacing);
        float line = min(g.x, g.y);
        return 1.0 - min(line / thickness, 1.0);
      }

      void main() {
        float dist = length(vWorldXZ);
        // Subtle radial fade: hollow directly underneath plinth, glowing mid-ring, fading out to horizon
        float innerMask = smoothstep(3.0, 6.0, dist);
        float outerFade = 1.0 - smoothstep(10.0, 30.0, dist);

        vec2 movingCoord = vWorldXZ + vec2(0.0, uTime * 0.18);
        float minorGrid = gridLine(movingCoord, 1.25, 1.1) * 0.22;
        float majorGrid = gridLine(movingCoord, 5.0, 1.4) * 0.42;

        // Expanding radar / quantum wave ring
        float pulse = exp(-pow(fract(dist * 0.06 - uTime * 0.08) * 14.0 - 1.5, 2.0));
        vec3 color = mix(uSecondary, uPrimary, clamp(majorGrid + pulse * 0.8, 0.0, 1.0));

        float alpha = (minorGrid + majorGrid + pulse * 0.16) * outerFade * (0.35 + 0.65 * innerMask);
        if (alpha < 0.005) discard;
        gl_FragColor = vec4(color, alpha * 0.68);
      }
    `,
  });
  const cyberGrid = new THREE.Mesh(gridGeo, gridMat);
  cyberGrid.position.y = -1.65;
  backdropGroup.add(cyberGrid);

  // Subtle glowing concentric orbital rings framing the floating diorama
  const ringMat = new THREE.MeshBasicMaterial({
    color: PALETTE.cyanGlow,
    transparent: true,
    opacity: 0.18,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const ring1 = new THREE.Mesh(new THREE.RingGeometry(5.6, 5.65, 96), ringMat);
  ring1.rotation.x = -Math.PI / 2;
  ring1.position.y = -1.1;
  backdropGroup.add(ring1);

  const ring2 = new THREE.Mesh(
    new THREE.RingGeometry(7.2, 7.24, 96),
    new THREE.MeshBasicMaterial({
      color: PALETTE.indigoRim,
      transparent: true,
      opacity: 0.14,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  );
  ring2.rotation.x = -Math.PI / 2;
  ring2.position.y = -1.35;
  backdropGroup.add(ring2);

  // 3. Floating quantum particle field
  const particleCount = prefersReducedMotion ? 120 : 280;
  const positions = new Float32Array(particleCount * 3);
  const scales = new Float32Array(particleCount);
  const phases = new Float32Array(particleCount);
  const colors = new Float32Array(particleCount * 3);

  const cCyan = new THREE.Color(PALETTE.cyanBright);
  const cBlue = new THREE.Color(PALETTE.electricBlue);
  const cIndigo = new THREE.Color(PALETTE.indigoRim);

  for (let i = 0; i < particleCount; i++) {
    // Distribute around the room in a wide shell, keeping the interior clear
    const radius = 5.4 + Math.random() * 14.5;
    const theta = Math.random() * Math.PI * 2;
    const y = -2.0 + Math.random() * 11.5;

    positions[i * 3] = Math.cos(theta) * radius;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = Math.sin(theta) * radius;

    scales[i] = 0.5 + Math.random() * 1.6;
    phases[i] = Math.random() * Math.PI * 2;

    const pick = Math.random();
    const c = pick < 0.55 ? cCyan : pick < 0.85 ? cBlue : cIndigo;
    colors[i * 3] = c.r;
    colors[i * 3 + 1] = c.g;
    colors[i * 3 + 2] = c.b;
  }

  const particleGeo = new THREE.BufferGeometry();
  particleGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  particleGeo.setAttribute('aScale', new THREE.BufferAttribute(scales, 1));
  particleGeo.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));
  particleGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const particleMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexColors: true,
    uniforms: {
      uTime: { value: 0 },
      uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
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
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - vec2(0.5));
        if (d > 0.5) discard;
        float strength = pow(1.0 - d * 2.0, 2.2);
        gl_FragColor = vec4(vColor, strength * vAlpha * 0.85);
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
    update(elapsedTime) {
      const t = prefersReducedMotion ? elapsedTime * 0.2 : elapsedTime;
      skyMat.uniforms.uTime.value = t;
      gridMat.uniforms.uTime.value = t;
      particleMat.uniforms.uTime.value = t;

      // Subtle parallax drift on quantum particles
      particles.rotation.y += ((targetParallax.x * 0.12) - particles.rotation.y) * 0.03;
      particles.position.y += ((targetParallax.y * 0.25) - particles.position.y) * 0.03;
      ring1.rotation.z = t * 0.04;
      ring2.rotation.z = -t * 0.025;
    },
    onResize() {
      particleMat.uniforms.uPixelRatio.value = Math.min(window.devicePixelRatio || 1, 2);
    },
  };
}
