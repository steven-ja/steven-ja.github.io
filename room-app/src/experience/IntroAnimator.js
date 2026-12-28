import gsap from 'gsap';

/**
 * Staggered GSAP room & prop entrance animation inspired by `sooahs-room-folio`.
 * Keeps raycasting locked until entrance completes to avoid mid-flight interaction bugs.
 */
export function runIntroAnimation({
  roomGroup,
  propRoots,
  camera,
  controls,
  defaultCameraPos,
  defaultTarget,
  prefersReducedMotion,
  onComplete,
}) {
  if (prefersReducedMotion) {
    camera.position.copy(defaultCameraPos);
    controls.target.copy(defaultTarget);
    controls.update();
    onComplete?.();
    return;
  }

  // Start slightly elevated & zoomed out
  camera.position.set(
    defaultCameraPos.x * 1.28,
    defaultCameraPos.y * 1.25,
    defaultCameraPos.z * 1.28
  );
  controls.target.copy(defaultTarget);
  controls.enabled = false;

  // Hide interactive props at scale 0 before popping them in
  propRoots.forEach((p) => {
    p.scale.set(0.001, 0.001, 0.001);
  });

  roomGroup.position.y = -0.7;

  const tl = gsap.timeline({
    onComplete: () => {
      controls.enabled = true;
      onComplete?.();
    },
  });

  tl.to(
    roomGroup.position,
    {
      y: 0,
      duration: 0.95,
      ease: 'power3.out',
    },
    0
  );

  tl.to(
    camera.position,
    {
      x: defaultCameraPos.x,
      y: defaultCameraPos.y,
      z: defaultCameraPos.z,
      duration: 1.35,
      ease: 'power3.out',
      onUpdate: () => controls.update(),
    },
    0
  );

  propRoots.forEach((p, idx) => {
    tl.to(
      p.scale,
      {
        x: 1,
        y: 1,
        z: 1,
        duration: 0.6,
        ease: 'back.out(1.75)',
      },
      0.32 + idx * 0.08
    );
  });
}
