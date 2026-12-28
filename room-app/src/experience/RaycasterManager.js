import * as THREE from 'three';
import gsap from 'gsap';
import { INTERACTIVE_OBJECTS } from '../config/links.js';

/**
 * RaycasterManager modeled on `sooahs-room-folio`:
 * - Raycasts against STATIC invisible hitboxes (eliminating hover-vibration bugs)
 * - Distinguishes clicks from OrbitControls drags via pointerdown->pointerup delta
 * - Plays smooth GSAP hover bounce/scale animations on the visual meshes
 * - Fires hover/select callbacks for Tooltip, AudioManager, and ModalManager
 */
export class RaycasterManager {
  constructor({ camera, domElement, entries, onHoverChange, onSelect }) {
    this.camera = camera;
    this.domElement = domElement;
    this.entries = entries;
    this.onHoverChange = onHoverChange || (() => {});
    this.onSelect = onSelect || (() => {});

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(-10, -10);
    this.hitboxes = entries.map((e) => e.hitbox);
    this.entryByKey = new Map(entries.map((e) => [e.key, e]));

    this.enabled = false;
    this.currentHover = null;
    this.pointerDownPos = { x: 0, y: 0 };
    this.clientPos = { x: 0, y: 0 };

    this._onPointerMove = this._onPointerMove.bind(this);
    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);
    this._onPointerLeave = this._onPointerLeave.bind(this);

    domElement.addEventListener('pointermove', this._onPointerMove);
    domElement.addEventListener('pointerdown', this._onPointerDown);
    domElement.addEventListener('pointerup', this._onPointerUp);
    domElement.addEventListener('pointerleave', this._onPointerLeave);
  }

  setEnabled(flag) {
    this.enabled = flag;
    if (!flag && this.currentHover) {
      this._animateHoverOut(this.currentHover);
      this.currentHover = null;
      this.domElement.style.cursor = 'grab';
      this.onHoverChange(null, this.clientPos);
    }
  }

  _updatePointer(event) {
    const rect = this.domElement.getBoundingClientRect();
    this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    this.clientPos.x = event.clientX;
    this.clientPos.y = event.clientY;
  }

  _onPointerMove(event) {
    this._updatePointer(event);
    if (!this.enabled) return;

    this.raycaster.setFromCamera(this.pointer, this.camera);
    const intersects = this.raycaster.intersectObjects(this.hitboxes, false);
    const hitKey = intersects.length > 0 ? intersects[0].object.userData.interactiveKey : null;
    const nextEntry = hitKey ? this.entryByKey.get(hitKey) || null : null;

    if (nextEntry !== this.currentHover) {
      if (this.currentHover) this._animateHoverOut(this.currentHover);
      this.currentHover = nextEntry;
      if (this.currentHover) this._animateHoverIn(this.currentHover);
      this.domElement.style.cursor = this.currentHover ? 'pointer' : 'grab';
      const meta = this.currentHover ? INTERACTIVE_OBJECTS[this.currentHover.key] : null;
      this.onHoverChange(meta, this.clientPos, this.currentHover?.key || null);
    } else if (this.currentHover) {
      const meta = INTERACTIVE_OBJECTS[this.currentHover.key];
      this.onHoverChange(meta, this.clientPos, this.currentHover.key);
    }
  }

  _onPointerDown(event) {
    this._updatePointer(event);
    this.pointerDownPos.x = event.clientX;
    this.pointerDownPos.y = event.clientY;
  }

  _onPointerUp(event) {
    if (!this.enabled) return;
    const dx = event.clientX - this.pointerDownPos.x;
    const dy = event.clientY - this.pointerDownPos.y;
    // Ignore drags (OrbitControls rotations)
    if (Math.hypot(dx, dy) > 8) return;

    this._updatePointer(event);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const intersects = this.raycaster.intersectObjects(this.hitboxes, false);
    if (intersects.length === 0) return;

    const hitKey = intersects[0].object.userData.interactiveKey;
    const entry = this.entryByKey.get(hitKey);
    if (!entry) return;

    if (entry.isChair) {
      this._spinChair(entry);
    }

    const meta = INTERACTIVE_OBJECTS[hitKey];
    if (meta) {
      this.onSelect(meta, hitKey);
    }
  }

  _onPointerLeave() {
    if (this.currentHover) {
      this._animateHoverOut(this.currentHover);
      this.currentHover = null;
      this.domElement.style.cursor = 'grab';
      this.onHoverChange(null, this.clientPos, null);
    }
  }

  _animateHoverIn(entry) {
    gsap.killTweensOf(entry.visual.scale);
    gsap.killTweensOf(entry.visual.position);
    gsap.to(entry.visual.scale, {
      x: 1.055,
      y: 1.055,
      z: 1.055,
      duration: 0.35,
      ease: 'back.out(2.2)',
    });
    gsap.to(entry.visual.position, {
      y: entry.baseY + 0.06,
      duration: 0.32,
      ease: 'power2.out',
    });
  }

  _animateHoverOut(entry) {
    gsap.killTweensOf(entry.visual.scale);
    gsap.killTweensOf(entry.visual.position);
    gsap.to(entry.visual.scale, {
      x: 1,
      y: 1,
      z: 1,
      duration: 0.28,
      ease: 'power2.out',
    });
    gsap.to(entry.visual.position, {
      y: entry.baseY,
      duration: 0.28,
      ease: 'power2.out',
    });
  }

  _spinChair(entry) {
    entry.visual.userData.isSpinning = true;
    gsap.to(entry.visual.rotation, {
      y: entry.visual.rotation.y + Math.PI * 2,
      duration: 0.9,
      ease: 'back.out(1.4)',
      onComplete: () => {
        entry.visual.userData.isSpinning = false;
      },
    });
  }

  dispose() {
    this.domElement.removeEventListener('pointermove', this._onPointerMove);
    this.domElement.removeEventListener('pointerdown', this._onPointerDown);
    this.domElement.removeEventListener('pointerup', this._onPointerUp);
    this.domElement.removeEventListener('pointerleave', this._onPointerLeave);
  }
}
