import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';

/**
 * AssetLoader faithful to `sooahs-room-folio`:
 * - Uses Three.js LoadingManager, GLTFLoader, and DRACOLoader
 * - Automatically detects an optional drop-in custom Blender export at `./models/room.glb`
 * - Falls back cleanly to the procedural Three.js scene when no custom .glb is present
 */
export class AssetLoader {
  constructor({ onProgress, onComplete } = {}) {
    this.onProgress = onProgress || (() => {});
    this.onComplete = onComplete || (() => {});

    this.manager = new THREE.LoadingManager(
      () => this.onComplete(),
      (_url, loaded, total) => {
        if (total > 0) this.onProgress(loaded / total);
      }
    );

    this.dracoLoader = new DRACOLoader(this.manager);
    this.dracoLoader.setDecoderPath('./draco/');

    this.gltfLoader = new GLTFLoader(this.manager);
    this.gltfLoader.setDRACOLoader(this.dracoLoader);
  }

  /**
   * Attempts to load an optional Blender GLB override (e.g. room-app/public/models/room.glb).
   * Returns the parsed GLTF or null if none is provided so the procedural scene boots seamlessly.
   */
  async loadOptionalCustomRoom(modelUrl = './models/room.glb') {
    try {
      const head = await fetch(modelUrl, { method: 'HEAD' });
      const contentType = head.headers.get('content-type') || '';
      if (!head.ok || contentType.includes('text/html')) {
        return null;
      }

      return await new Promise((resolve, reject) => {
        this.gltfLoader.load(
          modelUrl,
          (gltf) => resolve(gltf),
          (xhr) => {
            if (xhr.total) this.onProgress(xhr.loaded / xhr.total);
          },
          (err) => reject(err)
        );
      });
    } catch {
      return null;
    }
  }

  dispose() {
    this.dracoLoader.dispose();
  }
}
