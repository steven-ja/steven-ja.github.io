# Optional Blender → Three.js `.glb` Override Guide

The 3D room currently runs out-of-the-box with stylized Three.js procedural geometry and live animated `CanvasTexture` screens. Whenever you want to swap in a custom Blender-modeled & baked room (following [`andrewwoan/sooahs-room-folio`](https://github.com/andrewwoan/sooahs-room-folio)), `AssetLoader.js` and `Experience.js` are already pre-wired for it.

## 1. Dark-Blue Color Palette (Blender Materials)
- **Walls / Outer Shell**: `#0B1324` / `#101B33` (Roughness `0.7–0.85`)
- **Desk / Hardware**: `#152036` / `#0E1628` (Metallic `0.5–0.8`, Roughness `0.3–0.4`)
- **Neon / Emissive Accents**: `#00E5FF` (Cyan) & `#38BDF8` (Electric Blue), Emission Strength `2.0–4.0`
- **Rim / Key Lighting**: Cool white `#CCEEFF` key + `#6366F1` indigo rim

## 2. Interactive Mesh Naming Convention
Name your interactive objects/groups in Blender with one of these prefixes + `_Raycaster` (or `_Hover`) so `Experience.js` automatically wires hover animations, tooltips, and modals:

| Blender Object Name | Action Triggered |
|---|---|
| `Guitar_Raycaster` | Opens **Music & Spotify** modal + plays guitar strum |
| `Monitors_Raycaster` | Opens **Investing & Quant Finance** modal |
| `QuantumSphere_Raycaster` | Opens **About & Education** modal |
| `Bookshelf_Raycaster` | Opens **Blog & Notes Hub** modal |
| `Laptop_Raycaster` | Opens **Experience & Skills** modal |
| `Clipboard_Raycaster` | Opens `files/Stefano_Giannini.pdf` |
| `Chair_Hover` | Spins ergonomic chair 360° on click |

## 3. Export & Drop-In
1. In Blender: **File → Export → glTF 2.0 (.glb)**.
2. Enable **Compression (Draco)** and WebP textures for fast web loading.
3. Save the exported file to `room-app/public/models/room.glb`.
4. Run `npm --prefix room-app run build` — `AssetLoader` will automatically detect and render your custom `.glb` instead of the procedural room.
