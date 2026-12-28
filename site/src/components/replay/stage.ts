import * as T from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';

export interface Replay {
  duration: number;
  draw: (seconds: number) => string;
  walk?: (command: string) => void;
  note?: (seconds: number) => number;
}

export type Stage = { scene: T.Scene; camera: T.PerspectiveCamera };

export function solid(parent: T.Object3D, geo: T.BufferGeometry, color: string, x = 0, y = 0, z = 0) {
  const mesh = new T.Mesh(geo, new T.MeshStandardMaterial({ color, roughness: 0.42 }));
  mesh.position.set(x, y, z);
  mesh.castShadow = mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

export function block(
  parent: T.Object3D,
  color: string,
  x: number,
  y: number,
  z: number,
  width: number,
  height: number,
  depth: number,
  radius = 0,
) {
  const shape = radius
    ? new RoundedBoxGeometry(width, height, depth, 2, radius)
    : new T.BoxGeometry(width, height, depth);
  return solid(parent, shape, color, x, y, z);
}

export function disc(
  parent: T.Object3D,
  color: string,
  x: number,
  y: number,
  z: number,
  radius: number,
  height: number,
) {
  return solid(parent, new T.CylinderGeometry(radius, radius, height, 64), color, x, y, z);
}

export function label(
  parent: T.Object3D,
  word: string,
  x: number,
  y: number,
  z: number,
  size: number,
  color = '#243038',
) {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 128;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = color;
  ctx.font = 'bold 94px sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(word, 128, 68, 250);
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  const plane = new T.Mesh(
    new T.PlaneGeometry(2 * size, size),
    new T.MeshBasicMaterial({ map, transparent: true, depthWrite: false }),
  );
  plane.position.set(x, y, z);
  plane.rotation.x = -Math.PI / 2;
  parent.add(plane);
  return plane;
}

export function tabletop({ scene, camera }: Stage, x: number, y: number, z: number) {
  scene.background = new T.Color('#526f6d');
  camera.position.set(x, y, z);
  camera.lookAt(0, 0, 0);
  const table = block(scene, '#365758', 0, -0.65, 0, 100, 0.4, 100);
  table.castShadow = false;
  table.material.roughness = 1;
  const sun = new T.DirectionalLight(0xffefdb, 2.4);
  sun.position.set(-6, 12, 5);
  sun.castShadow = true;
  Object.assign(sun.shadow.camera, { left: -8, right: 8, bottom: -8, top: 8, near: 1, far: 32 });
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.normalBias = 0.018;
  const rim = new T.DirectionalLight(0xd8efff, 1.6);
  rim.position.set(3, 4, -5);
  scene.add(sun, rim);
}

export function dispose(scene: T.Scene) {
  scene.traverse((node) => {
    if (node instanceof T.DirectionalLight) node.shadow.dispose();
    if (node instanceof T.InstancedMesh) node.dispose();
    if (node instanceof T.Mesh) {
      node.geometry.dispose();
      node.material.map?.dispose();
      node.material.dispose();
    }
  });
}
