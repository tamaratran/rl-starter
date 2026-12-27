// The walk-through's room and lighting, viewed through the benchmark's click camera.
import * as THREE from 'three';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';
import { build, compose, configure, MATERIALS, photographs, type Scene } from './components/walkScene';

type Frame = {
  room: Scene;
  position: [number, number, number];
  turns: number;
  width: number;
  height: number;
  focal: number;
  middle: [number, number];
};

const renderer = new THREE.WebGLRenderer({ antialias: true });
configure(renderer);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(62, 1, 5, 6000);
const film = compose(renderer, scene, camera);
const materials = photographs(MATERIALS, renderer);
const lighting = new RGBELoader().loadAsync(MATERIALS + '/light.hdr').then((sky) => {
  const generator = new THREE.PMREMGenerator(renderer);
  scene.environment = generator.fromEquirectangular(sky).texture;
  scene.environmentIntensity = 0.55;
  generator.dispose();
  sky.dispose();
});

export async function draw({ room, position, turns, width, height, focal, middle }: Frame) {
  await lighting;
  const group = build(room, materials).room;
  scene.add(group);
  // Wait for every photograph, including normal and roughness maps, before the first frame.
  const maps = new Set<THREE.Texture>();
  group.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      for (const texture of [obj.material.map, obj.material.normalMap, obj.material.roughnessMap]) {
        if (texture && !texture.isDataTexture) maps.add(texture);
      }
    }
  });
  if ([...maps].some((map) => !map.image)) {
    await new Promise<void>((resolve, reject) => {
      THREE.DefaultLoadingManager.onLoad = resolve;
      THREE.DefaultLoadingManager.onError = (url) => reject(new Error('Missing material ' + url));
    });
  }
  camera.position.set(...position);
  camera.rotation.y = -turns * Math.PI / 2;
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(height / (2 * focal)));
  camera.setViewOffset(width, height, width / 2 - middle[0], height / 2 - middle[1], width, height);
  renderer.setSize(width, height);
  film.setSize(width, height);
  film.render();
  const png = renderer.domElement.toDataURL().split(',')[1];
  scene.remove(group);
  group.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.geometry.dispose();
      // Only the ceiling and light panels have per-frame materials.
      if (!obj.castShadow && !obj.receiveShadow) obj.material.dispose();
    }
    if (obj instanceof THREE.SpotLight) obj.dispose();
  });
  return png;
}
