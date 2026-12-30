// Offscreen camera for the VM tools. Only pixels cross the VM boundary.
import * as THREE from 'three';
import { hotelMotion } from './components/hotelMotion';
import { officeMotion } from './components/officeMotion';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';
import { clone } from 'three/examples/jsm/utils/SkeletonUtils.js';
import { attachDetails, build, compose, configure, MATERIALS, photographs, type Scene } from './components/walkScene';

type Vector = [number, number, number];
export type Frame = {
  world: string;
  room?: Scene;
  width: number;
  height: number;
  position: Vector;
  target?: Vector;
  up?: Vector;
  turns?: number;
  rotation?: Vector;
  focal?: number;
  fov?: number;
  middle?: [number, number];
  near?: number;
  far?: number;
  time?: number;
  state?: unknown;
};

const renderer = new THREE.WebGLRenderer({ antialias: true });
configure(renderer);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera();
const film = compose(renderer, scene, camera);
const materials = photographs(MATERIALS, renderer);
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const assets = new Map<string, GLTF>();
const lighting = new RGBELoader().loadAsync(MATERIALS + '/light.hdr').then((sky) => {
  const generator = new THREE.PMREMGenerator(renderer);
  scene.environment = generator.fromEquirectangular(sky).texture;
  generator.dispose();
  sky.dispose();
});

async function setup(frame: Frame) {
  const { world } = frame;
  const data: Scene = frame.room ?? await fetch('/rl/scenes/' + world + '.json').then(r => r.json());
  const base = build(data, materials);
  const layers = new THREE.Group();
  layers.add(base.room);
  const detailPath = '/rl/scenes/details/' + world + '.glb';
  let mixer: THREE.AnimationMixer | undefined;
  let details: THREE.Group | undefined;
  if (data.details !== false && !data.night) {
    if (!assets.has(world)) assets.set(world, await loader.loadAsync(detailPath));
    const asset = assets.get(world)!;
    details = clone(asset.scene) as THREE.Group;
    attachDetails(base, details);
    if (asset.animations.length && !data.dance) {
      mixer = new THREE.AnimationMixer(details);
      for (const clip of asset.animations) mixer.clipAction(clip).play();
    }
  }
  const turn = data.turn;
  const indoor = turn && !turn.sky && !turn.open;
  scene.environmentIntensity = data.night ? 0.06 : turn?.sky ? 0.04 : indoor ? 1 : 0.55;
  scene.background = indoor ? scene.environment : new THREE.Color(turn?.open ?? (turn?.sky ? '#040404' : '#111'));
  scene.backgroundBlurriness = indoor ? 0.35 : 0;
  scene.fog = data.night ? new THREE.FogExp2('#624674', 0.00027) : null;
  const quake = data.cracks && hotelMotion(base.room, data, data.cracks);
  const props = data.poses && officeMotion(data, base.movers);
  if (data.lights === 'hotel') scene.environmentIntensity = 0.29;
  if (data.lights === 'office') scene.environmentIntensity = 0.4;
  scene.add(layers);
  return { ...base, layers, details, mixer, quake, props, data, loader, detailPath, camera };
}

export type View = Awaited<ReturnType<typeof setup>>;
type Adapter = (view: View, frame: Frame) => void | Promise<void>;
const adapters = import.meta.glob<Adapter>('./observations/*.ts', { eager: true, import: 'default' });

function release({ layers, details, mixer }: View) {
  scene.remove(layers);
  mixer?.stopAllAction();
  // The GLB clones share geometry and materials with the cached source asset.
  details?.removeFromParent();
  layers.traverse((obj) => {
    if (obj instanceof THREE.Mesh || obj instanceof THREE.Points) {
      obj.geometry.dispose();
      if (obj.material instanceof THREE.MeshBasicMaterial || obj instanceof THREE.Points) {
        obj.material.map?.dispose();
        obj.material.dispose();
      } else if (!obj.castShadow && !obj.receiveShadow && !Array.isArray(obj.material)) {
        obj.material.dispose();
      }
    }
    if (obj instanceof THREE.SpotLight || obj instanceof THREE.DirectionalLight) obj.dispose();
  });
}

let current: View | undefined;
let cachedWorld: string | undefined;
export async function draw(frame: Frame) {
  const { width, height, position, focal, middle, world } = frame;
  await lighting;
  if (!current || frame.room || cachedWorld !== world) {
    if (current) release(current);
    // Wait for every local texture before taking the first picture.
    const ready = new Promise<void>((resolve, reject) => {
      const manager = THREE.DefaultLoadingManager;
      manager.onLoad = resolve;
      manager.onError = (url) => reject(new Error('Missing asset ' + url));
      manager.itemStart('scene');
    });
    current = await setup(frame);
    cachedWorld = frame.room ? undefined : world;
    THREE.DefaultLoadingManager.itemEnd('scene');
    await ready;
  }
  camera.position.set(...position);
  camera.up.set(...(frame.up ?? [0, 1, 0] as Vector));
  camera.rotation.set(...(frame.rotation ?? [0, -(frame.turns ?? 0) * Math.PI / 2, 0] as Vector), 'YXZ');
  if (frame.target) camera.lookAt(...frame.target);
  camera.near = frame.near ?? 5;
  camera.far = frame.far ?? (current.data.turn?.sky ? 50000 : 9000);
  camera.fov = focal ? THREE.MathUtils.radToDeg(2 * Math.atan(height / (2 * focal))) : frame.fov ?? 62;
  const [cx, cy] = middle ?? [width / 2, height / 2];
  camera.setViewOffset(width, height, width / 2 - cx, height / 2 - cy, width, height);
  if (renderer.domElement.width !== width || renderer.domElement.height !== height) {
    renderer.setSize(width, height);
    film.setSize(width, height);
  }
  current.quake?.(frame.time ?? 0);
  current.props?.(frame.time ?? 0);
  current.mixer?.setTime(frame.time ?? 0);
  await adapters['./observations/' + world + '.ts']?.(current, frame);
  if (current.data.night) renderer.render(scene, camera);
  else film.render();
  return renderer.domElement.toDataURL().split(',')[1];
}
