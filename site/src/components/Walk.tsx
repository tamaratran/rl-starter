import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

type Paint = string | { pattern: string; color: string; size: number };
type Solid =
  | { kind: 'box'; low: number[]; high: number[]; color: Paint }
  | { kind: 'rod'; a: number[]; b: number[]; radius: number; color: Paint }
  | { kind: 'egg'; middle: number[]; radii: number[]; color: Paint }
  | { kind: 'can'; x: number; z: number; foot: number; top: number; wide: number; narrow: number; color: Paint };
type Scene = { floor: number; wall: number; half: number; pace: number; solids: Solid[] };

const CEILING = -440; // the environment's walls have no top; the page gives the room a ceiling here

// The environment measures x right, y down and z ahead of the eye; three.js has y up and z behind.
const at = (p: number[]) => new THREE.Vector3(p[0], -p[1], -p[2]);

const grain = (base: string, kind: string) => {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 512;
  const d = canvas.getContext('2d')!;
  d.fillStyle = base;
  d.fillRect(0, 0, 512, 512);
  let seed = 7;
  const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  if (kind === 'planks') {
    for (let board = 0; board < 4; board++) {
      d.fillStyle = `rgba(${random() < 0.5 ? '255,240,215' : '60,30,10'},${0.05 + random() * 0.1})`;
      d.fillRect(board * 128, 0, 128, 512);
      for (let line = 0; line < 46; line++) {
        const x = board * 128 + random() * 128;
        d.strokeStyle = `rgba(70,40,15,${0.05 + random() * 0.12})`;
        d.lineWidth = 0.6 + random() * 1.4;
        d.beginPath();
        d.moveTo(x, 0);
        d.bezierCurveTo(x + random() * 8 - 4, 170, x + random() * 8 - 4, 340, x + random() * 6 - 3, 512);
        d.stroke();
      }
      d.fillStyle = 'rgba(30,15,5,0.55)';
      d.fillRect(board * 128, 0, 2.5, 512);
      d.fillRect(board * 128, ((board * 173) % 512) | 0, 128, 2.5);
    }
  } else {
    for (let k = 0; k < 500; k++) {
      d.fillStyle = `rgba(255,255,255,${random() * 0.05})`;
      d.fillRect(random() * 512, random() * 512, 30, 30);
    }
    d.strokeStyle = 'rgba(120,125,128,0.9)';
    d.lineWidth = 7;
    d.strokeRect(0, 0, 512, 512);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
};

const skin = (paint: Paint, across = 1, along = 1, slab = false) => {
  if (typeof paint !== 'string') {
    const map = grain(paint.color, paint.pattern);
    const planks = paint.pattern === 'planks';
    map.repeat.set(across / (paint.size * (planks ? 4 : 1)), along / (planks ? 420 : paint.size));
    return new THREE.MeshStandardMaterial({ map, roughness: planks ? 0.55 : 0.18, metalness: 0 });
  }
  const color = new THREE.Color(paint);
  const hsl = { h: 0, s: 0, l: 0 };
  color.getHSL(hsl);
  const steel = !slab && hsl.s < 0.16 && hsl.l > 0.42 && hsl.l < 0.84; // a wall is painted, not steel
  const dark = hsl.l < 0.2;
  return new THREE.MeshStandardMaterial({
    color,
    metalness: steel ? 0.85 : 0,
    roughness: steel ? 0.32 : dark ? 0.25 : hsl.l > 0.84 ? 0.3 : 0.62,
  });
};

const build = (data: Scene) => {
  const room = new THREE.Group();
  for (const each of data.solids) {
    let mesh: THREE.Mesh;
    if (each.kind === 'box') {
      const low = [...each.low];
      low[1] = Math.max(low[1], CEILING);
      const size = each.high.map((v, k) => Math.max(v - low[k], 0.5));
      const thin = size.indexOf(Math.min(...size));
      const [across, along] = thin === 1 ? [size[0], size[2]] : thin === 2 ? [size[0], size[1]] : [size[2], size[1]];
      mesh = new THREE.Mesh(new THREE.BoxGeometry(size[0], size[1], size[2]), skin(each.color, across, along, across * along > 400000));
      mesh.position.copy(at(low.map((v, k) => v + size[k] / 2)));
    } else if (each.kind === 'rod') {
      const a = at(each.a);
      const b = at(each.b);
      mesh = new THREE.Mesh(new THREE.CapsuleGeometry(each.radius, a.distanceTo(b), 8, 20), skin(each.color));
      mesh.position.copy(a).add(b).multiplyScalar(0.5);
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
    } else if (each.kind === 'egg') {
      mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 40, 28), skin(each.color));
      mesh.scale.set(each.radii[0], each.radii[1], each.radii[2]);
      mesh.position.copy(at(each.middle));
    } else {
      const tall = Math.abs(each.foot - each.top);
      mesh = new THREE.Mesh(new THREE.CylinderGeometry(each.narrow, each.wide, tall, 48), skin(each.color));
      mesh.position.set(each.x, -(each.foot + each.top) / 2, -each.z);
    }
    mesh.castShadow = mesh.receiveShadow = true;
    room.add(mesh);
  }
  const middle = -(data.wall - data.half);
  const ceiling = new THREE.Mesh(
    new THREE.PlaneGeometry(data.half * 2, data.half * 2),
    new THREE.MeshStandardMaterial({ color: '#f4f1ea', roughness: 0.9 }),
  );
  ceiling.rotation.x = Math.PI / 2;
  ceiling.position.set(0, -CEILING, middle);
  room.add(ceiling);
  for (const [x, z] of [[-430, -330], [430, -330], [-430, 330], [430, 330]]) {
    const panel = new THREE.Mesh(
      new THREE.BoxGeometry(260, 6, 90),
      new THREE.MeshStandardMaterial({ color: '#fff', emissive: '#fff4e0', emissiveIntensity: 2.2 }),
    );
    panel.position.set(x, -CEILING - 4, middle + z);
    room.add(panel);
    const lamp = new THREE.SpotLight('#fff1dc', 3.4, 0, 1.15, 0.9, 0);
    lamp.position.set(x, -CEILING - 12, middle + z);
    lamp.target.position.set(x * 1.25, -data.floor, middle + z * 1.25);
    lamp.castShadow = true;
    lamp.shadow.mapSize.set(1024, 1024);
    lamp.shadow.bias = -0.0004;
    lamp.shadow.radius = 6;
    lamp.shadow.camera.near = 40;
    lamp.shadow.camera.far = 2400;
    room.add(lamp, lamp.target);
  }
  room.add(new THREE.HemisphereLight('#fff8ee', '#b99870', 0.38));
  return { room, middle };
};

// A walk-through of one world, rebuilt for the page from the environment's own solids.
const Walk = ({ src, name, note }: { src: string; name: string; note: string }) => {
  const holder = useRef<HTMLDivElement>(null);
  const [touched, setTouched] = useState(false);
  const steps = useRef({ ahead: 0, right: 0 });

  useEffect(() => {
    const box = holder.current;
    if (!box) return;
    let stopped = false;
    let frame = 0;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.domElement.className = 'block h-full w-full';
    box.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#111');
    const lit = new THREE.PMREMGenerator(renderer);
    scene.environment = lit.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.25;
    const camera = new THREE.PerspectiveCamera(62, 16 / 9, 5, 6000);
    camera.rotation.order = 'YXZ';
    const keys = new Set<string>();
    let reach = 0;
    let middle = 0;
    let look = { yaw: 0, pitch: -0.12 };
    let grab: { x: number; y: number; yaw: number; pitch: number } | null = null;

    const size = () => {
      renderer.setSize(box.clientWidth, box.clientHeight, false);
      camera.aspect = box.clientWidth / box.clientHeight;
      camera.updateProjectionMatrix();
    };
    const watch = new ResizeObserver(size);
    watch.observe(box);

    fetch(src)
      .then((reply) => reply.json())
      .then((data: Scene) => {
        if (stopped) return;
        const built = build(data);
        scene.add(built.room);
        middle = built.middle;
        reach = data.pace * 1.1;
        camera.position.set(0, 0, middle);
        // ?walk=x,z,yaw,pitch opens the view somewhere else, for checking a spot
        const spot = new URLSearchParams(window.location.search).get('walk')?.split(',').map(Number);
        if (spot?.length === 4 && spot.every(Number.isFinite)) {
          camera.position.set(spot[0], 0, middle + spot[1]);
          look = { yaw: spot[2], pitch: spot[3] };
        }
        size();
        let last = performance.now();
        const tick = (now: number) => {
          const passed = Math.min((now - last) / 1000, 0.05);
          last = now;
          const ahead = steps.current.ahead + (keys.has('w') || keys.has('arrowup') ? 1 : 0) - (keys.has('s') || keys.has('arrowdown') ? 1 : 0);
          const right = steps.current.right + (keys.has('d') ? 1 : 0) - (keys.has('a') ? 1 : 0);
          look.yaw += ((keys.has('arrowleft') ? 1 : 0) - (keys.has('arrowright') ? 1 : 0)) * passed * 1.6;
          const speed = 520 * passed;
          camera.position.x += (-Math.sin(look.yaw) * ahead + Math.cos(look.yaw) * right) * speed;
          camera.position.z += (-Math.cos(look.yaw) * ahead - Math.sin(look.yaw) * right) * speed;
          camera.position.x = THREE.MathUtils.clamp(camera.position.x, -reach, reach);
          camera.position.z = THREE.MathUtils.clamp(camera.position.z, middle - reach, middle + reach);
          camera.rotation.set(look.pitch, look.yaw, 0);
          renderer.render(scene, camera);
          frame = requestAnimationFrame(tick);
        };
        frame = requestAnimationFrame(tick);
      });

    const down = (event: PointerEvent) => {
      box.setPointerCapture(event.pointerId);
      grab = { x: event.clientX, y: event.clientY, ...look };
      setTouched(true);
    };
    const move = (event: PointerEvent) => {
      if (!grab) return;
      look = {
        yaw: grab.yaw + ((event.clientX - grab.x) / box.clientWidth) * 2.4,
        pitch: THREE.MathUtils.clamp(grab.pitch + ((event.clientY - grab.y) / box.clientHeight) * 1.6, -1.1, 1.1),
      };
    };
    const up = () => (grab = null);
    const press = (event: KeyboardEvent) => {
      const key = event.key.toLowerCase();
      if (!['w', 'a', 's', 'd', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(key)) return;
      event.preventDefault();
      keys.add(key);
      setTouched(true);
    };
    const release = (event: KeyboardEvent) => keys.delete(event.key.toLowerCase());
    const blur = () => keys.clear();
    box.addEventListener('pointerdown', down);
    box.addEventListener('pointermove', move);
    box.addEventListener('pointerup', up);
    box.addEventListener('pointercancel', up);
    box.addEventListener('keydown', press);
    box.addEventListener('keyup', release);
    box.addEventListener('blur', blur);

    return () => {
      stopped = true;
      cancelAnimationFrame(frame);
      watch.disconnect();
      box.removeEventListener('pointerdown', down);
      box.removeEventListener('pointermove', move);
      box.removeEventListener('pointerup', up);
      box.removeEventListener('pointercancel', up);
      box.removeEventListener('keydown', press);
      box.removeEventListener('keyup', release);
      box.removeEventListener('blur', blur);
      scene.traverse((thing) => {
        if (thing instanceof THREE.Mesh) {
          thing.geometry.dispose();
          const material = thing.material as THREE.MeshStandardMaterial;
          material.map?.dispose();
          material.dispose();
        }
      });
      lit.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [src]);

  const pad = (label: string, ahead: number, right: number, place: string) => (
    <button
      type="button"
      aria-label={label}
      onPointerDown={(event) => {
        event.stopPropagation();
        steps.current = { ahead, right };
        setTouched(true);
      }}
      onPointerUp={() => (steps.current = { ahead: 0, right: 0 })}
      onPointerLeave={() => (steps.current = { ahead: 0, right: 0 })}
      onPointerCancel={() => (steps.current = { ahead: 0, right: 0 })}
      className={`absolute flex h-9 w-9 items-center justify-center rounded-full bg-black/60 text-[15px] text-white hover:bg-black/80 ${place}`}
    >
      {ahead > 0 ? '↑' : ahead < 0 ? '↓' : right > 0 ? '→' : '←'}
    </button>
  );

  return (
    <>
      <div
        ref={holder}
        role="application"
        tabIndex={0}
        aria-label={`${name}: drag to look, W A S D or the arrow buttons to walk`}
        className="relative w-full cursor-grab touch-none select-none overflow-hidden rounded-[14px] bg-[#111] active:cursor-grabbing"
        style={{ aspectRatio: 16 / 9 }}
      >
        {!touched && (
          <span className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full bg-black/70 px-3 py-1 text-[12px] font-semibold text-white">
            Drag to look, W A S D to walk
          </span>
        )}
        <div className="absolute bottom-3 right-3 h-[84px] w-[124px]">
          {pad('Walk forward', 1, 0, 'left-[44px] top-0')}
          {pad('Step left', 0, -1, 'bottom-0 left-0')}
          {pad('Walk back', -1, 0, 'bottom-0 left-[44px]')}
          {pad('Step right', 0, 1, 'bottom-0 right-0')}
        </div>
      </div>
      <p className="mt-2 text-[12px] leading-[1.4] text-[#777]">{note}</p>
    </>
  );
};

export default Walk;
