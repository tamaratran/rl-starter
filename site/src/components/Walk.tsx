import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';
import { playback } from '../observations/cameraman';
import { walkMotion } from './walkMotion';
import { at, attachDetails, build, compose, configure, MATERIALS, photographs, type Scene } from './walkScene';

const disposeMeshes = (root: THREE.Object3D) => {
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();
  root.traverse((part) => {
    if (!(part instanceof THREE.Mesh || part instanceof THREE.Points)) return;
    if (part instanceof THREE.InstancedMesh) part.dispose();
    if (part instanceof THREE.SkinnedMesh) part.skeleton.dispose();
    part.geometry.dispose();
    for (const material of [part.material].flat()) materials.add(material);
  });
  for (const material of materials) {
    for (const value of Object.values(material)) {
      if (value instanceof THREE.Texture) textures.add(value);
    }
    material.dispose();
  }
  for (const texture of textures) {
    // GLTFLoader creates ImageBitmaps, whose backing store needs explicit release.
    if (typeof ImageBitmap !== 'undefined' && texture.image instanceof ImageBitmap) texture.image.close();
    texture.dispose();
  }
};

// A phone has too little graphics memory for the full picture: it crashed the browser.
const PHONE = typeof window !== 'undefined' && (window.matchMedia('(pointer: coarse)').matches || window.innerWidth < 700);
const SMALL = 512;

// Redraw a model's photographs no larger than `SMALL` across, a quarter or less of their memory.
const shrink = (root: THREE.Object3D) => {
  const seen = new Set<THREE.Texture>();
  root.traverse((part) => {
    if (!(part instanceof THREE.Mesh)) return;
    for (const material of [part.material].flat()) {
      for (const value of Object.values(material)) {
        if (!(value instanceof THREE.Texture) || seen.has(value)) continue;
        seen.add(value);
        // an ImageBitmap, or an HTML image where the browser loads them that way (Safari before 17)
        const image = value.image as ImageBitmap | HTMLImageElement | undefined;
        if (!image?.width || !image.height || image instanceof HTMLCanvasElement) continue;
        const scale = SMALL / Math.max(image.width, image.height);
        if (scale >= 1) continue;
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(image.width * scale);
        canvas.height = Math.round(image.height * scale);
        canvas.getContext('2d')?.drawImage(image, 0, 0, canvas.width, canvas.height);
        if ('close' in image) image.close();
        value.image = canvas;
        value.needsUpdate = true;
      }
    }
  });
};

// A walk-through of one world, rebuilt for the page from the environment's own solids.
// `onFail` is called when the browser cannot draw it (no WebGL), so the page can show its pictures instead.
// One thing the agent can do: its label, what it does, and the move of the visitor's view that matches it, if any.
// `wallLeft` and `wallRight` turn to the next wall of a square room, seen from the wall opposite, as the agent's picture is.
// `stride` makes a sideways step move one place along a row: places are `stride` scene units apart, counted from where
// the view starts, and the last one is `reach` units from the middle of the scene.
export type Action = [label: string, detail: string, move?: 'left' | 'right' | 'wallLeft' | 'wallRight' | 'ahead' | 'back' | 'stepLeft' | 'stepRight', stride?: number, reach?: number];

const Walk = ({ src, name, note, actions, motion = true, onFail }: { src: string; name: string; note: string; actions?: Action[]; motion?: boolean; onFail?: () => void }) => {
  const [picked, setPicked] = useState(-1);
  const spin = useRef(0);
  const wall = useRef(0);
  const hop = useRef<{ by: number; reach: number } | null>(null);
  const walled = useRef(false);
  walled.current = Boolean(actions?.some((action) => action[2] === 'wallLeft'));
  const timer = useRef(0);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  const holder = useRef<HTMLDivElement>(null);
  const resetView = useRef<() => void>(() => {});
  const [touched, setTouched] = useState(false);
  const [turning, setTurning] = useState(false);
  const [bump, setBump] = useState('');
  const [loading, setLoading] = useState(true);
  const [paused, setPaused] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const playing = useRef(!paused);
  useEffect(() => {
    playing.current = !paused;
  }, [paused]);
  const steps = useRef({ ahead: 0, right: 0 });
  const failed = useRef(onFail);
  failed.current = onFail;

  useEffect(() => {
    const box = holder.current;
    if (!box) return;
    let stopped = false;
    let frame = 0;
    let dance: ((seconds: number) => void) | undefined;
    let mixer: THREE.AnimationMixer | undefined;
    const renderer = (() => {
      try {
        return new THREE.WebGLRenderer({ antialias: true });
      } catch {
        return null;
      }
    })();
    if (!renderer) {
      failed.current?.();
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, PHONE ? 1.5 : 2));
    configure(renderer);
    renderer.domElement.className = 'block h-full w-full';
    box.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#111');
    let dirty = true;
    const lit = new THREE.PMREMGenerator(renderer);
    new RGBELoader().load(`${MATERIALS}/light.hdr`, (sky) => {
      if (!stopped) scene.environment = lit.fromEquirectangular(sky).texture;
      dirty = true;
      if (!stopped && turn && !turn.sky && !turn.open) backdrop();
      sky.dispose();
    });
    scene.environmentIntensity = 0.55;
    const look3 = photographs(MATERIALS, renderer);
    const camera = new THREE.PerspectiveCamera(62, 16 / 9, 5, 6000);
    camera.rotation.order = 'YXZ';
    const keys = new Set<string>();
    let reach = 0;
    let turn: Scene['turn'];
    let far = 0;
    const aside = new THREE.Vector3();
    // round a turned thing, the photographed room that lights it is also what stands behind it
    const backdrop = () => {
      if (!scene.environment) return;
      scene.background = scene.environment;
      scene.backgroundBlurriness = 0.35;
      scene.environmentIntensity = 1;
    };
    let wide = 0;
    let middle = 0;
    let look = { yaw: 0, pitch: -0.12 };
    let place: number | null = null;
    let grab: { x: number; y: number; yaw: number; pitch: number } | null = null;

    let film: ReturnType<typeof compose> | undefined;
    const size = () => {
      dirty = true;
      renderer.setSize(box.clientWidth, box.clientHeight, false);
      film?.setPixelRatio(renderer.getPixelRatio());
      film?.setSize(box.clientWidth, box.clientHeight);
      camera.aspect = box.clientWidth / box.clientHeight;
      // A taller box keeps the 16:9 width of the view and adds to its height.
      camera.zoom = Math.min(1, camera.aspect / (16 / 9));
      camera.updateProjectionMatrix();
    };
    const watch = new ResizeObserver(size);
    watch.observe(box);

    fetch(src)
      .then((reply) => reply.json())
      .then(async (data: Scene) => {
        if (stopped) return;
        const model = src.replace(/([^/]+)\.json$/, 'details/$1.glb');
        const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
        const concert = data.night
          ? await import('./concert').then(module => module.loadConcert(data, loader, model, setBump))
          : null;
        if (stopped) {
          if (concert) disposeMeshes(concert.model);
          return;
        }
        const built = build(data, look3);
        let elapsed = 0;
        if (concert) {
          scene.environmentIntensity = 0.06;
          scene.fog = new THREE.FogExp2('#624674', 0.00027);
          built.room.add(concert.model);
          look.pitch = 0;
          camera.near = 0.15 * data.night!.unit;
        } else {
          if (data.lights === 'hotel') {
            scene.environmentIntensity = 0.29;
          }
          film = compose(renderer, scene, camera, PHONE);
          // Other worlds can be explored while their optional detail layer loads.
          if (data.details !== false) {
            loader.load(
              model,
              ({ scene: details, animations }) => {
                if (stopped) return disposeMeshes(details);
                if (PHONE) shrink(details);
                attachDetails(built, details);
                dirty = true;
                if (data.dance) {
                  dance = playback(details, data.dance, data.eye!, true);
                  elapsed = 0;
                  dance(0);
                } else if (animations.length && data.lights !== 'hotel') {
                  // The hotel room's lamp and pictures only swing in an earthquake, and it has none.
                  mixer = new THREE.AnimationMixer(details);
                  for (const clip of animations) mixer.clipAction(clip).play();
                  mixer.setTime(elapsed);
                }
              },
              undefined,
              () => {
                console.warn('Using basic walk-through geometry for', src);
                if (!data.solids.length) failed.current?.(); // nothing to walk through without the model
              },
            );
          }
        }
        scene.add(built.room);
        const animate = walkMotion(data, built);
        middle = built.middle;
        reach = data.pace * 1.1;
        wide = data.aisle?.halfWidth ?? (data.across ?? data.half) - (data.half - reach);
        if (walled.current) wide = Math.max(wide, data.start?.[1] ?? 0);
        resetView.current = () => {
          place = null;
          camera.position.set(data.start?.[0] ?? 0, 0, middle + (data.start?.[1] ?? 0));
          if (data.eye) camera.position.set(data.eye[0], data.eye[1], data.eye[2]); // at the tripod's lens
          if (data.look) look = { yaw: data.look[0], pitch: data.look[1] };
          setTouched(false);
        };
        resetView.current();
        if (data.fov) camera.fov = data.fov;
        if (data.lens) {
          // Match the task projection above the inventory strip.
          const { width, height, focal, middle: [cx, cy] } = data.lens;
          camera.far = 9000;
          camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(height / (2 * focal)));
          camera.setViewOffset(width, height, width / 2 - cx, height / 2 - cy, width, height);
        }
        turn = data.turn;
        if (turn) {
          far = turn.far;
          look = { yaw: turn.look?.[0] ?? 0.65, pitch: turn.look?.[1] ?? -0.5 };
          camera.fov = 34;
          if (turn.open) {
            scene.background = new THREE.Color(turn.open);
            camera.near = 10;
            camera.far = 9000;
          } else if (turn.sky) {
            scene.background = new THREE.Color('#040404');
            scene.environmentIntensity = 0.04;
            camera.near = 20;
            camera.far = 50000;
          } else backdrop();
          setTurning(true);
        }
        // ?walk=x,z,yaw,pitch opens the view somewhere else, for checking a spot
        const spot = new URLSearchParams(window.location.search).get('walk')?.split(',').map(Number);
        if (spot?.length === 4 && spot.every(Number.isFinite)) {
          camera.position.set(spot[0], 0, middle + spot[1]);
          look = { yaw: spot[2], pitch: spot[3] };
        }
        size();
        setLoading(false);
        let last = performance.now();
        const tick = (now: number) => {
          const delta = Math.max(0, (now - last) / 1000);
          const passed = Math.min(delta, 0.05);
          last = now;
          if (playing.current) {
            const advance = Math.min(delta, 0.25);
            elapsed += advance;
            animate(elapsed);
            dance?.(elapsed);
            mixer?.update(advance);
          }
          if (wall.current) {
            // the next wall is the next quarter turn from wherever a drag has left the view
            const quarter = Math.PI / 2;
            const at = (look.yaw + spin.current) / quarter;
            spin.current = (wall.current > 0 ? Math.floor(at + 1e-3) + 1 : Math.ceil(at - 1e-3) - 1) * quarter - look.yaw;
            wall.current = 0;
          }
          if (spin.current && !turn) {
            const part = Math.sign(spin.current) * Math.min(Math.abs(spin.current), passed * 3.2);
            spin.current -= part;
            look.yaw += part;
            if (walled.current) {
              const back = data.start?.[1] ?? 0;
              camera.position.x = Math.sin(look.yaw) * back;
              camera.position.z = middle + Math.cos(look.yaw) * back;
            }
          }
          if (hop.current) {
            const { by, reach } = hop.current;
            const home = data.start?.[0] ?? 0;
            const to = home + Math.round(((place ?? camera.position.x) + by - home) / Math.abs(by)) * Math.abs(by);
            place = THREE.MathUtils.clamp(to, -reach, reach);
            hop.current = null;
          }
          if (place !== null) {
            const gap = place - camera.position.x;
            camera.position.x += Math.sign(gap) * Math.min(Math.abs(gap), passed * 1500);
            if (Math.abs(gap) <= passed * 1500) place = null;
          }
          const ahead = steps.current.ahead + (keys.has('w') || keys.has('arrowup') ? 1 : 0) - (keys.has('s') || keys.has('arrowdown') ? 1 : 0);
          const right = steps.current.right + (keys.has('d') || keys.has('arrowright') ? 1 : 0) - (keys.has('a') || keys.has('arrowleft') ? 1 : 0);
          if (turn) {
            far = THREE.MathUtils.clamp(far * (1 - ahead * passed * 0.9), turn.far * (turn.span?.[0] ?? 0.55), turn.far * (turn.span?.[1] ?? 1.7));
            look.pitch = THREE.MathUtils.clamp(look.pitch, -1.35, -0.06); // never under the table
            camera.rotation.set(look.pitch, look.yaw, 0);
            // left and right slide the eye sideways; only a drag goes round
            const slide = right * passed * far * 0.5;
            const before = aside.clone();
            aside.x += Math.cos(look.yaw) * slide;
            aside.z -= Math.sin(look.yaw) * slide;
            aside.clampLength(0, turn.far * 0.45);
            const back = camera.getWorldDirection(new THREE.Vector3()).multiplyScalar(-far);
            if (turn.keep && slide) {
              // a slide that pushes the eye further into the building would turn the view instead, so it stops there
              const [x0, x1, z0, z1] = turn.keep;
              const over = (shift: THREE.Vector3) => {
                const eye = at(turn.about).add(shift).add(back);
                return Math.abs(eye.x - THREE.MathUtils.clamp(eye.x, x0, x1)) + Math.abs(eye.z - THREE.MathUtils.clamp(eye.z, z0, z1));
              };
              if (over(aside) > over(before)) aside.copy(before);
            }
            const from = at(turn.about).add(aside);
            camera.position.copy(from).add(back);
            if (turn.keep) {
              // a building in the way: the eye stops at its front (x and z between these, three.js axes) and climbs it, as far off as before
              const [x0, x1, z0, z1] = turn.keep;
              const spot = camera.position;
              spot.x = THREE.MathUtils.clamp(spot.x, x0, x1);
              spot.z = THREE.MathUtils.clamp(spot.z, z0, z1);
              const flat = (spot.x - from.x) ** 2 + (spot.z - from.z) ** 2;
              spot.y = Math.max(spot.y, from.y + Math.sqrt(Math.max(far * far - flat, 0)));
              camera.lookAt(from);
            }
            film!.render();
            frame = requestAnimationFrame(tick);
            return;
          }
          const speed = (concert ? data.pace : 520) * passed;
          const dx = (-Math.sin(look.yaw) * ahead + Math.cos(look.yaw) * right) * speed;
          const dz = (-Math.cos(look.yaw) * ahead - Math.sin(look.yaw) * right) * speed;
          if (camera.rotation.x !== look.pitch || camera.rotation.y !== look.yaw) dirty = true;
          camera.rotation.set(look.pitch, look.yaw, 0);
          if (concert) {
            // Rendering all 600 people is expensive. Keep the last frame while idle.
            if (concert.move(camera.position, dx, dz, delta, playing.current) || playing.current || dirty) {
              concert.update(camera, elapsed);
              renderer.render(scene, camera);
              dirty = false;
            }
          } else {
            camera.position.x = THREE.MathUtils.clamp(camera.position.x + dx, -wide, wide);
            camera.position.z = THREE.MathUtils.clamp(
              camera.position.z + dz,
              middle - (data.aisle?.front ?? (walled.current ? Math.max(reach, data.start?.[1] ?? 0) : reach)),
              middle + Math.max(reach, data.start?.[1] ?? 0),
            );
            film!.render();
          }
          frame = requestAnimationFrame(tick);
        };
        frame = requestAnimationFrame(tick);
      })
      .catch(() => {
        if (!stopped) failed.current?.();
      });

    const down = (event: PointerEvent) => {
      // Capturing a control's pointer here would redirect its click to the container.
      if (event.target !== renderer.domElement) return;
      box.setPointerCapture(event.pointerId);
      grab = { x: event.clientX, y: event.clientY, ...look };
      setTouched(true);
    };
    const move = (event: PointerEvent) => {
      if (!grab) return;
      const way = turn ? -1 : 1; // a turned thing follows the hand; a room slides against it
      look = {
        yaw: grab.yaw + way * ((event.clientX - grab.x) / box.clientWidth) * (turn ? 4 : 2.4),
        pitch: THREE.MathUtils.clamp(grab.pitch + way * ((event.clientY - grab.y) / box.clientHeight) * 1.6, -1.35, 1.1),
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
      mixer?.stopAllAction();
      disposeMeshes(scene);
      scene.environment?.dispose();
      film?.dispose();
      lit.dispose();
      renderer.forceContextLoss(); // give the graphics memory back now, not when the browser gets round to it
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [src]);

  const pad = (label: string, ahead: number, right: number, place: string) => (
    <button
      type="button"
      aria-label={label}
      onPointerDown={() => {
        steps.current = { ahead, right };
        setTouched(true);
      }}
      onPointerUp={() => (steps.current = { ahead: 0, right: 0 })}
      onPointerLeave={() => (steps.current = { ahead: 0, right: 0 })}
      onPointerCancel={() => (steps.current = { ahead: 0, right: 0 })}
      className={`pointer-events-auto absolute flex h-9 w-9 items-center justify-center rounded-full bg-black/60 text-[15px] text-white hover:bg-black/80 ${place}`}
    >
      {ahead > 0 ? '↑' : ahead < 0 ? '↓' : right > 0 ? '→' : '←'}
    </button>
  );

  const act = (index: number) => {
    setPicked(index);
    setTouched(true);
    const [, , move, stride, reach = Infinity] = turning || !actions ? [] : actions[index];
    if (move === 'wallLeft' || move === 'wallRight') wall.current = move === 'wallLeft' ? 1 : -1;
    else if (move === 'left' || move === 'right') spin.current += (move === 'left' ? 1 : -1) * Math.PI / 2;
    else if (stride && (move === 'stepLeft' || move === 'stepRight')) hop.current = { by: move === 'stepRight' ? stride : -stride, reach };
    else if (move) {
      steps.current = { ahead: move === 'ahead' ? 1 : move === 'back' ? -1 : 0, right: move === 'stepRight' ? 1 : move === 'stepLeft' ? -1 : 0 };
      window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => (steps.current = { ahead: 0, right: 0 }), 450);
    }
  };

  return (
    <>
      <div className="overflow-hidden rounded-[14px] bg-[#111]">
      <div
        ref={holder}
        role="application"
        tabIndex={0}
        aria-label={turning ? `${name}: drag to go round it, W A S D or the arrows to come closer and slide sideways` : `${name}: drag to look, W A S D or the arrows to walk`}
        className="relative w-full cursor-grab touch-none select-none overflow-hidden bg-[#111] active:cursor-grabbing aspect-[4/3] sm:aspect-video"
      >
        <button
          type="button"
          className="absolute left-3 top-3 rounded-full bg-black/65 px-3 py-1.5 text-[12px] font-semibold text-white hover:bg-black/85"
          onClick={() => motion ? setPaused((current) => !current) : resetView.current()}
        >
          {motion ? (paused ? 'Play motion' : 'Pause motion') : 'Reset view'}
        </button>
        {(loading || bump) && (
          <span role="status" className="pointer-events-none absolute right-3 top-3 max-w-[calc(100%-150px)] rounded-2xl bg-black/80 px-3 py-1.5 text-[13px] font-semibold text-white">
            {loading ? 'Loading 3D view…' : bump}
          </span>
        )}
        {!loading && !touched && (
          <span className="pointer-events-none absolute bottom-3 left-3 rounded-full bg-black/70 px-3 py-1 text-[12px] font-semibold text-white sm:left-1/2 sm:-translate-x-1/2">
            {turning ? 'Drag to turn' : 'Drag to look'}
            <span className="hidden sm:inline">{turning ? ', W A S D to move' : ', W A S D to walk'}</span>
          </span>
        )}
        <div className="pointer-events-none absolute bottom-3 right-3 h-[84px] w-[124px]">
          {pad(turning ? 'Come closer' : 'Walk forward', 1, 0, 'left-[44px] top-0')}
          {pad(turning ? 'Slide left' : 'Step left', 0, -1, 'bottom-0 left-0')}
          {pad(turning ? 'Move away' : 'Walk back', -1, 0, 'bottom-0 left-[44px]')}
          {pad(turning ? 'Slide right' : 'Step right', 0, 1, 'bottom-0 right-0')}
        </div>
      </div>
      {actions && (
        <div className="border-t border-white/10 px-3 py-2.5 sm:px-4">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1.5 font-mono text-[11px] font-semibold uppercase tracking-[0.08em] text-white/55">Actions</span>
            {actions.map(([label], index) => (
              <button
                key={label}
                type="button"
                aria-pressed={index === picked}
                onClick={() => act(index)}
                className={`rounded-[8px] border-b-[3px] px-3 py-1.5 font-mono text-[12px] font-semibold active:translate-y-px active:border-b-[2px] ${index === picked ? 'border-[#9a9a9a] bg-white text-[#111]' : 'border-black bg-[#333] text-white hover:bg-[#444]'}`}
              >
                {label}
              </button>
            ))}
          </div>
          <p role="status" className="mt-2 min-h-[18px] text-[12px] leading-[1.4] text-white/70">
            {picked < 0 ? 'What the agent can do in this world. Press one to see what it does.' : actions[picked][1]}
          </p>
        </div>
      )}
      </div>
      <p className="mt-2 text-[12px] leading-[1.4] text-[#777]">{note}</p>
    </>
  );
};

export default Walk;
