import * as T from 'three';
import { block, disc, type Stage } from './stage';

function route(rows: string[]) {
  const width = rows[0].length;
  const grid = rows.join('');
  const start = grid.indexOf('S'),
    goal = grid.indexOf('G');
  if (start < 0 || goal < 0 || rows.some((r) => r.length !== width)) throw Error('Missing maze grid');
  const queue = [start];
  const parent = new Int32Array(grid.length).fill(-1);
  parent[start] = start;
  for (const spot of queue) {
    if (spot === goal) break;
    for (const next of [spot - 1, spot + 1, spot - width, spot + width]) {
      if (grid[next] !== '#' && parent[next] === -1) {
        parent[next] = spot;
        queue.push(next);
      }
    }
  }
  if (parent[goal] === -1) throw Error('No route');
  const path = [goal];
  while (path[path.length - 1] !== start) path.push(parent[path[path.length - 1]]);
  return path.reverse().map((i) => new T.Vector3(i % width, 0, Math.floor(i / width)));
}

export function maze({ scene, camera }: Stage, prompt: string, walking: boolean) {
  const rows = prompt.split('\n').filter((row) => row.startsWith('#'));
  const path = route(rows);
  const start = path[0],
    goal = path[path.length - 1];
  const width = rows[0].length,
    height = rows.length;
  scene.background = new T.Color('#a4dcf1');
  const light = new T.DirectionalLight(0xffedd3, 2.1);
  light.position.set(-6, 9, 4);
  scene.add(light);
  scene.fog = new T.FogExp2('#ffebcf', walking ? 0.09 : 0.019);
  block(scene, '#d0af83', width / 2, -0.1, height / 2, width + 100, 0.2, height + 100);
  const wall = new T.BoxGeometry(0.998, 1.2, 0.998);
  const stone = new T.MeshStandardMaterial({ roughness: 0.95 });
  const radius = walking ? 17 : 34;
  const capacity = (radius * 2 + 1) ** 2;
  const walls = new T.InstancedMesh(wall, stone, capacity);
  const trim = new T.InstancedMesh(
    new T.BoxGeometry(1.034, 0.08, 1.034),
    new T.MeshStandardMaterial({ color: '#ffca83' }),
    capacity,
  );
  walls.frustumCulled = trim.frustumCulled = false;
  scene.add(walls);
  if (walking) scene.add(trim);
  const matrix = new T.Matrix4();
  const colors = ['#c46340', '#d27650', '#df8961', '#ce7148'].map((color) => new T.Color(color));
  let centerX = -100,
    centerZ = -100;
  function neighborhood(cx: number, cz: number) {
    if (Math.abs(cx - centerX) < 5 && Math.abs(cz - centerZ) < 5) return;
    centerX = Math.round(cx);
    centerZ = Math.round(cz);
    let count = 0;
    for (let z = centerZ - radius; z <= centerZ + radius; z++)
      for (let x = centerX - radius; x <= centerX + radius; x++) {
        if (rows[z]?.[x] !== '#') continue;
        walls.setMatrixAt(count, matrix.makeTranslation(x, 0.6, z));
        walls.setColorAt(count, colors[(x * 23 + z * 11 + x * z) % 4]);
        if (walking) trim.setMatrixAt(count, matrix.makeTranslation(x, 1.2, z));
        count++;
      }
    walls.count = trim.count = count;
    walls.instanceMatrix.needsUpdate = true;
    walls.instanceColor!.needsUpdate = true;
    trim.instanceMatrix.needsUpdate = true;
  }
  disc(scene, '#139778', goal.x, 1.4, goal.z, 0.26, 2.8);
  disc(scene, '#fff29c', goal.x, 2.9, goal.z, 0.32, 0.22);
  if (walking) {
    camera.fov = 76;
    camera.updateProjectionMatrix();
    const grid = new T.GridHelper(
      2 * Math.max(width, height) + 2,
      2 * Math.max(width, height) + 2,
      0x88674c,
      0x88674c,
    );
    grid.position.set(0.5, 0.006, 0.5);
    scene.add(grid);
    const directions = [
      [0, -1],
      [1, 0],
      [0, 1],
      [-1, 0],
    ];
    const facing = directions.findIndex(([dx, dz]) => rows[start.z + dz][start.x + dx] !== '#');
    let x = start.x,
      z = start.z,
      turn = facing,
      steps = 0,
      blocked = false;
    const seen = new Set<string>();
    const trail = new T.InstancedMesh(
      new T.CylinderGeometry(0.115, 0.115, 0.012, 16),
      new T.MeshBasicMaterial({ color: '#187674' }),
      width * height,
    );
    trail.count = 0;
    trail.frustumCulled = false;
    scene.add(trail);
    function walk(action: string) {
      blocked = false;
      if (action === 'Reset') {
        x = start.x;
        z = start.z;
        turn = facing;
        steps = 0;
        seen.clear();
        trail.count = 0;
      } else if (x === goal.x && z === goal.z) return;
      else if (action === 'Left') turn--;
      else if (action === 'Right') turn++;
      else {
        const [dx, dz] = directions[((turn % 4) + 4) % 4];
        const sign = action === 'Back' ? -1 : 1;
        if (rows[z + sign * dz][x + sign * dx] === '#') blocked = true;
        else {
          const key = x + ',' + z;
          if (!seen.has(key)) {
            seen.add(key);
            trail.setMatrixAt(trail.count++, matrix.makeTranslation(x, 0.014, z));
            trail.instanceMatrix.needsUpdate = true;
          }
          x += dx * sign;
          z += dz * sign;
          steps++;
        }
      }
      neighborhood(x, z);
      camera.position.set(x, 0.68, z);
      camera.rotation.set(-0.12, (-turn * Math.PI) / 2, 0, 'YXZ');
    }
    walk('Reset');
    return {
      duration: 0,
      walk,
      draw() {
        const facing = ['North', 'East', 'South', 'West'][((turn % 4) + 4) % 4];
        const status = x === goal.x && z === goal.z ? 'Goal reached' : blocked ? 'Blocked' : facing;
        return status + '  ·  ' + steps + ' steps';
      },
    };
  }
  // Follow the solution from above, with a ribbon showing only the route already covered.
  const ribbon = new T.InstancedMesh(
    new T.BoxGeometry(0.49, 0.07, 0.49),
    new T.MeshBasicMaterial({ color: '#00675e' }),
    path.length * 2,
  );
  ribbon.frustumCulled = false;
  path.forEach((point, i) => {
    const mid = point.clone().lerp(path[Math.max(i - 1, 0)], 0.5);
    ribbon.setMatrixAt(2 * i, matrix.makeTranslation(mid.x, 0.05, mid.z));
    ribbon.setMatrixAt(2 * i + 1, matrix.makeTranslation(point.x, 0.05, point.z));
  });
  scene.add(ribbon);
  const marker = disc(scene, '#1cd9c4', 0, 0, 0, 0.35, 1.5);
  const duration = 60;
  return {
    duration,
    draw(t: number) {
      const step = Math.round(((path.length - 1) * t) / duration);
      marker.position.copy(path[step]);
      marker.position.y = 0.76;
      ribbon.count = step * 2 + 2;
      const middle = new T.Vector3();
      for (let i = -16; i <= 16; i++) middle.add(path[T.MathUtils.clamp(step + i, 0, path.length - 1)]);
      middle.divideScalar(33);
      neighborhood(middle.x, middle.z);
      camera.position.set(middle.x + 4, 26, middle.z + 10);
      camera.lookAt(middle);
      return 'Shortest route  ·  ' + step + ' / ' + (path.length - 1) + ' steps';
    },
  };
}
