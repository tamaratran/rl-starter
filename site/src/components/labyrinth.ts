import * as THREE from 'three';

export type Board = {
  width: number;
  depth: number;
  picture: string;
  holes: [number, number][];
  radius: number;
};

// Build in the board's x,z plane. The GLB supplies the frame, knobs and catch tray.
export function addDeck(group: THREE.Group, { width, depth, holes, radius, picture }: Board) {
  const outline = new THREE.Shape();
  outline.moveTo(-width / 2, -depth / 2);
  outline.lineTo(-width / 2, depth / 2);
  outline.lineTo(width / 2, depth / 2);
  outline.lineTo(width / 2, -depth / 2);
  outline.closePath();
  const rim = new THREE.TorusGeometry(radius + 0.9, 0.9, 8, 48);
  const brass = new THREE.MeshStandardMaterial({ color: '#a87c42', metalness: 0.78, roughness: 0.29 });
  for (const [x, z] of holes) {
    const cut = new THREE.Path();
    cut.absarc(x, z, radius, 0, 2 * Math.PI);
    outline.holes.push(cut);
    const ring = new THREE.Mesh(rim, brass);
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(x, 0, -z);
    ring.receiveShadow = true;
    group.add(ring);
  }

  const deck = new THREE.ExtrudeGeometry(outline, { depth: 25.9, bevelEnabled: false, curveSegments: 24 });
  const { position, uv } = deck.attributes;
  for (let i = 0; i < position.count; i++) {
    uv.setXY(i, 0.5 + position.getX(i) / width, 0.5 + position.getY(i) / depth);
  }
  deck.translate(0, 0, -25.9).rotateX(-Math.PI / 2);
  const map = new THREE.TextureLoader().load(picture);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  const top = new THREE.MeshStandardMaterial({ map, roughness: 0.57 });
  const inside = new THREE.MeshStandardMaterial({ color: '#30190c', roughness: 0.68 });
  const plate = new THREE.Mesh(deck, [top, inside]);
  plate.castShadow = plate.receiveShadow = true;
  group.add(plate);
  // Live views rebuild this board per observation. Its texture is specific to this seed.
  deck.addEventListener('dispose', () => {
    map.dispose();
    top.dispose();
    inside.dispose();
    brass.dispose();
  });
}

// The plane drops by right*x + toward*z. Rotate only the board about its pivot.
export function tiltBoard(board: THREE.Group, right: number, toward: number) {
  board.quaternion.setFromUnitVectors(board.up, new THREE.Vector3(right, 1, toward).normalize());
}
