import type { View } from '../observation';

export default function helmet({ movers }: View) {
  movers.get('astronaut')!.visible = false;
}
