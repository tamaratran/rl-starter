import type { Frame, View } from '../observation';

// The model's helmet view has no astronaut in it; the page's outside view does.
export default function helmet({ movers }: View, frame: Frame) {
  const outside = Boolean((frame.state as { outside?: boolean } | undefined)?.outside);
  movers.get('astronaut')!.visible = outside;
}
