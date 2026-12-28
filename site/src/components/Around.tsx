import { type KeyboardEvent, type PointerEvent, useEffect, useRef, useState } from 'react';

export type AroundData = {
  title: string;
  hint: string;
  note: string;
  views: { name: string; folder: string }[];
  columns: number;
  rows: number;
  width: number;
  height: number;
  wrap: boolean;
};

const clamp = (value: number, top: number) => Math.max(0, Math.min(top, value));

/** A world drawn ahead of time from a grid of eye positions; dragging moves the eye across the grid. */
const Around = ({ data, name }: { data: AroundData; name: string }) => {
  const [view, setView] = useState(0);
  const [spot, setSpot] = useState({ x: (data.columns - 1) / 2, y: (data.rows - 1) / 2 });
  const [touched, setTouched] = useState(false);
  const grab = useRef<{ x: number; y: number; spot: { x: number; y: number } } | null>(null);

  const canvas = useRef<HTMLCanvasElement>(null);
  const loaded = useRef<(HTMLImageElement | undefined)[]>([]);
  const wanted = useRef(0);

  // Draws the wanted cell, or the nearest one that has arrived.
  const paint = () => {
    const pictures = loaded.current;
    let best: HTMLImageElement | undefined;
    for (let away = 0; away < pictures.length && !best; away++) {
      best = pictures[wanted.current - away] ?? pictures[wanted.current + away];
    }
    if (best) canvas.current?.getContext('2d')?.drawImage(best, 0, 0, data.width, data.height);
  };

  const shown = data.views[view];
  const cell = Math.round(spot.y) * data.columns + (Math.round(spot.x) % data.columns);

  useEffect(() => {
    const pictures: (HTMLImageElement | undefined)[] = new Array(data.columns * data.rows).fill(undefined);
    loaded.current = pictures;
    // nearest cells first, so the first drag has pictures to show
    const order = [...pictures.keys()].sort((a, b) => Math.abs(a - wanted.current) - Math.abs(b - wanted.current));
    const images = order.map((k) => {
      const image = new Image();
      image.onload = () => {
        pictures[k] = image;
        if (loaded.current === pictures) paint();
      };
      image.src = `${shown.folder}/${k}.webp`;
      return image;
    });
    return () => images.forEach((image) => (image.onload = null));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shown.folder]);

  useEffect(() => {
    wanted.current = cell;
    paint();
  });

  const down = (event: PointerEvent<HTMLDivElement>) => {
    event.currentTarget.setPointerCapture(event.pointerId);
    grab.current = { x: event.clientX, y: event.clientY, spot };
    setTouched(true);
  };

  const move = (event: PointerEvent<HTMLDivElement>) => {
    const from = grab.current;
    if (!from) return;
    const box = event.currentTarget.getBoundingClientRect();
    const x = from.spot.x - ((event.clientX - from.x) / box.width) * data.columns * (data.wrap ? 0.5 : 1.2);
    setSpot({
      x: data.wrap ? ((x % data.columns) + data.columns) % data.columns : clamp(x, data.columns - 1),
      y: clamp(from.spot.y - ((event.clientY - from.y) / box.height) * data.rows * 1.2, data.rows - 1),
    });
  };

  const key = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!step || (step[1] && data.rows < 2)) return;
    event.preventDefault();
    setTouched(true);
    setSpot((was) => ({
      x: data.wrap ? (Math.round(was.x) + step[0] + data.columns) % data.columns : clamp(Math.round(was.x) + step[0], data.columns - 1),
      y: clamp(Math.round(was.y) + step[1], data.rows - 1),
    }));
  };

  return (
    <div className="mb-10">
      <div className="mb-2.5 flex flex-wrap items-center gap-2">
        <h2 className="mr-2 text-[21px] font-medium tracking-[-0.02em] text-[#282828]">{data.title}</h2>
        {data.views.length > 1 && data.views.map((v, k) => (
          <button
            key={v.name}
            type="button"
            onClick={() => setView(k)}
            className={`rounded-full px-3 py-2 text-[12px] sm:py-1 font-medium capitalize ${
              k === view ? 'bg-[#111] text-white' : 'bg-[#f0f0f0] text-[#444] hover:bg-[#e4e4e4]'
            }`}
          >
            {v.name}
          </button>
        ))}
      </div>
      <div
        role="application"
        tabIndex={0}
        aria-label={`${name}: ${shown.name}. ${data.hint}, or use the arrow keys`}
        onKeyDown={key}
        className="relative w-full cursor-grab touch-none select-none overflow-hidden rounded-[14px] bg-[#111] active:cursor-grabbing"
        style={{
          aspectRatio: data.width / data.height,
          maxWidth: data.width < data.height ? 300 : data.width < data.height * 1.2 ? 460 : undefined,
        }}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={() => (grab.current = null)}
        onPointerCancel={() => (grab.current = null)}
      >
        <canvas ref={canvas} width={data.width} height={data.height} className="pointer-events-none block h-full w-full" />
        {!touched && (
          <span className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full bg-black/70 px-3 py-1 text-[12px] font-semibold text-white">
            {data.hint}
          </span>
        )}
      </div>
      <p className="mt-2 text-[12px] leading-[1.4] text-[#777]">{data.note} Pictures made ahead of time, not a live simulation.</p>
    </div>
  );
};

export default Around;
