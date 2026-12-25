import { type KeyboardEvent, type PointerEvent, useEffect, useRef, useState } from 'react';

export type AroundData = {
  title: string;
  hint: string;
  note: string;
  views: { name: string; image: string; wide: number }[];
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

  useEffect(() => {
    data.views.forEach((v) => {
      new Image().src = v.image;
    });
  }, [data]);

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

  const shown = data.views[view];
  const cell = Math.round(spot.y) * data.columns + (Math.round(spot.x) % data.columns);
  const lines = Math.ceil((data.columns * data.rows) / shown.wide);
  const share = (k: number, of: number) => (of > 1 ? (k / (of - 1)) * 100 : 0);

  return (
    <div className="mb-8 max-w-[820px]">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h2 className="mr-2 text-[13px] font-semibold text-[#111]">{data.title}</h2>
        {data.views.length > 1 && data.views.map((v, k) => (
          <button
            key={v.name}
            type="button"
            onClick={() => setView(k)}
            className={`rounded-full px-3 py-1 text-[12px] font-medium capitalize ${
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
          backgroundImage: `url(${shown.image})`,
          backgroundSize: `${shown.wide * 100}% ${lines * 100}%`,
          backgroundPosition: `${share(cell % shown.wide, shown.wide)}% ${share(Math.floor(cell / shown.wide), lines)}%`,
        }}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={() => (grab.current = null)}
        onPointerCancel={() => (grab.current = null)}
      >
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
