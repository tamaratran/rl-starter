import { type PointerEvent, useEffect, useRef, useState } from 'react';

export type AroundData = {
  note: string;
  views: { name: string; image: string }[];
  columns: number;
  rows: number;
  width: number;
  height: number;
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
    setSpot({
      x: clamp(from.spot.x - ((event.clientX - from.x) / box.width) * data.columns * 1.2, data.columns - 1),
      y: clamp(from.spot.y - ((event.clientY - from.y) / box.height) * data.rows * 1.2, data.rows - 1),
    });
  };

  const column = Math.round(spot.x);
  const row = Math.round(spot.y);

  return (
    <div className="mb-8 max-w-[820px]">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h2 className="mr-2 text-[13px] font-semibold text-[#111]">Look around the room</h2>
        {data.views.map((v, k) => (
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
        role="img"
        aria-label={`${name}: the ${data.views[view].name} wall, drag to move your eye`}
        className="relative w-full cursor-grab touch-none select-none overflow-hidden rounded-[14px] bg-[#111] active:cursor-grabbing"
        style={{
          aspectRatio: data.width / data.height,
          backgroundImage: `url(${data.views[view].image})`,
          backgroundSize: `${data.columns * 100}% ${data.rows * 100}%`,
          backgroundPosition: `${(column / (data.columns - 1)) * 100}% ${(row / (data.rows - 1)) * 100}%`,
        }}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={() => (grab.current = null)}
        onPointerCancel={() => (grab.current = null)}
      >
        {!touched && (
          <span className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full bg-black/70 px-3 py-1 text-[12px] font-semibold text-white">
            Drag to move your eye
          </span>
        )}
      </div>
      <p className="mt-2 text-[12px] leading-[1.4] text-[#777]">{data.note} Pictures made ahead of time, not a live simulation.</p>
    </div>
  );
};

export default Around;
