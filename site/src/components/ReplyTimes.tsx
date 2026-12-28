import { envRuns, models } from '../data/worlds';

const target = 25;
const runs = envRuns.timedreply;
const longest = Math.max(target + 1, ...models.flatMap(model => runs[model.slug]?.seconds ?? []));
const scale = Math.ceil(longest / 10) * 10;
const position = (seconds: number) => `${seconds / scale * 100}%`;

export default function ReplyTimes() {
  return (
    <figure className="mb-6 mt-3 text-[13px] tabular-nums">
      <figcaption className="mb-2 flex justify-between text-[#666]">
        <span>Replies 1–6, top to bottom</span>
        <span>Closest to 25 s</span>
      </figcaption>
      {models.map(({ slug, name }) => {
        const times = runs[slug]?.seconds;
        if (!times?.length) return null;
        const closest = times.reduce((best, time) => Math.abs(time - target) < Math.abs(best - target) ? time : best);
        return (
          <div key={slug}>
            <div className="flex justify-between text-[15px]">
              <span>{name}</span>
              <span className="font-medium">{closest.toFixed(2)} s</span>
            </div>
            <div className="relative mb-3 mt-1">
              <div className="absolute inset-y-0 bg-teal-100" style={{ left: position(target - 1), width: position(2) }} />
              <div className="absolute inset-y-0 border-l border-teal-700" style={{ left: position(target) }} />
              {times.map((time, index) => (
                <div key={index} className="relative h-2">
                  <div className="absolute inset-x-0 top-1/2 border-t border-black/5" />
                  <span
                    className="absolute h-2 w-2 -translate-x-1/2 rounded-full bg-[#555]"
                    style={{ left: position(time) }}
                    title={`Reply ${index + 1} took ${time.toFixed(2)} s`}
                  />
                </div>
              ))}
            </div>
          </div>
        );
      })}
      <div className="relative flex justify-between text-[#666]">
        <span>0 s</span>
        <span className="absolute -translate-x-1/2 font-medium text-teal-800" style={{ left: position(target) }}>24–26 s</span>
        <span>{scale} s</span>
      </div>
    </figure>
  );
}
