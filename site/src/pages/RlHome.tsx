import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import times from '../data/envTimes.json';
import { REPO, envRuns, models, worldPath, worlds, type WorldItem } from '../data/worlds';

const display = "font-['Google_Sans','Noto_Sans',sans-serif]";
const percent = (score: number) => `${Math.round(score * 100)}%`;
const HIGHLIGHTS = ['concert3d', 'dockyard3d', 'alarm', 'earthquake'];
// Pages that play each model's run; their cards play one of those runs, picked at random.
const REPLAYED = new Set([
  'alarm', 'cameraman', 'concert3d', 'cottagebowl3d', 'dockyard3d', 'earthquake',
  'grocery3d', 'hotelroom', 'labyrinth', 'mirror', 'spacewalk3d', 'sudoku1000', 'vinyl', 'longword', 'timedreply', 'geoguesser',
]);
// Fixed-media tasks have no run to replay, so their cards play the footage the models were given.
const FOOTAGE: Record<string, string> = {
  bags: '/rl/inputs/bags/round1.mp4',
  cups: '/rl/inputs/cups/round1.mp4',
  penread: '/rl/inputs/penread/round1.mp4',
  lipread: '/rl/inputs/lipread/source.mp4',
  retro: '/rl/inputs/retro/board.mp4',
  record: '/rl/inputs/record/0.mp4',
};
const STILLS = new Set(['geoguesser', 'keysound', 'poker', 'vinyl', 'weigh']);
const PICTURES: Record<string, string> = { maze: '/rl/maze.gif', backwards: '/rl/backwards.gif', poker: '/rl/poker.gif' };
const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const timeOf = (id: string, slug: string) => (times as Record<string, Record<string, number>>)[id]?.[slug];
const duration = (seconds: number) =>
  seconds < 90 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`;
const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

const rows = worlds.map((world) => {
  const scores = models.map((model) => envRuns[world.id]?.[model.slug]?.score);
  const played = scores.filter((score): score is number => score !== undefined);
  return { world, scores, mean: played.reduce((sum, score) => sum + score, 0) / played.length };
});
// The overall score only averages environments every model has played, so no model is ranked on a different set.
const shared = rows.filter((row) => row.scores.every((score) => score !== undefined));
const overall = models.map((_, index) => shared.reduce((sum, row) => sum + row.scores[index]!, 0) / shared.length);
// Likewise the typical time only counts environments with a saved time for every model.
const timed = worlds.filter((world) => models.every((model) => timeOf(world.id, model.slug) !== undefined));
const typical = models.map((model) => median(timed.map((world) => timeOf(world.id, model.slug)!)));
const hardest = [...rows].sort((a, b) => a.mean - b.mean);

function Clip({ world, shape = 'aspect-[16/10]', tag = true }: { world: WorldItem; shape?: string; tag?: boolean }) {
  const [pick] = useState(() => Math.floor(Math.random() * models.length));
  const ref = useRef<HTMLVideoElement>(null);
  const runs = REPLAYED.has(world.id) ? models.filter((model) => envRuns[world.id]?.[model.slug]?.video) : [];
  const model = runs.length ? runs[pick % runs.length] : undefined;
  const src = model ? envRuns[world.id][model.slug].video : FOOTAGE[world.id];

  useEffect(() => {
    const video = ref.current;
    if (!video || still) return;
    // Only clips on screen play, so a phone never decodes all of them at once.
    const watcher = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) video.play().catch(() => {});
      else video.pause();
    }, { threshold: 0.25 });
    watcher.observe(video);
    return () => watcher.disconnect();
  }, [src]);

  const frame = `${shape} w-full bg-[#f4f1ea] object-cover`;
  if (src) {
    return (
      <div className="relative">
        <video ref={ref} src={src} poster={`/rl/thumbs/${world.id}.jpg`} muted loop playsInline preload="none" className={frame} />
        {model && tag && (
          <span className="absolute left-2 top-2 rounded-full bg-black/65 px-2 py-0.5 text-[12px] text-white">{model.name}</span>
        )}
      </div>
    );
  }
  if (STILLS.has(world.id) || PICTURES[world.id]) {
    return <img src={(!still && PICTURES[world.id]) || `/rl/thumbs/${world.id}.jpg`} alt="" className={frame} />;
  }
  return (
    <div className={`${display} ${frame} flex items-center justify-center px-3 text-center text-[17px] font-medium text-[#363636] sm:text-[22px]`}>
      {world.name}
    </div>
  );
}

const firstSentence = (text: string) => text.match(/^.*?[.!?](?=\s|$)/)?.[0] ?? text;
const barColour = (score: number) =>
  score >= 0.67 ? 'bg-[#16a34a]' : score > 0 ? 'bg-[#ea580c]' : 'bg-[#d4d4d8]';

function Card({ world, scores }: { world: WorldItem; scores: (number | undefined)[] }) {
  return (
    <Link
      to={worldPath(world)}
      className="group flex flex-col overflow-hidden rounded-[22px] border border-[#ececec] bg-white shadow-[0_1px_2px_rgba(0,0,0,0.04)] transition duration-200 hover:-translate-y-0.5 hover:border-[#d6d6d6] hover:shadow-[0_10px_28px_rgba(0,0,0,0.08)]"
    >
      <Clip world={world} shape="aspect-video" />
      <div className="flex flex-1 flex-col justify-between gap-4 p-4">
        <div>
          <h2 className={`${display} mb-1 text-[19px] font-medium text-[#111] group-hover:text-[#ff5a36]`}>{world.name}</h2>
          <p className="text-[14px] leading-[1.45] text-[#555]">{firstSentence(world.text)}</p>
        </div>
        <div className="grid grid-cols-3 gap-x-3 border-t border-[#f0f0f0] pt-3">
          {models.map((model, index) => {
            const score = scores[index];
            const shown = score === undefined ? null : Math.round(score * 100);
            return (
              <div key={model.slug} className="min-w-0">
                <div className="flex items-baseline justify-between gap-1 text-[12px]">
                  <span className="truncate text-[#666]">{model.short}</span>
                  <span className="shrink-0 font-medium tabular-nums text-[#222]">{shown === null ? '–' : `${shown}%`}</span>
                </div>
                <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#f1f1f3]">
                  {shown !== null && (
                    <div className={`h-full rounded-full ${barColour(score!)}`} style={{ width: `${Math.max(shown, shown > 0 ? 6 : 0)}%` }} />
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </Link>
  );
}

export default function RlHome() {
  useEffect(() => {
    document.title = 'Whimsical Bench';
  }, []);

  return (
    <div className="min-h-screen bg-white font-['Noto_Sans',sans-serif] text-[17px] leading-[1.6] text-[#363636]">
      <header className="px-5 pb-9 pt-12 text-center md:pt-[72px]">
        <h1 className={`${display} mx-auto mb-5 text-[32px] leading-[1.15] text-[#222] md:text-[46px]`}>Whimsical Bench</h1>
        <div className="mt-5 flex flex-wrap justify-center gap-2.5">
          <a href={REPO} target="_blank" rel="noopener noreferrer" className="rounded-full bg-[#363636] px-5 py-2 text-[16px] text-white hover:bg-[#222]">
            Code
          </a>
          <Link to={worldPath(worlds[0])} className="rounded-full bg-[#363636] px-5 py-2 text-[16px] text-white hover:bg-[#222]">
            Runs
          </Link>
        </div>
      </header>

      <div className="mx-auto grid max-w-[1100px] grid-cols-2 gap-1.5 px-5 md:grid-cols-4">
        {HIGHLIGHTS.map((id) => rows.find((row) => row.world.id === id)!.world).map((world) => (
          <Link key={world.id} to={worldPath(world)} className="group relative block overflow-hidden rounded bg-[#f4f4f5]">
            <Clip world={world} shape="aspect-video" tag={false} />
            <span className="pointer-events-none absolute bottom-1.5 left-1.5 rounded bg-black/65 px-2 py-0.5 text-[11px] font-medium text-white">{world.name}</span>
          </Link>
        ))}
      </div>

      <section className="mx-auto mt-14 max-w-[760px] px-5">
        <p className="md:text-justify">
          Whimsical Bench is a set of {worlds.length} small environments that test whether an AI model can look at a picture, a video or a
          sound and decide what to do. The model sends back its moves and the environment tells it if it won. Any model can be used. Click
          any environment to watch each model attempt the simulation.
        </p>
        <div className="mt-10 grid grid-cols-3 gap-2 text-center">
          {models.map((model, index) => (
            <div key={model.slug}>
              <p className={`${display} text-[36px] leading-none tabular-nums text-[#222] md:text-[46px]`}>{percent(overall[index])}</p>
              <p className="mt-2 text-[14px] text-[#333] md:text-[15px]">
                <span className="sm:hidden">{model.short}</span>
                <span className="hidden sm:inline">{model.name}</span>
              </p>
              <p className="text-[12px] text-[#888] md:text-[13px]">{duration(typical[index])} per attempt</p>
            </div>
          ))}
        </div>
        <p className="mt-3 text-center text-[13px] text-[#888]">Average score across the {shared.length} environments all three models played</p>
      </section>

      <section className="mt-14 bg-[#fafafa] px-5 py-14">
        <div className="mx-auto grid max-w-[1160px] grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
          {hardest.map(({ world, scores }) => <Card key={world.id} world={world} scores={scores} />)}
        </div>
      </section>
    </div>
  );
}
