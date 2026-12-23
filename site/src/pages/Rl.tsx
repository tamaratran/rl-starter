import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  REPO,
  envRuns,
  firstSentence,
  models,
  pickRandomClip,
  worlds,
  type PickedClip,
  type WorldItem,
} from '../data/worlds';

const AutoPlayVideo = ({
  src,
  className,
  label,
}: {
  src: string;
  className: string;
  label: string;
}) => {
  const ref = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            video.play().catch(() => {});
          } else {
            video.pause();
          }
        }
      },
      { rootMargin: '120px' },
    );
    observer.observe(video);
    return () => observer.disconnect();
  }, [src]);

  return (
    <video
      ref={ref}
      src={src}
      aria-label={label}
      loop
      muted
      playsInline
      preload="metadata"
      className={className}
    />
  );
};

const scoreColor = (score: number) => {
  if (score >= 0.67) return 'bg-[#16a34a]';
  if (score > 0) return 'bg-[#ea580c]';
  return 'bg-[#d4d4d8]';
};

const WorldCard = ({ world, clip }: { world: WorldItem; clip: PickedClip }) => {
  const runs = envRuns[world.id] ?? {};

  return (
    <Link
      to={`/env/${world.id}`}
      className="group flex flex-col overflow-hidden rounded-[22px] border border-[#ececec] bg-white shadow-[0_1px_2px_rgba(0,0,0,0.04)] transition duration-200 hover:-translate-y-0.5 hover:border-[#d6d6d6] hover:shadow-[0_10px_28px_rgba(0,0,0,0.08)]"
    >
      <div className="relative overflow-hidden bg-[#f4f4f5]">
        {clip.isVideo ? (
          <AutoPlayVideo
            src={clip.src}
            label={`${world.name} simulation${clip.modelName ? ` by ${clip.modelName}` : ''}`}
            className="block aspect-video w-full object-cover"
          />
        ) : (
          <img
            src={clip.src}
            alt={`${world.name} replay`}
            loading="lazy"
            className="block aspect-video w-full object-cover"
          />
        )}
      </div>

      <div className="flex flex-1 flex-col justify-between gap-4 p-4">
        <div>
          <div className="mb-1 flex items-baseline justify-between gap-2">
            <h2 className="font-['Google_Sans','Noto_Sans',sans-serif] text-[19px] font-medium text-[#111] group-hover:text-[#ff5a36]">
              {world.name}
            </h2>
          </div>
          <p className="text-[14px] leading-[1.45] text-[#555]">{firstSentence(world.text)}</p>
        </div>

        <div className="grid grid-cols-3 gap-x-3 gap-y-2 border-t border-[#f0f0f0] pt-3">
          {models.map((model) => {
            const run = runs[model.slug];
            const score = run?.score;
            const pct = score !== undefined ? Math.round(score * 100) : null;
            return (
              <div key={model.slug} className="min-w-0">
                <div className="flex items-baseline justify-between gap-1 text-[12px]">
                  <span className="truncate text-[#666]">{model.short}</span>
                  <span className="shrink-0 font-medium tabular-nums text-[#222]">
                    {pct !== null ? `${pct}%` : '—'}
                  </span>
                </div>
                <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#f1f1f3]">
                  {pct !== null && (
                    <div
                      className={`h-full rounded-full ${scoreColor(score!)}`}
                      style={{ width: `${Math.max(pct, pct > 0 ? 6 : 0)}%` }}
                    />
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </Link>
  );
};

const Rl = () => {
  const [clips] = useState<Record<string, PickedClip>>(() =>
    Object.fromEntries(worlds.map((world) => [world.id, pickRandomClip(world)])),
  );

  const [teaser] = useState(() =>
    worlds
      .filter((item) => item.video)
      .map((item) => ({ item, order: Math.random() }))
      .sort((a, b) => a.order - b.order)
      .slice(0, 4)
      .map(({ item }) => item),
  );

  useEffect(() => {
    const previous = document.title;
    document.title = 'Whimsical Bench';
    const fonts = document.createElement('link');
    fonts.rel = 'stylesheet';
    fonts.href = 'https://fonts.googleapis.com/css2?family=Noto+Sans:wght@400;500;600&family=Google+Sans:wght@400;500&display=swap';
    document.head.appendChild(fonts);
    const icons = [...document.querySelectorAll<HTMLLinkElement>('link[rel="icon"]')].map((link) => [link, link.href] as const);
    icons.forEach(([link]) => (link.href = '/rl/favicon.svg'));
    return () => {
      document.title = previous;
      fonts.remove();
      icons.forEach(([link, href]) => (link.href = href));
    };
  }, []);

  return (
    <div className="min-h-screen bg-white font-['Noto_Sans',sans-serif] text-[17px] leading-[1.6] text-[#363636]">
      <header className="px-5 pb-9 pt-12 text-center md:pt-[72px]">
        <h1 className="mx-auto mb-5 max-w-[900px] font-['Google_Sans','Noto_Sans',sans-serif] text-[32px] leading-[1.15] text-[#222] md:text-[46px]">
          Whimsical Bench
        </h1>
        <div className="mt-5 flex flex-wrap justify-center gap-2.5">
          {[
            ['Code', REPO],
            ['Runs', `${REPO}/blob/main/evals/bench/replays/README.md`],
          ].map(([label, href]) => (
            <a
              key={label}
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="rounded-full bg-[#363636] px-5 py-2 text-[16px] text-white hover:bg-[#222]"
            >
              {label}
            </a>
          ))}
        </div>
      </header>

      <div className="mx-auto grid max-w-[1100px] grid-cols-2 gap-1.5 px-5 md:grid-cols-4">
        {teaser.map((item) => {
          const clip = clips[item.id];
          return (
            <Link
              key={item.id}
              to={`/env/${item.id}`}
              aria-label={`Inspect ${item.name}`}
              className="group relative block overflow-hidden rounded bg-[#f4f4f5]"
            >
              <AutoPlayVideo
                src={clip.src}
                label={item.name}
                className="block aspect-video w-full object-cover transition duration-200 group-hover:scale-[1.02]"
              />
              <span className="pointer-events-none absolute bottom-1.5 left-1.5 rounded bg-black/65 px-2 py-0.5 text-[11px] font-medium text-white">
                {item.name}
              </span>
            </Link>
          );
        })}
      </div>

      <section className="mx-auto mt-14 max-w-[760px] px-5">
        <p className="md:text-justify">
          Whimsical Bench is a set of {worlds.length} small environments that test whether an AI model can look at a picture, a video or a
          sound and decide what to do. The model sends back its moves and the environment tells it if it won. Any model can be used. Click
          any environment to watch each model attempt the simulation.
        </p>
      </section>

      <section className="mt-14 bg-[#fafafa] px-5 py-14">
        <div className="mx-auto grid max-w-[1160px] grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
          {worlds.map((world) => (
            <WorldCard key={world.id} world={world} clip={clips[world.id]} />
          ))}
        </div>
      </section>
    </div>
  );
};

export default Rl;
