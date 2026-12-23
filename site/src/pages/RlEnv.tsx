import { useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { REPO, envRuns, fallbackSource, models, worlds } from '../data/worlds';
import envInputsData from '../data/envInputs.json';

interface EnvInput {
  prompt: string;
  images: string[];
  total: number;
  video?: string;
  aspect?: number;
  outputs?: Record<string, string>;
}

const envInputs = envInputsData as Record<string, EnvInput>;

// Fill the panel when the shapes are close; otherwise show the whole picture.
const fitClass = (own: number | null, panel: number) =>
  `absolute inset-0 h-full w-full ${
    own !== null && Math.abs(own / panel - 1) < 0.095 ? 'object-cover' : 'object-contain'
  }`;

const ModelVideo = ({
  src,
  label,
  className,
  aspect,
}: {
  src: string;
  label: string;
  className?: string;
  aspect?: number;
}) => {
  const ref = useRef<HTMLVideoElement>(null);
  const [own, setOwn] = useState<number | null>(null);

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
      controls
      loop
      muted
      playsInline
      preload="metadata"
      onLoadedMetadata={(e) => setOwn(e.currentTarget.videoWidth / e.currentTarget.videoHeight)}
      className={className ?? fitClass(own, aspect ?? 16 / 9)}
    />
  );
};

const InputPanel = ({ input, name, aspect }: { input: EnvInput; name: string; aspect: number }) => {
  const [frame, setFrame] = useState(0);
  const [open, setOpen] = useState(false);
  const [own, setOwn] = useState<number | null>(null);
  const [held, setHeld] = useState(false);
  const count = input.images.length;

  useEffect(() => {
    setFrame(0);
    setOpen(false);
  }, [input]);

  useEffect(() => {
    if (count < 2 || held) return;
    const timer = window.setInterval(() => setFrame((f) => (f + 1) % count), 700);
    return () => window.clearInterval(timer);
  }, [input, count, held]);

  const long = input.prompt.length > 420;
  // Prompts that draw a grid in characters need fixed-width columns.
  const drawn = /^#{8,}$/m.test(input.prompt);

  return (
    <>
      {input.video && (
        <div className="relative overflow-hidden bg-[#111]" style={{ aspectRatio: aspect }}>
          <ModelVideo src={input.video} label={`What the model is shown in ${name}`} aspect={aspect} />
        </div>
      )}
      {!input.video && count === 0 && (
        <div
          className="flex w-full items-center justify-center bg-[#14151d] text-[13px] text-[#6f7380]"
          style={{ aspectRatio: aspect }}
        >
          Text only
        </div>
      )}
      {!input.video && count > 0 && (
        <div
          className="relative overflow-hidden bg-[#111]"
          style={{ aspectRatio: aspect }}
          onMouseEnter={() => setHeld(true)}
          onMouseLeave={() => setHeld(false)}
        >
          <img
            src={input.images[Math.min(frame, count - 1)]}
            alt={`What the model is shown in ${name}`}
            onLoad={(e) => setOwn(e.currentTarget.naturalWidth / e.currentTarget.naturalHeight)}
            className={fitClass(own, aspect)}
          />
          {input.total > 1 && (
            <span className="pointer-events-none absolute right-2 top-2 rounded-full bg-black/70 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-white">
              {count < input.total ? `${count} of ${input.total} pictures` : `${frame + 1} / ${count}`}
            </span>
          )}
        </div>
      )}
      <div className="px-3 py-3">
        <p
          className={`text-[13px] leading-[1.55] text-[#b9bcc6] ${
            drawn && open ? 'overflow-x-auto whitespace-pre font-mono text-[11px]' : 'whitespace-pre-wrap break-words'
          } ${long && !open ? 'max-h-[122px] overflow-hidden' : ''}`}
        >
          {input.prompt}
        </p>
        {long && (
          <button
            type="button"
            onClick={() => setOpen((o) => !o)}
            className="mt-2 text-[13px] font-medium text-[#ff9b58] hover:text-[#ffb784]"
          >
            {open ? 'Show less' : 'Show all'}
          </button>
        )}
      </div>
    </>
  );
};

const columnTitle =
  "font-['Google_Sans','Noto_Sans',sans-serif] bg-[#0a0b12] px-3 py-2.5 text-[18px] font-bold leading-[1.25] text-white";

const RlEnv = () => {
  const { id } = useParams<{ id: string }>();
  const index = worlds.findIndex((w) => w.id === id);
  const world = index >= 0 ? worlds[index] : undefined;

  useEffect(() => {
    window.scrollTo(0, 0);
    const previous = document.title;
    document.title = world ? `${world.name} — Whimsical Bench` : 'Whimsical Bench';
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
  }, [world]);

  if (!world) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-white px-5 font-['Noto_Sans',sans-serif] text-[#363636]">
        <p className="mb-4 text-[20px]">Environment not found.</p>
        <Link to="/" className="rounded-full bg-[#363636] px-5 py-2 text-[15px] text-white hover:bg-[#222]">
          ← Back to Whimsical Bench
        </Link>
      </div>
    );
  }

  const runs = envRuns[world.id] ?? {};
  const input = envInputs[world.id];
  const aspect = input?.aspect ?? 16 / 9;
  const hasPerModelVideos = models.some((m) => Boolean(runs[m.slug]?.video));
  const prevWorld = worlds[(index + worlds.length - 1) % worlds.length];
  const nextWorld = worlds[(index + 1) % worlds.length];
  const codeHref = world.href ?? (world.folder ? `${REPO}/tree/main/${world.folder}` : REPO);
  const backPath = /(^|\.)whimsicalbench\.com$/.test(window.location.hostname) ? '/' : '/rl';

  return (
    <div className="min-h-screen bg-white font-['Noto_Sans',sans-serif] text-[17px] leading-[1.6] text-[#363636]">
      <div className="mx-auto max-w-[1440px] px-5 pb-20 pt-8 md:pt-12">
        <div className="mb-8 flex flex-wrap items-center justify-between gap-3">
          <Link
            to={backPath}
            className="inline-flex items-center gap-1.5 rounded-full border border-[#e5e5e5] px-4 py-1.5 text-[15px] text-[#363636] hover:border-[#bbb] hover:text-[#111]"
          >
            ← All environments
          </Link>
          {world.id === 'cottagebowl3d' && (
            <Link
              to={`/env/${world.id}/replay`}
              className="inline-flex items-center gap-1.5 rounded-full border border-[#e5e5e5] px-4 py-1.5 text-[15px] text-[#363636] hover:border-[#bbb] hover:text-[#111]"
            >
              Step through every request
            </Link>
          )}
          <a
            href={codeHref}
            target="_blank"
            rel="noopener noreferrer"
            className="rounded-full bg-[#363636] px-4 py-1.5 text-[14px] text-white hover:bg-[#222]"
          >
            {world.href ? 'Source' : 'View code'}
          </a>
        </div>

        <header className="mb-10 max-w-[820px]">
          <h1 className="font-['Google_Sans','Noto_Sans',sans-serif] text-[32px] font-medium leading-[1.15] text-[#111] md:text-[42px]">
            {world.name}
          </h1>
          <p className="mt-3 text-[18px] leading-[1.55] text-[#333]">{world.text}</p>
          <p className="mt-3 text-[15px] leading-[1.55] text-[#666]">{world.result}</p>
        </header>

        {!hasPerModelVideos && (
          <div className="mb-8 max-w-[720px] overflow-hidden rounded-[22px] border border-[#ececec] bg-white shadow-sm">
            {world.video ? (
              <ModelVideo src={fallbackSource(world)} label={`${world.name} replay`} className="block w-full" />
            ) : (
              <img src={fallbackSource(world)} alt={`${world.name} replay`} className="block w-full" />
            )}
          </div>
        )}

        <div
          className={`grid grid-cols-1 overflow-hidden rounded-[14px] bg-[#0a0b12] sm:grid-cols-2 ${
            input ? 'lg:grid-cols-4' : 'lg:grid-cols-3'
          }`}
        >
          {input && (
            <div className="flex min-w-0 flex-col border-b border-[#1c1e28] lg:border-b-0">
              <h2 className={columnTitle}>Input</h2>
              <InputPanel input={input} name={world.name} aspect={aspect} />
            </div>
          )}
          {models.map((model) => {
            const run = runs[model.slug];
            const video = input?.outputs?.[model.slug] ?? run?.video;
            const score = run?.score;
            const pct = score !== undefined ? Math.round(score * 100) : null;

            return (
              <div
                key={model.slug}
                className="flex min-w-0 flex-col border-b border-[#1c1e28] last:border-b-0 lg:border-b-0"
              >
                <h2 className={columnTitle}>{model.name}</h2>
                {video ? (
                  <div className="relative overflow-hidden bg-[#111]" style={{ aspectRatio: aspect }}>
                    <ModelVideo src={video} label={`${model.name} attempting ${world.name}`} aspect={aspect} />
                    {run && (
                      <div
                        aria-hidden="true"
                        className={`pointer-events-none absolute inset-0 border-[4px] ${
                          run.won ? 'border-[#8bdb91]' : 'border-[#e4746f]'
                        }`}
                      />
                    )}
                  </div>
                ) : (
                  <div
                    className="flex w-full items-center justify-center bg-[#14151d] text-[13px] text-[#6f7380]"
                    style={{ aspectRatio: aspect }}
                  >
                    No clip yet
                  </div>
                )}
                <div className="px-3 py-3 text-[14px] leading-[1.5] text-[#b9bcc6]">
                  {video && run && (
                    <p className={run.won ? 'text-[#8bdb91]' : 'text-[#e4746f]'}>
                      clip: {run.won ? 'passed' : 'failed'}
                      {run.variant ? ` (${run.variant})` : ''}
                    </p>
                  )}
                  {pct !== null ? (
                    <p className="tabular-nums">
                      score {pct}%
                      {run?.wins !== undefined && run?.attempts !== undefined && (
                        <span className="text-[#6f7380]">
                          {' '}
                          {run.wins} of {run.attempts} runs
                        </span>
                      )}
                    </p>
                  ) : (
                    <p className="text-[#6f7380]">No saved score</p>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        <nav className="mt-14 flex items-center justify-between border-t border-[#eeeeee] pt-6 text-[15px]">
          <Link to={`/env/${prevWorld.id}`} className="text-[#555] hover:text-[#111]">
            ← {prevWorld.name}
          </Link>
          <Link to={`/env/${nextWorld.id}`} className="text-[#555] hover:text-[#111]">
            {nextWorld.name} →
          </Link>
        </nav>
      </div>
    </div>
  );
};

export default RlEnv;
