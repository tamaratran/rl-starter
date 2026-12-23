import { useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { REPO, envRuns, fallbackSource, models, worlds } from '../data/worlds';
import envInputsData from '../data/envInputs.json';
import envSpecsData from '../data/envSpecs.json';
import envCallsData from '../data/envCalls.json';

interface EnvInput {
  note?: string;
  real?: { video: string; aspect: number; by: string; href: string; text: string };
  prompt: string;
  images: string[];
  total: number;
  video?: string;
  aspect?: number;
  outputs?: Record<string, string>;
  // For tasks answered in words: what each model answered on the clip shown.
  answers?: Record<string, { text: string; won: boolean; reason: string }>;
  // Several clips of the same task, each with its own input and answers; the page shows one at a time.
  rounds?: (Pick<EnvInput, 'prompt' | 'total' | 'video' | 'aspect' | 'answers'> & { name: string })[];
}

const envInputs = envInputsData as Record<string, EnvInput>;

interface EnvSpec {
  kind: 'world' | 'virtual' | 'oneshot';
  objective: string;
  given: string[];
  actions: { name: string; detail: string }[];
  turns: string;
  // For tasks scored against a fixed answer set: the answers that score, round by round.
  accepted?: { title: string; columns: string[]; rounds: string[][] };
}

const envSpecs = envSpecsData as Record<string, EnvSpec>;

const kinds: Record<EnvSpec['kind'], { label: string; note: string }> = {
  world: {
    label: 'Interactive 3D world',
    note: 'The AI is placed in a 3D world. It sees a picture of it, picks an action, and sees what changed.',
  },
  virtual: {
    label: 'Virtual environment',
    note: 'The AI works a screen. It sees a picture of it, picks an action, and sees what changed.',
  },
  oneshot: {
    label: 'One look, one answer',
    note: 'The AI is shown the input once and gives a single answer.',
  },
};

const specTitle = 'mb-2 text-[12px] font-semibold uppercase tracking-[0.08em] text-[#888]';

const SpecPanel = ({ spec }: { spec: EnvSpec }) => (
  <section className="mb-10 grid grid-cols-1 gap-x-10 gap-y-7 rounded-[20px] border border-[#eaeaea] bg-[#fafafa] px-6 py-6 text-[15px] leading-[1.55] text-[#333] lg:grid-cols-3">
    <div>
      <h2 className={specTitle}>Objective</h2>
      <p>{spec.objective}</p>
    </div>
    <div>
      <h2 className={specTitle}>What the AI is given</h2>
      <ul className="list-disc space-y-1 pl-5">
        {spec.given.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </div>
    <div>
      <h2 className={specTitle}>Actions it can take</h2>
      <ul className="space-y-1">
        {spec.actions.map((action) => (
          <li key={action.name}>
            <span className="rounded bg-[#ececec] px-1.5 py-0.5 font-mono text-[13px] text-[#111]">{action.name}</span>{' '}
            <span className="text-[#555]">{action.detail}</span>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-[13px] text-[#777]">{spec.turns}</p>
    </div>
    {spec.accepted && (
      <div className="lg:col-span-3">
        <h2 className={specTitle}>{spec.accepted.title}</h2>
        <div
          className="overflow-x-auto bg-[#0a0b12] px-4 py-3"
          role="region"
          aria-label={spec.accepted.title}
          tabIndex={0}
        >
          <table className="w-full border-collapse text-left font-mono text-[12.5px] leading-[1.5] text-[#d8dae3]">
            <thead>
              <tr>
                {spec.accepted.columns.map((column) => (
                  <th key={column} className="pb-1.5 pr-5 font-normal text-[#7d8194]">
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {spec.accepted.rounds.map((round) => (
                <tr key={round.join('|')} className="border-t border-[#1d1f2b] align-top">
                  <td className="whitespace-nowrap py-1 pr-5">{round[0]}</td>
                  <td className="whitespace-nowrap py-1 pr-5 text-[#7d8194]">{round[1]}</td>
                  <td className="whitespace-nowrap py-1 text-[#8bdb91] lg:whitespace-normal">{round[2]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    )}
  </section>
);

interface SavedCall {
  prompt: string;
  pictures: string[];
  answer: unknown;
}

interface SavedRun {
  variant?: string;
  seed?: number;
  score: number;
  reason?: string;
  calls: SavedCall[];
}

const envCalls = envCallsData as Record<string, string[]>;

// Prompts that draw a grid in characters need fixed-width columns.
const DRAWN = /^#{8,}$/m;
const callPill = (on: boolean) =>
  `rounded-full px-3.5 py-1 text-[14px] ${
    on ? 'bg-[#363636] text-white' : 'border border-[#e5e5e5] text-[#363636] hover:border-[#bbb]'
  }`;
const callStep = 'rounded-full border border-[#e5e5e5] px-3.5 py-1 hover:border-[#bbb] disabled:opacity-40';

// One saved attempt per model, call by call: what was sent and what came back.
const SavedCalls = ({ envId }: { envId: string }) => {
  const available = models.filter((m) => envCalls[envId]?.includes(m.slug));
  const [slug, setSlug] = useState(available[0]?.slug);
  const [run, setRun] = useState<SavedRun>();
  const [step, setStep] = useState(0);

  useEffect(() => {
    setRun(undefined);
    setStep(0);
    if (!slug) return;
    let current = true;
    fetch(`/rl/calls/${envId}/${slug}.json`)
      .then((r) => r.json())
      .then((saved: SavedRun) => current && setRun(saved))
      .catch(() => {});
    return () => {
      current = false;
    };
  }, [envId, slug]);

  if (!slug) return null;
  const call = run?.calls[Math.min(step, run.calls.length - 1)];

  return (
    <section className="mt-12">
      <h2 className="font-['Google_Sans','Noto_Sans',sans-serif] text-[24px] font-medium text-[#111]">
        Every call of one attempt
      </h2>
      <p className="mt-1 max-w-[820px] text-[15px] text-[#666]">
        The pictures and text sent to the model on each call of one saved attempt, and what it sent back.
      </p>

      <div className="mt-5 flex flex-wrap items-center gap-2">
        {available.map((m) => (
          <button key={m.slug} onClick={() => setSlug(m.slug)} className={callPill(m.slug === slug)}>
            {m.name}
          </button>
        ))}
        {run && (
          <span className="ml-auto text-[14px] tabular-nums text-[#777]">
            {run.variant ? `${run.variant}, ` : ''}score {Math.round(run.score * 100)}%
            {run.reason ? `: ${run.reason}` : ''}
          </span>
        )}
      </div>

      {run && call && (
        <div className="mt-4 overflow-hidden rounded-[20px] border border-[#eaeaea] bg-white">
          <div className="flex items-center justify-between gap-3 border-b border-[#f1f1f1] px-4 py-3 text-[14px]">
            <button onClick={() => setStep(step - 1)} disabled={step === 0} className={callStep}>
              ← Previous
            </button>
            <span className="tabular-nums text-[#555]">
              Call {step + 1} of {run.calls.length}
            </span>
            <button
              onClick={() => setStep(step + 1)}
              disabled={step >= run.calls.length - 1}
              className={callStep}
            >
              Next →
            </button>
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2">
            <div className="space-y-3 bg-[#f7f7f7] p-4">
              <h3 className={specTitle}>
                {call.pictures.length === 0
                  ? 'No picture sent'
                  : call.pictures.length === 1
                    ? 'Picture sent'
                    : `${call.pictures.length} pictures sent`}
              </h3>
              <div
                className={
                  call.pictures.length > 4 ? 'grid max-h-[640px] grid-cols-3 gap-2 overflow-y-auto' : 'space-y-3'
                }
              >
                {call.pictures.map((picture, i) => (
                  <img
                    key={`${picture}-${i}`}
                    src={`/rl/calls/pictures/${picture}`}
                    alt={`Picture ${i + 1} sent to the model`}
                    loading="lazy"
                    className="mx-auto block max-h-[560px] max-w-full rounded-[10px] border border-[#e5e5e5]"
                  />
                ))}
              </div>
            </div>
            <div className="min-w-0 space-y-5 p-4">
              <div>
                <h3 className={specTitle}>Text sent</h3>
                <p
                  className={`max-h-[360px] overflow-auto leading-[1.55] text-[#333] ${
                    DRAWN.test(call.prompt)
                      ? 'whitespace-pre font-mono text-[12px]'
                      : 'whitespace-pre-wrap break-words text-[14px]'
                  }`}
                >
                  {call.prompt}
                </p>
              </div>
              <div>
                <h3 className={specTitle}>Model answered</h3>
                <pre className="max-h-[300px] overflow-auto whitespace-pre-wrap break-words rounded-[10px] bg-[#f4f4f5] p-3 text-[12.5px] leading-[1.5] text-[#222]">
                  {JSON.stringify(call.answer, null, 1)}
                </pre>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};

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
  const drawn = DRAWN.test(input.prompt);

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
        {input.note && <p className="mb-2 text-[12px] leading-[1.5] text-[#ff9b58]">{input.note}</p>}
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

const step =
  'inline-flex items-center gap-1.5 rounded-full border border-[#e5e5e5] px-4 py-1.5 text-[15px] text-[#363636] hover:border-[#bbb] hover:text-[#111]';

const RlEnv = () => {
  const { id } = useParams<{ id: string }>();
  const index = id === undefined ? 0 : worlds.findIndex((w) => w.id === id);
  const world = index >= 0 ? worlds[index] : undefined;
  const [round, setRound] = useState(0);

  useEffect(() => setRound(0), [id]);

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
          Back to the first environment
        </Link>
      </div>
    );
  }

  const runs = envRuns[world.id] ?? {};
  const whole = envInputs[world.id];
  const rounds = whole?.rounds;
  const input = rounds ? { ...whole, ...rounds[Math.min(round, rounds.length - 1)] } : whole;
  const spec = envSpecs[world.id];
  const aspect = input?.aspect ?? 16 / 9;
  const hasPerModelVideos = models.some((m) => Boolean(runs[m.slug]?.video));
  const prevWorld = worlds[(index + worlds.length - 1) % worlds.length];
  const nextWorld = worlds[(index + 1) % worlds.length];
  const codeHref = world.href ?? (world.folder ? `${REPO}/tree/main/${world.folder}` : REPO);

  return (
    <div className="min-h-screen bg-white font-['Noto_Sans',sans-serif] text-[17px] leading-[1.6] text-[#363636]">
      <div className="mx-auto max-w-[1440px] px-5 pb-20 pt-8 md:pt-12">
        <header className="mb-8 border-b border-[#eeeeee] pb-8">
          <Link
            to="/"
            className="font-['Google_Sans','Noto_Sans',sans-serif] text-[28px] leading-[1.15] text-[#222] hover:text-[#111] md:text-[36px]"
          >
            Whimsical Bench
          </Link>
          <p className="mt-3 max-w-[760px] text-[16px] leading-[1.55] text-[#444]">
            Whimsical Bench is a set of {worlds.length} small environments that test whether an AI model can look at a picture, a video or
            a sound and decide what to do. The model sends back its answer or its moves, with no tools, and the environment tells it if it
            won. Each page shows one environment: what the AI sees, its objective, and how each model did.
          </p>
        </header>

        <div className="mb-8 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <Link to={`/env/${prevWorld.id}`} className={step}>
              ← Previous
            </Link>
            <span className="text-[14px] tabular-nums text-[#666]">
              {index + 1} of {worlds.length}
            </span>
            <Link to={`/env/${nextWorld.id}`} className="inline-flex items-center gap-1.5 rounded-full border border-[#363636] bg-[#363636] px-4 py-1.5 text-[15px] text-white hover:bg-[#222]">
              Next →
            </Link>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            {world.id === 'cottagebowl3d' && (
              <Link to={`/env/${world.id}/replay`} className={step}>
                Step through every request
              </Link>
            )}
            <a href={codeHref} target="_blank" rel="noopener noreferrer" className={step}>
              {world.href ? 'Source' : 'View code'}
            </a>
          </div>
        </div>

        <header className="mb-10 max-w-[820px]">
          <h1 className="font-['Google_Sans','Noto_Sans',sans-serif] text-[32px] font-medium leading-[1.15] text-[#111] md:text-[42px]">
            {world.name}
          </h1>
          {spec && (
            <p className="mt-3 text-[14px] leading-[1.5] text-[#666]">
              <span className="mr-2 rounded-full bg-[#ffedd5] px-2.5 py-0.5 font-semibold text-[#9a3412]">
                {kinds[spec.kind].label}
              </span>
              {kinds[spec.kind].note}
            </p>
          )}
          <p className="mt-3 text-[18px] leading-[1.55] text-[#333]">{world.text}</p>
        </header>

        {spec && <SpecPanel spec={spec} />}

        <div className="mb-4 max-w-[820px]">
          <h2 className={specTitle}>Results</h2>
          <p className="text-[15px] leading-[1.55] text-[#333]">{world.result}</p>
        </div>

        {!hasPerModelVideos && !input?.video && (
          <div className="mb-8 max-w-[720px] overflow-hidden rounded-[22px] border border-[#ececec] bg-white shadow-sm">
            {world.video ? (
              <ModelVideo src={fallbackSource(world)} label={`${world.name} replay`} className="block w-full" />
            ) : (
              <img src={fallbackSource(world)} alt={`${world.name} replay`} className="block w-full" />
            )}
          </div>
        )}

        {input?.real && (
          <div className="mb-8 flex max-w-[820px] flex-col gap-4 sm:flex-row sm:items-start">
            <div
              className="relative w-full shrink-0 overflow-hidden rounded-[14px] bg-[#111] sm:w-[260px]"
              style={{ aspectRatio: input.real.aspect }}
            >
              <ModelVideo src={input.real.video} label={`Real footage behind ${world.name}`} aspect={input.real.aspect} />
            </div>
            <div>
              <h2 className={specTitle}>Real footage</h2>
              <p className="text-[15px] leading-[1.55] text-[#333]">{input.real.text}</p>
              <a
                href={input.real.href}
                target="_blank"
                rel="noopener noreferrer"
                className="mt-2 inline-block text-[14px] font-medium text-[#c2410c] hover:underline"
              >
                Video by {input.real.by}
              </a>
            </div>
          </div>
        )}

        {rounds && (
          <div className="mb-3 flex flex-wrap gap-2">
            {rounds.map((each, number) => {
              const right = models.filter((m) => each.answers?.[m.slug]?.won).length;
              const asked = models.filter((m) => each.answers?.[m.slug]).length;
              return (
                <button
                  key={each.name}
                  type="button"
                  onClick={() => setRound(number)}
                  aria-pressed={number === round}
                  className={`rounded-full border px-3 py-1 text-[13px] ${
                    number === round
                      ? 'border-[#363636] bg-[#363636] text-white'
                      : 'border-[#e5e5e5] text-[#363636] hover:border-[#bbb]'
                  }`}
                >
                  {each.name}
                  <span className={number === round ? 'ml-1.5 text-[#bbb]' : 'ml-1.5 text-[#888]'}>
                    {right}/{asked}
                  </span>
                </button>
              );
            })}
          </div>
        )}

        <div
          className={`grid grid-cols-1 overflow-hidden rounded-[14px] bg-[#0a0b12] sm:grid-cols-2 ${
            input ? 'lg:grid-cols-4' : 'lg:grid-cols-3'
          }`}
        >
          {input && (
            <div className="flex min-w-0 flex-col border-b border-[#1c1e28] lg:border-b-0">
              <h2 className={columnTitle}>Input: what the AI sees</h2>
              <InputPanel input={input} name={world.name} aspect={aspect} />
            </div>
          )}
          {models.map((model) => {
            const run = runs[model.slug];
            const video = input?.outputs?.[model.slug] ?? run?.video;
            const answer = input?.answers?.[model.slug];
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
                    {run?.won !== undefined && (
                      <div
                        aria-hidden="true"
                        className={`pointer-events-none absolute inset-0 border-[4px] ${
                          run.won ? 'border-[#8bdb91]' : 'border-[#e4746f]'
                        }`}
                      />
                    )}
                  </div>
                ) : answer ? (
                  <div
                    className={`flex w-full flex-col justify-center gap-2 border-[4px] bg-[#14151d] p-4 ${
                      answer.won ? 'border-[#8bdb91]' : 'border-[#e4746f]'
                    }`}
                    style={{ aspectRatio: aspect }}
                  >
                    <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#6f7380]">Answered</p>
                    <p className="break-words text-[15px] leading-[1.45] text-white">{answer.text}</p>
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
                  {!video && answer && (
                    <p className={answer.won ? 'text-[#8bdb91]' : 'text-[#e4746f]'}>
                      this clip: {answer.won ? 'right' : 'wrong'} ({answer.reason})
                    </p>
                  )}
                  {video && run?.won !== undefined && (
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

        <SavedCalls key={world.id} envId={world.id} />

        <nav className="mt-14 flex items-center justify-between border-t border-[#eeeeee] pt-6 text-[15px]">
          <Link to={`/env/${prevWorld.id}`} className="text-[#555] hover:text-[#111]">
            ← {prevWorld.name}
          </Link>
          <Link to={`/env/${nextWorld.id}`} className="text-[#555] hover:text-[#111]">
            Next: {nextWorld.name} →
          </Link>
        </nav>
      </div>
    </div>
  );
};

export default RlEnv;
