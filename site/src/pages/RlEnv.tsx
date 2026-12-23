import { useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { REPO, envRuns, fallbackSource, models, variants, worlds } from '../data/worlds';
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
  rounds?: (Pick<EnvInput, 'prompt' | 'total' | 'video' | 'aspect' | 'answers' | 'correct'> & { name: string })[];
  // The answer the grader accepts for the round shown, written by `scripts/correct.py`.
  correct?: { label: string; text: string };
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
  rebuilt?: boolean;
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
      <h2 className="font-['Inter',sans-serif] text-[24px] font-medium text-[#111]">
        Every call of one attempt
      </h2>
      <p className="mt-1 max-w-[820px] text-[15px] text-[#666]">
        The pictures and text sent to the model on each call of one saved attempt, and what it sent back.
      </p>
      {run?.rebuilt && (
        <p className="mt-1 max-w-[820px] text-[15px] text-[#666]">
          This run saved the model's notes and actions, not the requests. The pictures and text here are drawn again by
          replaying those actions, and the replay ends on the saved score.
        </p>
      )}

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
  controls = true,
}: {
  src: string;
  label: string;
  className?: string;
  aspect?: number;
  controls?: boolean;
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
      controls={controls}
      loop
      muted
      playsInline
      preload="metadata"
      onLoadedMetadata={(e) => setOwn(e.currentTarget.videoWidth / e.currentTarget.videoHeight)}
      className={className ?? fitClass(own, aspect ?? 16 / 9)}
    />
  );
};

// What the model is shown, filling the stage: its clip, its pictures in turn, or its text.
const Stage = ({ input, name, aspect }: { input: EnvInput; name: string; aspect: number }) => {
  const [frame, setFrame] = useState(0);
  const [held, setHeld] = useState(false);
  const count = input.images.length;

  useEffect(() => setFrame(0), [input]);

  useEffect(() => {
    if (count < 2 || held) return;
    const timer = window.setInterval(() => setFrame((f) => (f + 1) % count), 700);
    return () => window.clearInterval(timer);
  }, [input, count, held]);

  if (!input.video && count === 0) {
    return (
      <p
        className={`h-full w-full overflow-hidden px-2 text-[#555] ${
          DRAWN.test(input.prompt) ? 'whitespace-pre font-mono text-[11px] leading-[1.25]' : 'whitespace-pre-wrap text-[15px]'
        }`}
      >
        {input.prompt}
      </p>
    );
  }

  return (
    <div
      className="relative h-full max-w-full overflow-hidden rounded-[18px]"
      style={{ aspectRatio: aspect }}
      onMouseEnter={() => setHeld(true)}
      onMouseLeave={() => setHeld(false)}
    >
      {input.video ? (
        <ModelVideo
          src={input.video}
          label={`What the model is shown in ${name}`}
          controls={false}
          className="absolute inset-0 h-full w-full object-contain"
        />
      ) : (
        <>
          <img
            src={input.images[Math.min(frame, count - 1)]}
            alt={`What the model is shown in ${name}`}
            className="absolute inset-0 h-full w-full object-contain"
          />
          {input.total > 1 && (
            <span className="pointer-events-none absolute right-2 top-2 rounded-full bg-black/70 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-white">
              {count < input.total ? `${count} of ${input.total} pictures` : `${frame + 1} / ${count}`}
            </span>
          )}
        </>
      )}
    </div>
  );
};

const arrow =
  'rounded-full bg-[#f5f5f7] px-4 py-2 text-[14px] text-[#111] hover:bg-[#e8e8ed]';
const step =
  'inline-flex items-center gap-1.5 rounded-full border border-[#e5e5e5] px-4 py-1.5 text-[15px] text-[#363636] hover:border-[#bbb] hover:text-[#111]';
const answerText = (text: string) =>
  `mt-1 max-h-[150px] overflow-auto break-words font-['Inter',sans-serif] leading-[1.3] text-[#111] ${
    text.includes('\n')
      ? 'whitespace-pre font-mono text-[11px]'
      : text.length > 40
        ? 'text-[15px]'
        : 'text-[24px]'
  }`;
const cardTitle = 'text-[15px] font-bold text-[#111]';
const card = 'relative flex min-w-0 flex-col rounded-[22px] px-5 py-5';
const pill = 'shrink-0 rounded-full px-2.5 py-1 text-[11px] font-bold uppercase tracking-[0.06em]';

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
    fonts.href = 'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap';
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
      <div className="flex min-h-screen flex-col items-center justify-center bg-white px-5 font-['Inter',sans-serif] text-[#363636]">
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
  const prevWorld = worlds[(index + worlds.length - 1) % worlds.length];
  const nextWorld = worlds[(index + 1) % worlds.length];
  const codeHref = world.href ?? (world.folder ? `${REPO}/tree/main/${world.folder}` : REPO);
  const correct = input?.correct;

  return (
    <div className="min-h-screen bg-white font-['Inter',sans-serif] text-[17px] leading-[1.6] text-[#1d1d1f]">
      <header className="mx-auto flex max-w-[1440px] flex-wrap items-baseline gap-x-5 gap-y-1 px-5 py-5 sm:px-10">
        <Link to="/" className="text-[22px] font-extrabold tracking-[-0.02em] text-[#111]">
          Whimsical Bench
        </Link>
        <p className="text-[14px] text-[#86868b]">
          {worlds.length} small worlds that test whether an AI can look, listen and act, with no tools.
        </p>
        <p className="ml-auto text-[13px] tabular-nums text-[#86868b]">
          {index + 1} / {worlds.length}
        </p>
      </header>

      <div className="mx-auto max-w-[1440px] px-5 sm:px-10">
        <div className="flex h-[34vh] min-h-[220px] items-center sm:h-[48vh] sm:min-h-[280px] justify-center overflow-hidden rounded-[28px] bg-[#f5f5f7] p-4 sm:p-7">
          <div className="flex h-full max-w-full items-center justify-center overflow-hidden rounded-[18px]">
            {input ? (
              <Stage input={input} name={world.name} aspect={aspect} />
            ) : world.video ? (
              <ModelVideo src={fallbackSource(world)} label={`${world.name} replay`} controls={false} className="h-full max-w-full object-contain" />
            ) : (
              <img src={fallbackSource(world)} alt={`${world.name} replay`} className="h-full max-w-full object-contain" />
            )}
          </div>
        </div>
        <p className="mt-8 text-[15px] font-bold text-[#0071e3]">
          {spec ? kinds[spec.kind].label : input ? 'What the AI sees' : 'Replay'}
        </p>
        <h1 className="mt-2 text-[44px] font-extrabold leading-[1.02] tracking-[-0.04em] text-[#111] sm:text-[76px]">
          {world.name}
        </h1>
        <p className="mt-4 max-w-[820px] text-[18px] leading-[1.5] text-[#6e6e73] sm:text-[19px]">
          {spec?.objective ?? world.text}
        </p>
        <div className="mt-6 flex gap-2.5">
          <Link to={`/env/${prevWorld.id}`} aria-label={`Previous: ${prevWorld.name}`} className={arrow}>
            ← Previous
          </Link>
          <Link to={`/env/${nextWorld.id}`} aria-label={`Next: ${nextWorld.name}`} className={arrow}>
            Next →
          </Link>
        </div>
      </div>

      <div className="mx-auto max-w-[1440px] px-5 pb-16 pt-12 sm:px-10">
        {rounds && (
          <div className="mb-4 flex flex-wrap gap-2">
            {rounds.map((each, number) => {
              const given = Object.values(each.answers ?? {});
              const right = given.filter((answer) => answer.won).length;
              const asked = given.length;
              return (
                <button
                  key={each.name}
                  type="button"
                  onClick={() => setRound(number)}
                  aria-pressed={number === round}
                  className={`rounded-full border px-3 py-1 text-[13px] ${
                    number === round
                      ? 'border-[#111] bg-[#111] text-white'
                      : 'border-transparent bg-[#f5f5f7] text-[#111] hover:bg-[#e8e8ed]'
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

        <div className={`grid grid-cols-1 gap-4 sm:grid-cols-2 ${correct ? 'lg:grid-cols-4' : 'lg:grid-cols-3'}`}>
          {correct && (
            <div className={`${card} bg-[#e8f5ea]`}>
              <h2 className={cardTitle}>{correct.label}</h2>
              <p className={answerText(correct.text)}>
                {correct.text}
              </p>
            </div>
          )}
          {models.map((model) => {
            const other = runs[model.slug]
              ? undefined
              : variants.find((each) => each.of === model.slug && runs[each.slug]);
            const slug = other?.slug ?? model.slug;
            const name = other?.name ?? model.name;
            const run = runs[slug];
            const video = input?.outputs?.[slug] ?? run?.video;
            const answer = input?.answers?.[slug];
            const won = answer?.won ?? (video ? run?.won : undefined);
            const score = run?.score;
            const pct = score !== undefined ? Math.round(score * 100) : null;

            return (
              <div
                key={model.slug}
                className={`${card} bg-[#f5f5f7]`}
              >
                <div className="flex items-start justify-between gap-3">
                  <h2 className={cardTitle}>
                    {name}
                    {other && <span className="ml-2 text-[13px] font-normal text-[#86868b]">{other.note}</span>}
                  </h2>
                  {won !== undefined && (
                    <span className={`${pill} ${won ? 'bg-[#d9f2df] text-[#1d8a3a]' : 'bg-[#fde3e5] text-[#d70015]'}`}>
                      {won ? 'Passed' : 'Failed'}
                    </span>
                  )}
                </div>
                {answer ? (
                  <p
                    title={answer.reason}
                    className={answerText(answer.text)}
                  >
                    {answer.text}
                  </p>
                ) : video ? (
                  <div
                    className="relative mx-auto my-3 overflow-hidden rounded-[14px] bg-[#111]"
                    style={{ aspectRatio: aspect, width: `min(100%, ${Math.round(380 * aspect)}px)` }}
                  >
                    <ModelVideo src={video} label={`${name} attempting ${world.name}`} aspect={aspect} />
                  </div>
                ) : pct === null ? (
                  <p className="mt-1 font-['Inter',sans-serif] text-[22px] text-[#b0b0b5]">not run yet</p>
                ) : (
                  <p className="mt-1 font-['Inter',sans-serif] text-[22px] text-[#b0b0b5]">no saved answer</p>
                )}
                {!answer && video && run?.won !== undefined && (
                  <p className="text-[13px] text-[#86868b]">
                    Shown run{run.variant ? `: ${run.variant}` : ''}
                  </p>
                )}
                {pct !== null && (
                  <div className="mt-auto flex items-center gap-3 pt-4 text-[13px] tabular-nums">
                    <b className="text-[32px] font-extrabold leading-none tracking-[-0.03em] text-[#111]">{pct}%</b>
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#e3e3e6]">
                      <div className="h-full rounded-full bg-[#111]" style={{ width: `${pct}%` }} />
                    </div>
                    {run?.wins !== undefined && run?.attempts !== undefined && (
                      <span className="text-[#86868b]">
                        {run.wins} of {run.attempts}
                      </span>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        <details className="mt-10">
          <summary className="cursor-pointer text-[15px] text-[#555] hover:text-[#111]">
            Details: the full prompt, the actions, every call
          </summary>
          <div className="mt-6">
            <div className="mb-6 flex flex-wrap items-center gap-3">
              {world.id === 'cottagebowl3d' && (
                <Link to={`/env/${world.id}/replay`} className={step}>
                  Step through every request
                </Link>
              )}
              <a href={codeHref} target="_blank" rel="noopener noreferrer" className={step}>
                {world.href ? 'Source' : 'View code'}
              </a>
            </div>
            <div className="mb-8 max-w-[820px]">
              {spec && (
                <p className="text-[14px] leading-[1.5] text-[#666]">
                  <span className="mr-2 rounded-full bg-[#ffedd5] px-2.5 py-0.5 font-semibold text-[#9a3412]">
                    {kinds[spec.kind].label}
                  </span>
                  {kinds[spec.kind].note}
                </p>
              )}
              <p className="mt-3 text-[16px] leading-[1.55] text-[#333]">{world.text}</p>
              <h2 className={`${specTitle} mt-5`}>Results</h2>
              <p className="text-[15px] leading-[1.55] text-[#333]">{world.result}</p>
            </div>

            {spec && <SpecPanel spec={spec} />}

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

            {input && (
              <div className="max-w-[1100px]">
                <h2 className={specTitle}>Text sent with it</h2>
                {input.note && <p className="mb-2 text-[13px] leading-[1.5] text-[#c2410c]">{input.note}</p>}
                <p
                  className={`max-h-[420px] overflow-auto leading-[1.55] text-[#333] ${
                    DRAWN.test(input.prompt)
                      ? 'whitespace-pre font-mono text-[12px]'
                      : 'whitespace-pre-wrap break-words text-[14px]'
                  }`}
                >
                  {input.prompt}
                </p>
              </div>
            )}

            <SavedCalls key={world.id} envId={world.id} />
          </div>
        </details>
      </div>
    </div>
  );
};

export default RlEnv;
