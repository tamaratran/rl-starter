import { type ReactNode, useEffect, useRef, useState } from 'react';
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

const icons = {
  sees: 'M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12Zm10 3a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z',
  does: 'M5 3l14 8-6 2-2 6L5 3Z',
  turns: 'M4 12a8 8 0 0 1 14-5.3M20 4v4h-4M20 12a8 8 0 0 1-14 5.3M4 20v-4h4',
};

const Tile = ({ icon, title, children }: { icon: keyof typeof icons; title: string; children: ReactNode }) => (
  <div className="rounded-[22px] bg-[#f6f6f7] px-5 py-4">
    <div className="mb-3 flex items-center gap-2.5">
      <span className="flex h-9 w-9 items-center justify-center rounded-full bg-white">
        <svg viewBox="0 0 24 24" className="h-[18px] w-[18px]" fill="none" stroke="#ff5a36" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d={icons[icon]} />
        </svg>
      </span>
      <h2 className="font-['Google_Sans','Noto_Sans',sans-serif] text-[17px] font-medium text-[#222]">{title}</h2>
    </div>
    {children}
  </div>
);

const SpecPanel = ({ spec }: { spec: EnvSpec }) => (
  <section className="mb-10 grid grid-cols-1 gap-4 text-[14px] leading-[1.45] text-[#444] sm:grid-cols-3">
    <Tile icon="sees" title="Sees">
      <ul className="space-y-1.5">
        {spec.given.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </Tile>
    <Tile icon="does" title="Does">
      <ul className="flex flex-wrap gap-1.5">
        {spec.actions.map((action) => (
          <li
            key={action.name}
            title={action.detail}
            className="rounded-full bg-white px-3 py-1 font-mono text-[13px] text-[#111]"
          >
            {action.name}
          </li>
        ))}
      </ul>
      {spec.actions.length === 1 && <p className="mt-2 text-[13px] text-[#777]">{spec.actions[0].detail}</p>}
    </Tile>
    <Tile icon="turns" title="Turns">
      <p>{spec.turns}</p>
    </Tile>
    {spec.accepted && (
      <div className="sm:col-span-3">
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
        One attempt, call by call
      </h2>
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
          <div className="flex items-center gap-2 overflow-x-auto border-b border-[#f1f1f1] px-4 py-3" role="tablist" aria-label="Calls">
            {run.calls.map((each, i) => (
              <button
                key={i}
                role="tab"
                aria-selected={i === step}
                aria-label={`Call ${i + 1} of ${run.calls.length}`}
                onClick={() => setStep(i)}
                className={`relative h-[46px] w-[64px] shrink-0 overflow-hidden rounded-[8px] border-2 bg-[#f1f1f3] text-[13px] tabular-nums text-[#555] ${
                  i === step ? 'border-[#ff5a36]' : 'border-transparent opacity-60 hover:opacity-100'
                }`}
              >
                {each.pictures[0] ? (
                  <img src={`/rl/calls/pictures/${each.pictures[0]}`} alt="" loading="lazy" className="h-full w-full object-cover" />
                ) : (
                  i + 1
                )}
              </button>
            ))}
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
                  className={`max-h-[180px] overflow-auto leading-[1.55] text-[#333] ${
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
        className={`h-full w-full overflow-hidden rounded-[6px] bg-[#fafafa] px-5 py-4 text-left text-[#555] ${
          DRAWN.test(input.prompt) ? 'whitespace-pre font-mono text-[11px] leading-[1.25]' : 'whitespace-pre-wrap text-[15px]'
        }`}
      >
        {input.prompt}
      </p>
    );
  }

  return (
    <div
      className="relative h-full max-w-full overflow-hidden rounded-[6px]"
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

const arrow = 'rounded-full bg-[#363636] px-5 py-2 text-[15px] text-white hover:bg-[#222]';
const display = "font-['Google_Sans','Noto_Sans',sans-serif]";
const card = 'flex min-w-0 flex-col rounded-[22px] border bg-white px-5 py-4 shadow-[0_1px_2px_rgba(0,0,0,0.04)]';
const step =
  'inline-flex items-center gap-1.5 rounded-full border border-[#e5e5e5] px-4 py-1.5 text-[15px] text-[#363636] hover:border-[#bbb] hover:text-[#111]';
const answerText = (text: string) =>
  `mt-1 max-h-[150px] overflow-auto break-words font-['Google_Sans','Noto_Sans',sans-serif] leading-[1.3] text-[#111] ${
    text.includes('\n')
      ? 'whitespace-pre font-mono text-[11px]'
      : text.length > 40
        ? 'text-[15px]'
        : 'text-[24px]'
  }`;
const cardTitle = 'text-[14px] text-[#666]';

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
    const icons = [...document.querySelectorAll<HTMLLinkElement>('link[rel="icon"]')].map((link) => [link, link.href] as const);
    icons.forEach(([link]) => (link.href = '/rl/favicon.svg'));
    return () => {
      document.title = previous;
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
  const prevWorld = worlds[(index + worlds.length - 1) % worlds.length];
  const nextWorld = worlds[(index + 1) % worlds.length];
  const codeHref = world.href ?? (world.folder ? `${REPO}/tree/main/${world.folder}` : REPO);
  const correct = input?.correct;

  return (
    <div className="min-h-screen bg-white font-['Noto_Sans',sans-serif] text-[17px] leading-[1.6] text-[#363636]">
      <header className="flex flex-wrap items-baseline justify-center gap-x-4 gap-y-1 px-5 pb-2 pt-6 text-center">
        <Link to="/" className={`${display} text-[22px] font-medium text-[#222]`}>
          Whimsical Bench
        </Link>
        <p className="text-[14px] text-[#777]">
          {worlds.length} small worlds that test whether an AI can look, listen and act, with no tools.
        </p>
      </header>

      <div className="mx-auto max-w-[1160px] px-5 pb-10 pt-6 text-center">
        <p className="text-[14px] text-[#ff5a36]">
          {spec ? kinds[spec.kind].label : input ? 'What the AI sees' : 'Replay'} · {index + 1} / {worlds.length}
        </p>
        <h1 className={`${display} mt-1 text-[32px] font-medium leading-[1.15] text-[#222] md:text-[46px]`}>{world.name}</h1>
        <p className="mx-auto mt-3 max-w-[640px] text-[17px] leading-[1.5] text-[#555]">{spec?.objective ?? world.text}</p>
        <div className="mt-5 flex justify-center gap-2.5">
          <Link to={`/env/${prevWorld.id}`} aria-label={`Previous: ${prevWorld.name}`} className={arrow}>
            ← Previous
          </Link>
          <Link to={`/env/${nextWorld.id}`} aria-label={`Next: ${nextWorld.name}`} className={arrow}>
            Next →
          </Link>
        </div>
        <div className="mt-7 flex h-[26vh] min-h-[170px] items-center justify-center sm:h-[46vh] sm:min-h-[300px]">
          {input ? (
            <Stage input={input} name={world.name} aspect={aspect} />
          ) : world.video ? (
            <ModelVideo src={fallbackSource(world)} label={`${world.name} replay`} controls={false} className="h-full max-w-full rounded-[6px] object-contain" />
          ) : (
            <img src={fallbackSource(world)} alt={`${world.name} replay`} className="h-full max-w-full rounded-[6px] object-contain" />
          )}
        </div>
      </div>

      <div className="bg-[#fafafa] px-5 py-10">
        <div className="mx-auto max-w-[1160px]">
        {rounds && (
          <div className="mb-5 flex flex-wrap justify-center gap-2">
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
                      ? 'border-[#363636] bg-[#363636] text-white'
                      : 'border-[#e5e5e5] bg-white text-[#363636] hover:border-[#bbb]'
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

        <div className={`grid grid-cols-1 gap-3.5 sm:grid-cols-2 ${correct ? 'lg:grid-cols-4' : 'lg:grid-cols-3'}`}>
          {correct && (
            <div className={`${card} border-[#bfe6c6]`}>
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
                className={`${card} border-[#ececec]`}
              >
                <div className="flex items-baseline justify-between gap-3">
                  <h2 className={cardTitle}>
                    {name}
                    {other && <span className="ml-2 text-[13px] text-[#999]">{other.note}</span>}
                  </h2>
                  {won !== undefined && (
                    <span className={`shrink-0 text-[13px] font-medium ${won ? 'text-[#2fae45]' : 'text-[#d9463f]'}`}>
                      {won ? 'passed' : 'failed'}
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
                    className="relative mx-auto my-3 overflow-hidden rounded-[12px] bg-[#111]"
                    style={{ aspectRatio: aspect, width: `min(100%, ${Math.round(380 * aspect)}px)` }}
                  >
                    <ModelVideo src={video} label={`${name} attempting ${world.name}`} aspect={aspect} />
                  </div>
                ) : pct === null ? (
                  <p className="mt-1 font-['Google_Sans','Noto_Sans',sans-serif] text-[24px] text-[#bbb]">not run yet</p>
                ) : (
                  <p className="mt-1 font-['Google_Sans','Noto_Sans',sans-serif] text-[24px] text-[#bbb]">no saved answer</p>
                )}
                {!answer && video && run?.won !== undefined && (
                  <p className="text-[13px] text-[#777]">Shown run{run.variant ? `: ${run.variant}` : ''}</p>
                )}
                {pct !== null && (
                  <div className="mt-auto flex items-center gap-2.5 border-t border-[#f0f0f0] pt-3 text-[13px] tabular-nums">
                    <span className={`${display} text-[18px] text-[#222]`}>{pct}%</span>
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#f1f1f3]">
                      <div className="h-full rounded-full bg-[#2fae45]" style={{ width: `${pct}%` }} />
                    </div>
                    {run?.wins !== undefined && run?.attempts !== undefined && (
                      <span className="text-[#888]">
                        {run.wins} of {run.attempts}
                      </span>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
        </div>
      </div>

      <div className="mx-auto max-w-[1160px] px-5 pb-16 pt-8">
        <div>
          <div>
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

            {input?.note && !!envCalls[world.id]?.length && (
              <p className="max-w-[1100px] text-[13px] leading-[1.5] text-[#c2410c]">{input.note}</p>
            )}

            {input && !envCalls[world.id]?.length && (
              <div className="max-w-[1100px]">
                <h2 className={specTitle}>Prompt</h2>
                {input.note && <p className="mb-2 text-[13px] leading-[1.5] text-[#c2410c]">{input.note}</p>}
                <p
                  className={`max-h-[200px] overflow-auto rounded-[14px] bg-[#f6f6f7] px-4 py-3 leading-[1.55] text-[#333] ${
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
            <div className="mt-10 flex flex-wrap items-center justify-center gap-3">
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
        </div>
      </div>
    </div>
  );
};

export default RlEnv;
