import { useEffect, useRef, useState, lazy, Suspense } from 'react';
import { Link, Navigate, useLocation, useParams } from 'react-router-dom';
import { REPO, envRuns, fallbackSource, models, variants, worldForRoute, worldPath, worlds } from '../data/worlds';
import envInputsData from '../data/envInputs.json';
import envSpecsData from '../data/envSpecs.json';
import envCallsData from '../data/envCalls.json';
import envAroundData from '../data/envAround.json';
import Around, { type AroundData } from '../components/Around';
import GeoguesserGallery from '../components/GeoguesserGallery';
import PuzzlePage from '../components/PuzzlePage';
import { resultColor } from '../components/resultColors';
import Verdict from '../components/Verdict';

const Walk = lazy(() => import('../components/Walk'));

const envAround = envAroundData as Record<string, AroundData>;

// Worlds rebuilt for the page as one 3D scene, from the solids the environment's renderer draws.
const WALKS: Record<string, { src: string; title: string; note: string }> = {
  hotelquake: {
    src: '/rl/scenes/hotelquake.json',
    title: 'Walk around the room',
    note: "The lamp and pictures swing when the room shakes.",
  },
  cameraman: {
    src: '/rl/scenes/cameraman.json',
    title: 'Walk around the office',
    note: "The six dancers wear outfits from the reference video. Footwork and depth are approximate.",
  },
  mirror: {
    src: '/rl/scenes/mirror.json',
    title: 'Turn the cube',
    note: "Drag to inspect the scrambled cube.",
  },
  spacewalk3d: {
    src: '/rl/scenes/spacewalk3d.json',
    title: 'Fly round the station',
    note: "The faulty panel is amber and the airlock is green.",
  },
  labyrinth: {
    src: '/rl/scenes/labyrinth.json',
    title: 'Go round the board',
    note: "The marble follows the 13 tilts in the Answer clip.",
  },
  dockyard3d: {
    src: '/rl/scenes/dockyard3d.json',
    title: 'Go round the truck',
    note: "The truck backs into the bay and pulls forward.",
  },
  concert3d: {
    src: '/rl/scenes/concert3d.json',
    title: 'Walk through the hall',
    note: "Each bump costs 1.5 seconds. Fans move aside when there’s room.",
  },
  cottagebowl3d: {
    src: '/rl/scenes/cottagebowl3d.json',
    title: 'Walk around the kitchen',
    note: "The cook can stand in nine positions and turn in quarter turns.",
  },
};

const World = ({ id, name }: { id: string; name: string }) => {
  const walk = WALKS[id];
  const [drawn, setDrawn] = useState(true);
  if (!walk) return <Around data={envAround[id]} name={name} />;
  if (!drawn) {
    return (
      <div className="mb-10 aspect-video overflow-hidden rounded-[14px] bg-[#111]">
        <Stage input={envInputs[id]} name={name} aspect={16 / 9} />
      </div>
    );
  }
  return (
    <div className="mb-10">
      <h2 className="mb-2.5 text-[21px] font-medium tracking-[-0.02em] text-[#282828]">{walk.title}</h2>
      <Suspense fallback={<div className="w-full rounded-[14px] bg-[#111]" style={{ aspectRatio: 16 / 9 }} />}>
        <Walk src={walk.src} name={name} note={walk.note} onFail={() => setDrawn(false)} />
      </Suspense>
    </div>
  );
};

interface EnvInput {
  note?: string;
  // Real footage behind the task, shown at the top: its own clip, else the round's input clip.
  real?: { video?: string; aspect?: number; by?: string; href?: string; text: string };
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
  // The answer the grader accepts for the round shown (`scripts/correct.py`), or where the
  // result is a run, a clip of one that wins (`scripts/winning.py`). The panel is titled "Answer";
  // `score` is what the grader gives it when that is not full marks.
  correct?: { label: string; text?: string; video?: string; score?: number };
}

const envInputs = envInputsData as Record<string, EnvInput>;

interface EnvSpec {
  category: 'interactive' | 'predictive' | 'digital';
  agent?: boolean;
  objective: string;
}

const envSpecs = envSpecsData as Record<string, EnvSpec>;

const specTitle = 'mb-2 text-[12px] font-semibold uppercase tracking-[0.08em] text-[#888]';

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
const tab = 'border-b-2 border-transparent py-1 text-sm text-[#666] hover:text-black aria-pressed:border-current aria-pressed:text-black';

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
  // The saved grade applies to the whole attempt, not to individual steps.
  const singleAnswer = run?.calls.length === 1;
  const replyColors = singleAnswer ? resultColor(run.score === 1) : 'text-[#222]';

  return (
    <section className="mt-12">
      <h2 className="font-['Google_Sans','Noto_Sans',sans-serif] text-[24px] font-medium text-[#111]">
        {envId === 'alarm' ? 'Earlier screen-only attempt, call by call' : 'One attempt, call by call'}
      </h2>
      {envId === 'alarm' && (
        <p className="mt-1 text-[15px] text-[#666]">
          These runs used the hub screen. The scores above come from separate VM runs.
        </p>
      )}
      {run?.rebuilt && (
        <p className="mt-1 max-w-[820px] text-[15px] text-[#666]">
          This run saved the model's notes and actions, not the requests. The pictures and text here are drawn again by
          replaying those actions, and the replay ends on the saved score.
        </p>
      )}

      <div className="mt-5 flex flex-wrap items-center gap-x-5 gap-y-2">
        {available.map((m) => (
          <button key={m.slug} onClick={() => setSlug(m.slug)} aria-pressed={m.slug === slug} className={tab}>
            {m.name}
          </button>
        ))}
        {run && (
          <Verdict
            passed={run.score === 1}
            label={run.score === 1 ? 'Full credit' : 'Below full credit'}
            className="ml-auto text-sm tabular-nums"
          >
            {run.variant ? `${run.variant}, ` : ''}score {Math.round(run.score * 100)}%
            {run.reason ? `: ${run.reason}` : ''}
          </Verdict>
        )}
      </div>

      {run && call && (
        <div className="mt-4 overflow-hidden border-y border-[#ddd]">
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
            <div className="min-w-0 space-y-4 p-4">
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
                <pre className={`max-h-[300px] overflow-auto whitespace-pre-wrap break-words border-l-2 border-current pl-3 text-[12.5px] leading-[1.5] ${replyColors}`}>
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

const RealFootage = ({ input, name }: { input: EnvInput; name: string }) => {
  const { real } = input;
  const footage = real?.video ?? input.video;
  if (!real || !footage) return null;
  const shape = real.aspect ?? input.aspect ?? 16 / 9;
  return (
    <div className="mb-10 flex flex-col items-center">
      <div
        className="relative w-full overflow-hidden rounded-[14px] bg-[#111]"
        style={{ aspectRatio: shape, maxWidth: shape < 1 ? 300 : shape < 1.2 ? 460 : undefined }}
      >
        <ModelVideo key={footage} src={footage} label={`Real footage in ${name}`} className="absolute inset-0 h-full w-full object-contain" />
      </div>
      {real.by && real.href && (
        <a href={real.href} target="_blank" rel="noopener noreferrer" className="mt-2 text-[12px] font-medium text-[#c2410c] hover:underline">
          Footage: {real.by}
        </a>
      )}
    </div>
  );
};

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
        className={`h-full w-full overflow-hidden bg-[#fafafa] px-3 py-2 text-left text-[#555] ${
          DRAWN.test(input.prompt) ? 'whitespace-pre font-mono text-[8px] leading-[1.25]' : 'whitespace-pre-wrap text-[12px] leading-[1.4]'
        }`}
      >
        {input.prompt}
      </p>
    );
  }

  return (
    <div
      className="relative h-full max-w-full overflow-hidden"
      style={{ aspectRatio: aspect }}
      onMouseEnter={() => setHeld(true)}
      onMouseLeave={() => setHeld(false)}
    >
      {input.video ? (
        <ModelVideo
          src={input.video}
          label={`What the model is shown in ${name}`}
          controls={Boolean(input.real)}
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

const display = "font-['Baskervville',Georgia,serif]";
const panel = 'min-w-0 border-t-2 border-current';
const panelTitle = 'py-2 text-[15px] font-medium';
const textLink = 'py-2 text-[14px] text-[#363636] underline-offset-4 hover:underline';
const answerText = (text: string) =>
  `col-span-full max-h-[160px] overflow-auto break-words leading-[1.4] ${
    text.includes('\n') ? 'whitespace-pre-wrap font-mono text-[13px]' : text.length > 40 ? 'text-[15px]' : 'text-[22px] font-medium'
  }`;

function RoundPicker({ rounds, round, onRound }: {
  rounds: NonNullable<EnvInput['rounds']>;
  round: number;
  onRound: (index: number) => void;
}) {
  const options = rounds.map(({ name, answers }) => {
    const given = Object.values(answers ?? {});
    const right = given.filter(answer => answer.won).length;
    return { name, count: `${right}/${given.length}` };
  });
  return (
    <div className="mb-6">
      <select
        aria-label="Round"
        value={round}
        onChange={event => onRound(Number(event.target.value))}
        className="w-full border-y bg-white py-3 text-base md:hidden"
      >
        {options.map(({ name, count }, index) => (
          <option key={name} value={index}>{name} · {count} correct</option>
        ))}
      </select>
      <div className="hidden flex-wrap justify-center gap-x-5 gap-y-1 md:flex">
        {options.map(({ name, count }, index) => (
          <button key={name} type="button" onClick={() => onRound(index)} aria-pressed={index === round} className={tab}>
            {name}
            <span className="ml-1.5 text-xs tabular-nums text-[#737373]">{count}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

const RlEnv = () => {
  const { id } = useParams<{ id: string }>();
  const { search, hash } = useLocation();
  const world = id === undefined ? worlds[0] : worldForRoute(id);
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

  if (id === world.id && world.slug) {
    return <Navigate to={{ pathname: worldPath(world), search, hash }} replace />;
  }

  const index = worlds.indexOf(world);
  const runs = envRuns[world.id] ?? {};
  // Cameraman grades similarity continuously, so compare the displayed takes.
  const bestTake = world.id === 'cameraman'
    ? Math.max(...models.map(model => runs[model.slug]?.score ?? -Infinity))
    : undefined;
  const whole = envInputs[world.id];
  const rounds = whole?.rounds;
  const input = rounds ? { ...whole, ...rounds[Math.min(round, rounds.length - 1)] } : whole;
  const spec = envSpecs[world.id];
  const aspect = input?.aspect ?? 16 / 9;
  const prevWorld = worlds[(index + worlds.length - 1) % worlds.length];
  const nextWorld = worlds[(index + 1) % worlds.length];
  const codeHref = world.href ?? (world.folder ? `${REPO}/tree/main/${world.folder}` : REPO);
  const correct = input?.correct;
  // Where the best answer the environment allows is below full marks, scores are shown as a share of it.
  const top = correct?.score ?? 1;
  const textResults = correct?.text !== undefined;
  const wide = aspect >= 1.2;
  const videoLayout = wide ? 'lg:grid-cols-6' : correct ? 'lg:grid-cols-5' : 'lg:grid-cols-4';
  const textLayout = wide ? 'md:grid-cols-[1.3fr_1fr]' : 'md:grid-cols-[minmax(0,340px)_1fr] md:max-w-[880px]';

  const layout = textResults ? `gap-x-10 ${textLayout}` : `gap-x-4 sm:grid-cols-2 ${videoLayout}`;
  const sideBySide = wide && !textResults;
  const answerPanel = textResults ? `${panel} grid grid-cols-[1fr_auto] items-baseline gap-x-2` : panel;
  const scoreLine = `text-[13px] tabular-nums text-[#585858] ${textResults ? 'col-start-2 row-start-1' : 'pt-2'}`;

  const results = (
    <div className="mx-auto max-w-[1200px] px-5 pb-6">
      {rounds && (
        <RoundPicker rounds={rounds} round={round} onRound={setRound} />
      )}
      <div className={`grid grid-cols-1 gap-y-6 mx-auto ${layout}`}>
        <div className={`${panel} ${sideBySide ? (correct ? 'lg:col-span-3' : 'lg:col-span-4 lg:col-start-2') : ''}`}>
          <h2 className={panelTitle}>Input</h2>
          <div className="relative flex justify-center overflow-hidden bg-[#fafafa]" style={{ aspectRatio: aspect }}>
            {input ? (
              <Stage input={input} name={world.name} aspect={aspect} />
            ) : world.video ? (
              <ModelVideo src={fallbackSource(world)} label={`${world.name} replay`} controls={false} className="h-full max-w-full object-contain" />
            ) : (
              <img src={fallbackSource(world)} alt={`${world.name} replay`} className="h-full max-w-full object-contain" />
            )}
          </div>
        </div>
        <div className={textResults ? 'min-w-0 space-y-4' : 'contents'}>
          {correct && (
            <div className={`${answerPanel} ${resultColor(true)} ${sideBySide ? 'lg:col-span-3' : ''}`}>
              <h2 className={panelTitle} title={correct.label}>Answer</h2>
              {correct.video ? (
                <div className="relative bg-[#111]" style={{ aspectRatio: aspect }}>
                  <ModelVideo src={correct.video} label={`${correct.label} on ${world.name}`} aspect={aspect} />
                </div>
              ) : (
                <p className={answerText(correct.text ?? '')}>{correct.text}</p>
              )}
              <p className={scoreLine}>
                100%
                {top < 1 && <span className="text-[#888]"> scores are a share of this</span>}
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
            const pct = score !== undefined ? Math.min(100, Math.round((score / top) * 100)) : null;
            const topTake = bestTake !== undefined && score !== undefined ? score === bestTake : undefined;
            const positive = topTake ?? won;
            const rank = topTake === undefined ? undefined : topTake ? 'Top score' : 'Lower score';

            return (
              <div key={model.slug} className={`${answerPanel} ${resultColor(positive)} ${sideBySide ? 'lg:col-span-2' : ''}`}>
                <h2 className={panelTitle}>
                  {name}
                  {other && <span className="ml-2 text-[12px] font-normal">{other.note}</span>}
                  {positive !== undefined && <span className="sr-only"> · {rank ?? (positive ? 'Passed' : 'Failed')}</span>}
                </h2>
                {answer ? (
                  <p title={answer.reason} className={answerText(answer.text)}>
                    {answer.text}
                  </p>
                ) : video ? (
                  <div className="relative bg-[#111]" style={{ aspectRatio: aspect }}>
                    <ModelVideo src={video} label={`${name} attempting ${world.name}`} aspect={aspect} />
                  </div>
                ) : (
                  <p className="col-span-full py-2 text-sm text-[#666]">
                    {pct === null ? 'not run yet' : 'no saved answer'}
                  </p>
                )}
                {pct !== null && (
                  <p className={scoreLine}>
                    {pct}%{textResults && ' overall'}
                    {topTake && <span className="ml-2 font-semibold">Top score</span>}
                    {run?.wins !== undefined && run?.attempts !== undefined && (
                      <span className="text-[#555]">
                        {' · '}
                        {run.wins} of {run.attempts}
                        {spec?.agent && (['alarm', 'hotelquake'].includes(world.id) ? ' with full credit' : ' won')}
                      </span>
                    )}
                    {!answer && video && run?.variant && <span className="text-[#555]"> · {run.variant}</span>}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </div>
      {world.id === 'cameraman' && (
        <p className="mt-3 text-[14px] text-[#666]">
          The replays show each saved camera path with the walkthrough’s dancers. Scores use the original tracked poses.
        </p>
      )}
    </div>
  );
  let preview = null;
  if (world.id === 'geoguesser') {
    preview = <GeoguesserGallery />;
  } else if (spec?.category === 'interactive' && envAround[world.id]) {
    preview = <World key={world.id} id={world.id} name={world.name} />;
  } else if (input?.real) {
    preview = <RealFootage key={world.id} input={input} name={world.name} />;
  }

  const rest = (
    <div className="mx-auto max-w-[1200px] px-5 pt-2">
            {input && (spec?.agent || !envCalls[world.id]?.length) && (
              <div className="max-w-[1100px]">
                <h2 className={specTitle}>Prompt</h2>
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

            {(!spec?.agent || world.id === 'alarm') && (
              <SavedCalls key={`calls-${world.id}`} envId={world.id} />
            )}
    </div>
  );

  return (
    <div className="min-h-screen bg-white font-['Noto_Sans',sans-serif] text-[17px] leading-[1.6] text-[#363636]">
      <header className="mx-auto max-w-[1200px] px-5">
        <div className="flex items-center justify-between gap-3 border-b border-[#252520] py-3">
          <Link to="/" className={`${display} text-[18px] tracking-tight text-[#181815] sm:text-[24px]`}>
            <em>Whimsical</em> Bench
          </Link>
          <nav className="flex gap-4 sm:gap-7" aria-label="Environments">
            <Link to={worldPath(prevWorld)} aria-label={`Previous: ${prevWorld.name}`} className={textLink}>Previous</Link>
            <Link to={worldPath(nextWorld)} aria-label={`Next: ${nextWorld.name}`} className={textLink}>Next</Link>
          </nav>
        </div>
        <div className="py-8 text-center sm:py-10">
          <h1 className={`${display} text-[40px] leading-[1.1] tracking-[-0.045em] text-[#181815] md:text-[64px]`}>{world.name}</h1>
          <p className="mx-auto mt-3 max-w-[640px] text-balance text-base leading-[1.5] text-[#555] sm:text-[17px]">{spec?.objective ?? world.text}</p>
        </div>
      </header>

      {world.id === 'backwards' || world.id === 'sudoku1000' || world.id === 'longword' || world.id === 'timedreply' ? (
        <PuzzlePage key={world.id} id={world.id} />
      ) : (
        <>
          {preview && <div className="mx-auto max-w-[1200px] px-5">{preview}</div>}
          {world.id !== 'geoguesser' && (
            <>
              {results}
              {rest}
            </>
          )}
        </>
      )}
      <div className="flex justify-center pb-16 pt-10">
        <a href={codeHref} target="_blank" rel="noopener noreferrer" className={textLink}>
          {world.href ? 'Source' : 'View code'}
        </a>
      </div>
    </div>
  );
};

export default RlEnv;
