import { type ReactNode, useEffect, useRef, useState, lazy, Suspense } from 'react';
import { Link, useParams } from 'react-router-dom';
import { REPO, envRuns, fallbackSource, models, variants, worlds } from '../data/worlds';
import envInputsData from '../data/envInputs.json';
import envSpecsData from '../data/envSpecs.json';
import envCallsData from '../data/envCalls.json';
import envAroundData from '../data/envAround.json';
import Around, { type AroundData } from '../components/Around';

const ReplayView = lazy(() => import('../components/replay/Replay'));
const replayIds = new Set(['maze', 'longword', 'sudoku1000', 'alarm']);
const Walk = lazy(() => import('../components/Walk'));

const envAround = envAroundData as Record<string, AroundData>;

// Worlds rebuilt for the page as one 3D scene, from the solids the environment's renderer draws.
type Still = { file: string; label: string; alt: string };
const WALKS: Record<string, { src: string; title: string; note: string; tab?: string; stills?: Still[] }> = {
  hotelquake: {
    src: '/rl/scenes/hotelquake.json',
    title: 'Walk around the room',
    note: 'This page recreates seed 0 with new furnishings and lighting. Cracks spread and plaster falls on an eight-second loop. See “As the model sees it” for the original room views.',
    stills: [
      { file: 'room', label: 'Room', alt: 'Bed and desk before the earthquake' },
      { file: 'quake', label: 'Earthquake', alt: 'Cracks above the desk and falling plaster during the earthquake' },
    ],
  },
  cameraman: {
    src: '/rl/scenes/cameraman.json',
    title: 'Walk around the office',
    note: "Six dancers loop through poses based on the tracked dance. The footwork and depth are approximate. See “As the model sees it” for the camera’s view.",
  },
  mirror: {
    src: '/rl/scenes/mirror.json',
    tab: 'Live 3D',
    title: 'Turn the cube',
    note: "Seed 0 after six turns. The top layer turns and returns to the original scramble. “As the model sees it” includes the underside.",
  },
  spacewalk3d: {
    src: '/rl/scenes/spacewalk3d.json',
    tab: 'Live 3D',
    title: 'Fly round the station',
    note: "Seed 0. The astronaut drifts on the tether above NASA’s Blue Marble. The faulty panel is amber and the airlock is green.",
  },
  labyrinth: {
    src: '/rl/scenes/labyrinth.json',
    tab: 'Live 3D',
    title: 'Go round the board',
    note: "Seed 0. The marble retraces the first five seconds of the reference player’s path on a level board. The model sees the board tilt as it plays.",
  },
  dockyard3d: {
    src: '/rl/scenes/dockyard3d.json',
    tab: 'Live 3D',
    title: 'Go round the truck',
    note: "Seed 0. The truck backs into the bay and pulls forward in this preview. See “As the model sees it” for the windshield and mirrors.",
  },
  concert3d: {
    src: '/rl/scenes/concert3d.json',
    title: 'Walk through the hall',
    stills: [
      { file: 'stage', label: 'Stage', alt: 'The band seen over raised phones' },
      { file: 'crowd', label: 'Crowd', alt: 'Fans cheering as seen from the stage' },
    ],
    note: 'Walk into a fan to see them react. Each bump costs 1.5 seconds and they move 40 cm if there’s room. This page recreates the seed 0 crowd using Blender and MakeHuman (CC0). The swaying, expressions and lighting are for the page. See “As the model sees it” for the original pictures.',
  },
  cottagebowl3d: {
    src: '/rl/scenes/cottagebowl3d.json',
    title: 'Walk around the kitchen',
    note: "Seed 5. The hanging pans and lamps move in this preview. The models walk between nine positions and turn in quarter turns.",
  },
};

const pill = (on: boolean) =>
  `rounded-full px-3 py-1 text-[12px] font-medium ${on ? 'bg-[#111] text-white' : 'bg-[#f0f0f0] text-[#444] hover:bg-[#e4e4e4]'}`;

const ViewSwitch = ({
  label, secondaryLabel = 'As the model sees it', primary, onChange,
}: {
  label: string;
  secondaryLabel?: string;
  primary: boolean;
  onChange: (value: boolean) => void;
}) => (
  <div className="mb-3 flex flex-wrap gap-2">
    <button type="button" aria-pressed={primary} onClick={() => onChange(true)} className={pill(primary)}>
      {label}
    </button>
    <button type="button" aria-pressed={!primary} onClick={() => onChange(false)} className={pill(!primary)}>
      {secondaryLabel}
    </button>
  </div>
);

const World = ({ id, name }: { id: string; name: string }) => {
  const walk = WALKS[id];
  const [view, setView] = useState('walk');
  const [drawn, setDrawn] = useState(true); // false once the browser turns out to have no WebGL
  const still = walk?.stills?.find(item => item.file === view);
  if (!walk || (!drawn && !walk.stills)) return <Around data={envAround[id]} name={name} />;
  return (
    <>
      <div className="mb-3 flex flex-wrap gap-2">
        {drawn && (
          <button type="button" aria-pressed={view === 'walk'} onClick={() => setView('walk')} className={pill(view === 'walk')}>
            {walk.tab ?? 'Walk-through'}
          </button>
        )}
        {walk.stills?.map(({ file, label }) => (
          <button key={file} type="button" aria-pressed={view === file} onClick={() => setView(file)} className={pill(view === file)}>
            {label}
          </button>
        ))}
        <button type="button" aria-pressed={view === 'model'} onClick={() => setView('model')} className={pill(view === 'model')}>
          {id === 'cottagebowl3d' ? 'Kitchen views' : 'As the model sees it'}
        </button>
      </div>
      {still ? (
        <figure className="mb-10">
          <img className="aspect-video w-full rounded-[14px]" src={`/rl/scenes/${id}/${still.file}.webp`}
            alt={still.alt} />
          <figcaption className="mt-2 text-[12px] leading-[1.4] text-[#777]">
            Seed 0, rendered for the page in Blender{id === 'concert3d' ? ' with MakeHuman characters (CC0)' : ''}. The model gets the original pictures under “As the model sees it”.
          </figcaption>
        </figure>
      ) : view === 'walk' ? (
        <div className="mb-10">
          <h2 className="mb-2.5 text-[21px] font-medium tracking-[-0.02em] text-[#282828]">{walk.title}</h2>
          <Suspense fallback={<div className="w-full rounded-[14px] bg-[#111]" style={{ aspectRatio: 16 / 9 }} />}>
            <Walk src={walk.src} name={name} note={walk.note} onFail={() => { setDrawn(false); setView('model'); }} />
          </Suspense>
        </div>
      ) : (
        <Around data={envAround[id]} name={name} />
      )}
    </>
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
  replay?: string;
  kind: 'world' | 'virtual' | 'oneshot';
  objective: string;
  given: string[];
  actions: { name: string; detail: string }[];
  turns: string;
  // For tasks scored against a fixed answer set: the answers that score, round by round.
  accepted?: { title: string; columns: string[]; rounds: string[][] };
}

const envSpecs = envSpecsData as Record<string, EnvSpec>;

const specTitle = 'mb-2 text-[12px] font-semibold uppercase tracking-[0.08em] text-[#888]';

const DetailRow = ({ label, children }: { label: string; children: ReactNode }) => (
  <div className="grid grid-cols-1 gap-1 border-b border-[#e6e6e6] py-3 sm:grid-cols-[minmax(110px,190px)_1fr] sm:gap-6">
    <dt className="text-[#666]">{label}</dt>
    <dd className="font-medium text-[#282828] sm:text-right">{children}</dd>
  </div>
);

const SpecPanel = ({ spec, beside, hideGiven }: { spec: EnvSpec; beside?: boolean; hideGiven?: boolean }) => (
  <section className={`mb-10 text-[15px] leading-[1.5] ${beside ? 'w-full lg:w-[380px] lg:shrink-0' : 'mx-auto max-w-[640px]'}`}>
    <h2 className="mb-2.5 text-[21px] font-medium tracking-[-0.02em] text-[#282828]">Details</h2>
    <dl className="border-t border-[#e6e6e6]">
      {!hideGiven && (
        <DetailRow label="What the AI is given">
          {spec.given.map((item) => (
            <span key={item} className="block">
              {item}
            </span>
          ))}
        </DetailRow>
      )}
      {spec.agent && (
        <DetailRow label="Agent">Offline Linux VM with shell and image viewer</DetailRow>
      )}
      <DetailRow label="Actions">
        <span className="flex flex-wrap gap-1.5 sm:justify-end">
          {spec.actions.map((action) => (
            <code
              key={action.name}
              title={action.detail}
              className="rounded bg-[#efefef] px-1.5 py-0.5 font-mono text-[13px] font-normal text-[#111]"
            >
              {action.name}
            </code>
          ))}
        </span>
        {spec.actions.length === 1 && (
          <span className="mt-1.5 block text-[13px] font-normal text-[#666]">{spec.actions[0].detail}</span>
        )}
      </DetailRow>
      <DetailRow label="Turns">{spec.turns}</DetailRow>
      {spec.agent && <DetailRow label="VM limits">400 tool calls, 50 minutes</DetailRow>}
      {spec.replay && <DetailRow label="Replay">{spec.replay}</DetailRow>}
    </dl>
    {spec.accepted && (
      <div className="mt-7">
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

const Prediction = ({ input, name, spec, round, onRound }: {
  input: EnvInput;
  name: string;
  spec: EnvSpec;
  round: number;
  onRound: (index: number) => void;
}) => {
  const [playingClip, setPlayingClip] = useState(true);
  const { real, rounds } = input;
  const footage = real?.video ?? input.video;
  if (!real || !footage) return null;
  const shape = real.aspect ?? input.aspect ?? 16 / 9;
  return (
    <div className="mb-10">
      <ViewSwitch label="Video" primary={playingClip} onChange={setPlayingClip} />
      <h2 className="mb-2.5 text-[21px] font-medium tracking-[-0.02em] text-[#282828]">
        {playingClip ? 'Real footage' : 'Model input'}
      </h2>
      {playingClip ? (
        <>
          <div
            className="relative w-full overflow-hidden rounded-[14px] bg-[#111]"
            style={{ aspectRatio: shape, maxWidth: shape < 1 ? 300 : shape < 1.2 ? 460 : undefined }}
          >
            <ModelVideo key={footage} src={footage} label={`Real footage in ${name}`} className="absolute inset-0 h-full w-full object-contain" />
          </div>
          <p className="mt-2 text-[12px] leading-[1.4] text-[#777]">
            {real.text}
            {real.by && real.href && (
              <a href={real.href} target="_blank" rel="noopener noreferrer" className="ml-1 font-medium text-[#c2410c] hover:underline">
                Footage: {real.by}
              </a>
            )}
          </p>
        </>
      ) : (
        <>
          {spec.given.map((item) => <p key={item} className="mb-2 text-[15px]">{item}</p>)}
          {(input.video || input.images.length > 0) && (
            <div
              className="relative flex w-full justify-center overflow-hidden rounded-[14px]"
              style={{ aspectRatio: input.aspect ?? 16 / 9, maxWidth: (input.aspect ?? 1) < 1 ? 300 : undefined }}
            >
              <Stage input={input} name={name} aspect={input.aspect ?? 16 / 9} />
            </div>
          )}
          <p className="mt-3 max-h-[360px] overflow-auto whitespace-pre-wrap break-words rounded-[14px] bg-[#f6f6f7] px-4 py-3 text-[14px]">
            {input.prompt}
          </p>
        </>
      )}
      {rounds && (
        <div className="mt-3 flex flex-wrap gap-2">
          {rounds.map((each, number) => (
            <button key={each.name} type="button" aria-pressed={number === round} onClick={() => onRound(number)} className={pill(number === round)}>
              {each.name}
            </button>
          ))}
        </div>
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

const arrow = 'rounded-full bg-[#363636] px-5 py-2 text-[15px] text-white hover:bg-[#222]';
const display = "font-['Google_Sans','Noto_Sans',sans-serif]";
const panel = 'flex min-w-0 flex-col border-[3px] bg-white';
const panelTitle = 'flex items-baseline justify-between gap-3 px-2.5 py-1.5 font-mono text-[14px] font-semibold text-white';
const step =
  'inline-flex items-center gap-1.5 rounded-full border border-[#e5e5e5] px-4 py-1.5 text-[15px] text-[#363636] hover:border-[#bbb] hover:text-[#111]';
const answerText = (text: string) =>
  `max-h-[150px] overflow-auto break-words font-mono leading-[1.35] text-[#111] ${
    text.includes('\n') ? 'whitespace-pre text-[11px]' : text.length > 40 ? 'text-[14px]' : 'text-[20px]'
  }`;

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
  // Where the best answer the environment allows is below full marks, scores are shown as a share of it.
  const top = correct?.score ?? 1;
  // A wide picture is too small in a row of five: the input and answer take one row, the models the next.
  const wide = aspect >= 1.2;

  const results = (
    <>
      <div className="bg-[#fafafa] px-5 py-5">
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

        <div
          className={`mx-auto grid grid-cols-1 gap-1.5 sm:grid-cols-2 ${wide ? 'lg:grid-cols-6' : correct ? 'lg:grid-cols-5' : 'lg:grid-cols-4'}`}
          style={wide || correct ? undefined : { maxWidth: Math.round(4 * Math.min(380, 380 * aspect)) + 18 }}
        >
          <div className={`${panel} border-[#363636] ${wide ? (correct ? 'lg:col-span-3' : 'lg:col-span-4 lg:col-start-2') : ''}`}>
            <h2 className={`${panelTitle} bg-[#363636]`}>Input</h2>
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
          {correct && (
            <div className={`${panel} border-[#363636] ${wide ? 'lg:col-span-3' : ''}`}>
              <h2 className={`${panelTitle} bg-[#363636]`} title={correct.label}>Answer</h2>
              {correct.video ? (
                <div className="relative bg-[#111]" style={{ aspectRatio: aspect }}>
                  <ModelVideo src={correct.video} label={`${correct.label} on ${world.name}`} aspect={aspect} />
                </div>
              ) : (
                <p className={`px-2.5 py-2 ${answerText(correct.text ?? '')}`}>{correct.text}</p>
              )}
              <p className="mt-auto border-t border-[#eee] px-2.5 py-1.5 font-mono text-[12.5px] leading-[1.6] text-[#222]">
                score 100%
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
            const [edge, bar] =
              won === undefined
                ? ['border-[#363636]', 'bg-[#363636]']
                : won
                  ? ['border-[#2fae45]', 'bg-[#2fae45]']
                  : ['border-[#d9463f]', 'bg-[#d9463f]'];

            return (
              <div key={model.slug} className={`${panel} ${edge} ${wide ? 'lg:col-span-2' : ''}`}>
                <h2 className={`${panelTitle} ${bar}`} title={spec?.agent || won === undefined ? undefined : won ? 'Passed' : 'Failed'}>
                  <span className="min-w-0">
                    {name}
                    {other && <span className="ml-2 text-[12px] font-normal">{other.note}</span>}
                  </span>
                </h2>
                {answer ? (
                  <p title={answer.reason} className={`px-2.5 py-2 ${answerText(answer.text)}`}>
                    {answer.text}
                  </p>
                ) : video ? (
                  <div className="relative bg-[#111]" style={{ aspectRatio: aspect }}>
                    <ModelVideo src={video} label={`${name} attempting ${world.name}`} aspect={aspect} />
                  </div>
                ) : (
                  <p className="px-2.5 py-2 font-mono text-[13px] text-[#888]">
                    {pct === null ? 'not run yet' : 'no saved answer'}
                  </p>
                )}
                {pct !== null && (
                  <p className="mt-auto border-t border-[#eee] px-2.5 py-1.5 font-mono text-[12.5px] leading-[1.6] text-[#222]">
                    score {pct}%
                    {run?.wins !== undefined && run?.attempts !== undefined && (
                      <span className="text-[#888]">
                        {' '}
                        {run.wins} of {run.attempts}
                        {spec?.agent && (['alarm', 'hotelquake'].includes(world.id) ? ' with full credit' : ' won')}
                      </span>
                    )}
                    {!answer && video && run?.variant && <span className="text-[#888]"> · {run.variant}</span>}
                  </p>
                )}
              </div>
            );
          })}
        </div>
        </div>
      </div>

    </>
  );
  const hasWorld = Boolean(envAround[world.id]);
  const about = (
    <div className="mx-auto max-w-[1160px] px-5 pt-6">
      {hasWorld || input?.real ? (
        <div className="flex flex-col gap-x-10 lg:flex-row lg:items-start">
          <div className="min-w-0 flex-1">
            {hasWorld ? (
              <World key={world.id} id={world.id} name={world.name} />
            ) : (
              <Prediction key={world.id} input={input} name={world.name} spec={spec} round={round} onRound={setRound} />
            )}
          </div>
          {spec && <SpecPanel spec={spec} beside hideGiven={Boolean(WALKS[world.id] || input?.real)} />}
        </div>
      ) : (
        spec && <SpecPanel spec={spec} />
      )}
    </div>
  );
  const rest = (
    <div className="mx-auto max-w-[1160px] px-5 pb-16 pt-2">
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

            {!spec?.agent && <SavedCalls key={`calls-${world.id}`} envId={world.id} />}
            <div className="mt-10 flex flex-wrap items-center justify-center gap-3">
              <a href={codeHref} target="_blank" rel="noopener noreferrer" className={step}>
                {world.href ? 'Source' : 'View code'}
              </a>
            </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-white font-['Noto_Sans',sans-serif] text-[17px] leading-[1.6] text-[#363636]">
      <header className="px-5 pb-2 pt-6 text-center">
        <Link to="/" className={`${display} text-[22px] font-medium text-[#222]`}>
          Whimsical Bench
        </Link>
      </header>

      <div className="mx-auto max-w-[1160px] px-5 pb-5 pt-3 text-center">
        <h1 className={`${display} text-[32px] font-medium leading-[1.15] text-[#222] md:text-[46px]`}>{world.name}</h1>
        <p className="mx-auto mt-3 max-w-[640px] text-[17px] leading-[1.5] text-[#555]">{spec?.objective ?? world.text}</p>
        <div className="mt-4 flex justify-center gap-2.5">
          <Link to={`/env/${prevWorld.id}`} aria-label={`Previous: ${prevWorld.name}`} className={arrow}>
            ← Previous
          </Link>
          <Link to={`/env/${nextWorld.id}`} aria-label={`Next: ${nextWorld.name}`} className={arrow}>
            Next →
          </Link>
        </div>
      </div>

      {input && spec?.category === 'digital' && replayIds.has(world.id) && (
        <Suspense fallback={null}>
          <div className="px-5">
            <ReplayView key={world.id} id={world.id} input={input} models={models} />
          </div>
        </Suspense>
      )}
      {about}
      {results}
      {rest}
    </div>
  );
};

export default RlEnv;
