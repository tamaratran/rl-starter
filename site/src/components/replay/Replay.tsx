import { useEffect, useRef, useState } from 'react';
import * as T from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { keyboard, sudoku, vinyl, alarm } from './objects';
import { chess } from './chess';
import { maze } from './maze';
import { dispose, type Replay } from './stage';
import './replay.css';

type Input = {
  prompt: string;
  answers?: Record<string, { text: string; reason: string; won: boolean }>;
  correct?: { text?: string };
};
type Model = { slug: string; name: string };

export default function ReplayView({ id, input, models }: { id: string; input: Input; models: Model[] }) {
  const holder = useRef<HTMLDivElement>(null);
  const audio = useRef<AudioContext>();
  const [sound, setSound] = useState(false);
  const play = useRef(false);
  const seconds = useRef(0);
  const dirty = useRef(true);
  const replay = useRef<Replay>();
  const [selected, select] = useState(0);
  const [failed, fail] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [status, setStatus] = useState('');
  const [duration, setDuration] = useState(0);
  const isMaze = id === 'maze';
  const walk = isMaze && selected === 1;
  const slug = models[selected]?.slug;
  const answer = input.answers?.[slug];
  const correct = input.correct?.text ?? '';
  useEffect(
    () => () => {
      void audio.current?.close();
    },
    [],
  );

  const text = answer?.text ?? input.correct?.text?.split(' (')[0] ?? '';
  useEffect(() => {
    const box = holder.current;
    if (!box || failed) return;
    const abort = new AbortController();
    setDuration(0);
    setStatus('');
    replay.current = undefined;
    let oscillator: OscillatorNode | undefined;
    let gain: GainNode | undefined;
    function tone(frequency: number) {
      const context = audio.current;
      if (!context) return;
      if (!oscillator) {
        oscillator = context.createOscillator();
        gain = context.createGain();
        gain.gain.value = 0;
        oscillator.connect(gain).connect(context.destination);
        oscillator.start();
      }
      oscillator.frequency.value = frequency;
      gain!.gain.setTargetAtTime(frequency ? 0.09 : 0, context.currentTime, 0.012);
    }

    let renderer: T.WebGLRenderer;
    try {
      renderer = new T.WebGLRenderer({ antialias: true });
    } catch {
      fail(true);
      return;
    }
    renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    renderer.shadowMap.enabled = !isMaze;
    renderer.shadowMap.type = T.PCFSoftShadowMap;
    const scene = new T.Scene();
    scene.add(new T.HemisphereLight(0xfff8ed, 0xc1cdd6, 1.45));
    const camera = new T.PerspectiveCamera(36, 1.6, 0.035, 600);
    const stage = { scene, camera };
    const canvas = renderer.domElement;
    box.appendChild(canvas);
    const resize = () => {
      if (!box.clientHeight) return;
      dirty.current = true;
      renderer.setSize(box.clientWidth, box.clientHeight, false);
      camera.aspect = box.clientWidth / box.clientHeight;
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(box);
    resize();
    const controls = isMaze ? undefined : new OrbitControls(camera, canvas);
    if (controls) {
      controls.addEventListener('change', () => {
        dirty.current = true;
      });
      controls.enablePan = false;
      controls.maxPolarAngle = 1.45;
      controls.minDistance = 5;
      controls.maxDistance = 24;
    }
    let frame = 0;
    async function build(): Promise<Replay> {
      switch (id) {
        case 'maze':
          return maze(stage, input.prompt, walk);
        case 'keysound':
        case 'longword':
          return keyboard(stage, text, id === 'longword', correct);
        case 'sudoku1000':
          return sudoku(stage, text, correct);
        case 'vinyl':
          return vinyl(stage, text);
        case 'alarm': {
          const res = await fetch('/rl/calls/alarm/' + slug + '.json', { signal: abort.signal });
          const data = await res.json();
          if (abort.signal.aborted) throw Error('Closed');
          return alarm(stage, data.calls, () => {
            dirty.current = true;
          });
        }
        default:
          return chess(stage, text);
      }
    }
    build()
      .then((current) => {
        if (abort.signal.aborted) return;
        dirty.current = true;
        controls?.target.set(0, id === 'alarm' ? 2 : 0, 0);
        controls?.update();
        replay.current = current;
        setDuration(current.duration);
        seconds.current = 0;
        setTime(0);
        play.current = current.duration > 0 && !matchMedia('(prefers-reduced-motion: reduce)').matches;
        setPlaying(play.current);
        let last = performance.now();
        function draw(now: number) {
          frame = requestAnimationFrame(draw);
          if (!play.current && !dirty.current) {
            last = now;
            return;
          }
          dirty.current = false;
          if (play.current) {
            seconds.current = Math.min(
              current.duration,
              seconds.current + T.MathUtils.clamp((now - last) / 1000, 0, 0.1),
            );
            setTime(seconds.current);
            if (seconds.current >= current.duration) {
              play.current = false;
              setPlaying(false);
            }
          }
          last = now;
          if (current.note) tone(play.current ? current.note(seconds.current) : 0);
          setStatus(current.draw(seconds.current));
          renderer.render(scene, camera);
        }
        frame = requestAnimationFrame(draw);
      })
      .catch(() => {
        if (!abort.signal.aborted) fail(true);
      });
    return () => {
      abort.abort();
      oscillator?.stop();
      gain?.disconnect();
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls?.dispose();
      dispose(scene);
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    };
  }, [id, input, isMaze, selected, text, walk, slug, correct, failed]);
  if (failed) return null;
  const tabs = isMaze
    ? ['Solution', 'Walk inside']
    : [...models.map((m) => m.name), ...(correct ? ['Answer'] : [])];
  return (
    <section className="digital" aria-label="3D replay">
      <div className="replay-tabs">
        <strong>{isMaze ? '3D maze' : '3D replay'}</strong>
        {tabs.map((tab, i) => (
          <button key={tab} aria-pressed={i === selected} onClick={() => select(i)}>
            {tab}
          </button>
        ))}
      </div>
      <div
        className="replay-scene"
        ref={holder}
        tabIndex={walk ? 0 : undefined}
        onKeyDown={(e) => {
          const command: Record<string, string> = {
            ArrowLeft: 'Left',
            ArrowRight: 'Right',
            ArrowUp: 'Forward',
            ArrowDown: 'Back',
          };
          if (walk && command[e.key]) {
            e.preventDefault();
            dirty.current = true;
            replay.current?.walk?.(command[e.key]);
          }
        }}
      />
      <div className="replay-controls">
        {walk
          ? ['Left', 'Forward', 'Right', 'Back', 'Reset'].map((action) => (
              <button
                key={action}
                onClick={() => {
                  dirty.current = true;
                  replay.current?.walk?.(action);
                }}
              >
                {action}
              </button>
            ))
          : duration > 0 && (
              <>
                <button
                  onClick={() => {
                    if (seconds.current >= duration) seconds.current = 0;
                    dirty.current = true;
                    play.current = !play.current;
                    setPlaying(play.current);
                  }}
                >
                  {playing ? 'Pause' : time >= duration ? 'Replay' : 'Play'}
                </button>
                <input
                  aria-label="Replay position"
                  type="range"
                  min={0}
                  max={duration}
                  step=".01"
                  value={time}
                  onChange={(e) => {
                    play.current = false;
                    setPlaying(false);
                    dirty.current = true;
                    seconds.current = Number(e.target.value);
                    setTime(seconds.current);
                  }}
                />
              </>
            )}
        {id === 'vinyl' && typeof AudioContext !== 'undefined' && (
          <button
            aria-pressed={sound}
            onClick={() => {
              if (sound) {
                void audio.current?.suspend();
              } else {
                audio.current ??= new AudioContext();
                void audio.current.resume();
                if (seconds.current >= duration) seconds.current = 0;
                play.current = true;
                setPlaying(true);
              }
              setSound(!sound);
            }}
          >
            {sound ? 'Mute' : 'Sound on'}
          </button>
        )}
        <span>{status}</span>
      </div>
      <p>
        {isMaze
          ? walk
            ? 'Use the buttons or focus the view and use arrow keys. Follow the green pillar to the exit.'
            : 'The simulator’s solution. No model submitted a walk on this round.'
          : id === 'alarm'
            ? 'Drag to rotate. Each screen precedes the indicated command.'
            : 'Drag to rotate. ' +
              (answer
                ? (answer.won ? 'Correct' : 'Incorrect') + ' — ' + answer.reason + '.'
                : 'One winning answer.')}
      </p>
    </section>
  );
}
