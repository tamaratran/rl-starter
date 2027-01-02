import { useRef, useState, type ReactNode } from 'react';
import { envRuns, models } from '../data/worlds';
import VerdictBox, { VerdictMark } from './VerdictBox';
import { resultColors } from './resultColors';

export type GalleryPhoto = {
  id: string;
  src: string;
  /** What the photo shows, without the answer. */
  alt: string;
  /** The reference answer shown over the photo. */
  answer: string;
  answers: Record<string, { text: string; won: boolean; note?: string }>;
};

type Props = { env: string; name: string; photos: GalleryPhoto[]; credit: ReactNode };

const arrow = 'size-10 rounded-full bg-[#f1f1f1] text-xl hover:bg-[#ddd]';

export default function PhotoGallery({ env, name, photos, credit }: Props) {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(() => !window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const startX = useRef(0);
  const photo = photos[index];
  const move = (delta: number) => setIndex(current => (current + delta + photos.length) % photos.length);

  return (
    <section
      aria-label={`${name} photos and guesses`}
      aria-roledescription="carousel"
      className="mx-auto mb-10 max-w-[720px] text-center"
      onKeyDown={event => {
        if (event.key === 'ArrowLeft') move(-1);
        if (event.key === 'ArrowRight') move(1);
      }}
    >
      <figure
        className="relative aspect-[4/3] touch-pan-y overflow-hidden rounded-[14px] bg-[#191919] sm:aspect-[8/5]"
        onTouchStart={event => { startX.current = event.touches[0].clientX; }}
        onTouchEnd={event => {
          const distance = event.changedTouches[0].clientX - startX.current;
          if (Math.abs(distance) > 45) move(distance > 0 ? -1 : 1);
        }}
      >
        <a href={photo.src} target="_blank" rel="noopener noreferrer" className="block size-full cursor-zoom-in" aria-label={`Open full photo: ${photo.alt}`}>
          <img key={photo.id} src={photo.src} alt={photo.alt} className="size-full object-contain" />
        </a>
        <figcaption className={`absolute bottom-3 right-3 flex items-center gap-2 rounded-full px-4 py-2 text-sm font-medium text-white sm:text-base ${resultColors(true).bar}`}>
          <VerdictMark passed label="Reference answer" />
          {photo.answer}
        </figcaption>
        <div
          key={index}
          className="absolute inset-x-0 bottom-0 h-1 origin-left animate-[photo-progress_5s_linear_forwards] bg-white"
          style={{ animationPlayState: playing ? 'running' : 'paused' }}
          onAnimationEnd={() => move(1)}
        />
      </figure>
      <ul className="my-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-4" aria-label="Model guesses" aria-live={playing ? 'off' : 'polite'} aria-atomic="true">
        {models.map(({ name, slug }) => {
          const answer = photo.answers[slug];
          const run = envRuns[env][slug];
          return (
            <li key={slug}>
              <VerdictBox passed={answer.won} className="gap-2.5 px-3 py-2 text-left sm:items-start sm:py-3">
                <span className="grid flex-1 grid-cols-[1fr_auto] items-center gap-x-2 sm:grid-cols-1">
                  <span className="text-[13px] font-medium">{name}</span>
                  <span className="row-span-2 text-right font-['Google_Sans',sans-serif] text-base font-semibold sm:row-span-1 sm:text-left sm:text-xl">
                    {answer.text}
                    {answer.note && <span className="ml-1.5 text-xs font-medium">{answer.note}</span>}
                  </span>
                  <span className="text-xs tabular-nums text-[#565656]">
                    {run.wins}/{run.attempts} overall · {Math.round(run.score * 100)}%
                  </span>
                </span>
              </VerdictBox>
            </li>
          );
        })}
      </ul>
      <div className="mt-3 grid grid-cols-9 gap-1 sm:gap-2">
        {photos.map((item, i) => (
          <button
            key={item.id}
            type="button"
            aria-label={`Photo ${i + 1}, ${item.alt}, ${item.answer}`}
            aria-pressed={index === i}
            onClick={() => setIndex(i)}
            className="aspect-square rounded-lg p-0.5 opacity-70 hover:opacity-100 aria-pressed:opacity-100 aria-pressed:ring-2 aria-pressed:ring-[#222] sm:aspect-[7/5]"
          >
            <img src={item.src} alt="" className="size-full rounded-md object-cover" />
          </button>
        ))}
      </div>
      <div className="my-3 flex items-center justify-center gap-2">
        <button type="button" aria-label="Previous photo" className={arrow} onClick={() => move(-1)}>←</button>
        <button
          type="button"
          className="flex size-10 items-center justify-center rounded-full bg-[#191919] text-white"
          aria-label={playing ? 'Pause slideshow' : 'Play slideshow'}
          onClick={() => setPlaying(!playing)}
        >
          <span className={playing ? 'h-3.5 w-2.5 border-x-[3px]' : 'ml-1 border-y-[7px] border-l-[11px] border-y-transparent border-l-white'} />
        </button>
        <button type="button" aria-label="Next photo" className={arrow} onClick={() => move(1)}>→</button>
        <span className="ml-1 text-sm tabular-nums" aria-live={playing ? 'off' : 'polite'} aria-atomic="true">
          {index + 1} / {photos.length}
          <span className="sr-only">, {photo.alt}, {photo.answer}</span>
        </span>
      </div>
      <p className="text-xs text-[#777]">{credit}</p>
    </section>
  );
}
