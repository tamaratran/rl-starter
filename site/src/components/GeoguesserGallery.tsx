import inputs from '../data/envInputs.json';
import PhotoGallery from './PhotoGallery';

const photos = inputs.geoguesser.photos.map(photo => ({
  id: photo.id,
  src: `/rl/inputs/geoguesser/${photo.id}.jpg`,
  alt: photo.room,
  answer: photo.country,
  answers: photo.answers,
}));

export default function GeoguesserGallery() {
  return (
    <PhotoGallery
      env="geoguesser"
      name="Geoguesser"
      photos={photos}
      credit={<>
        Photos from <a className="underline" href="https://www.gapminder.org/dollar-street">Dollar Street by Gapminder</a>
        {' · '}<a className="underline" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>
        {' · '}Thumbnails cropped for display
      </>}
    />
  );
}
