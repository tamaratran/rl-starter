import inputs from '../data/envInputs.json';
import PhotoGallery from './PhotoGallery';

const photos = inputs.weigh.photos.map((photo, index) => ({
  id: photo.id,
  src: `/rl/inputs/weigh/${photo.id}.jpg`,
  alt: `Plate ${index + 1}`,
  answer: `${photo.grams} g`,
  answers: photo.answers,
}));

export default function WeighGallery() {
  return (
    <PhotoGallery
      env="weigh"
      name="Weigh"
      photos={photos}
      credit={<>
        Photos from <a className="underline" href="https://github.com/google-research-datasets/Nutrition5k">Nutrition5k by Google Research</a>
        {' · '}<a className="underline" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>
        {' · '}Thumbnails cropped for display
      </>}
    />
  );
}
