export function resultColors(positive?: boolean) {
  if (positive === undefined) return { edge: 'border-[#363636]', bar: 'bg-[#363636]' };
  return positive
    ? { edge: 'border-[#2fae45]', bar: 'bg-[#2fae45]' }
    : { edge: 'border-[#d9463f]', bar: 'bg-[#d9463f]' };
}
