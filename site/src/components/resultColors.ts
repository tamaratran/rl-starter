export function resultColors(positive?: boolean) {
  if (positive === undefined) return { edge: 'border-[#363636]', bar: 'bg-[#363636]', fill: 'bg-white' };
  return positive
    ? { edge: 'border-[#198451]', bar: 'bg-[#198451]', fill: 'bg-[#e7f8ed] text-[#11613a]' }
    : { edge: 'border-[#c23732]', bar: 'bg-[#c23732]', fill: 'bg-[#fff0ef] text-[#a12b27]' };
}
