export function resultColor(positive?: boolean) {
  if (positive === undefined) return 'text-[#363636]';
  return positive ? 'text-[#087047]' : 'text-[#b3342a]';
}
