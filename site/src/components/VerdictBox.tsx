import type { ReactNode } from 'react';
import { resultColors } from './resultColors';

export function VerdictMark({ passed, label }: { passed: boolean; label?: string }) {
  return (
    <span
      role="img"
      aria-label={label ?? (passed ? 'Passed' : 'Failed')}
      className={`grid size-[18px] shrink-0 place-items-center rounded-full border border-current font-sans text-[13px] font-bold leading-none text-white ${resultColors(passed).bar}`}
    >
      {passed ? '✓' : '×'}
    </span>
  );
}

type Props = {
  passed: boolean;
  label?: string;
  children: ReactNode;
  className?: string;
};

export default function VerdictBox({ passed, label, children, className = '' }: Props) {
  const border = passed ? 'border-[#a9dfbf]' : 'border-[#f5bdbb]';
  return (
    <span className={`flex items-center rounded-xl border ${border} ${resultColors(passed).fill} ${className}`}>
      <VerdictMark passed={passed} label={label} />
      {children}
    </span>
  );
}
