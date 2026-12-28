import type { ReactNode } from 'react';
import { resultColors } from './resultColors';

export function VerdictMark({ passed, label }: { passed: boolean; label?: string }) {
  return (
    <span className="sr-only forced-colors:not-sr-only forced-colors:text-xs">
      {label ?? (passed ? 'Passed' : 'Failed')}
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
