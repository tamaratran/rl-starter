import type { ReactNode } from 'react';
import { resultColor } from './resultColors';

type Props = {
  passed: boolean;
  label?: string;
  children: ReactNode;
  className?: string;
};

export default function Verdict({ passed, label, children, className = '' }: Props) {
  return (
    <span className={`${resultColor(passed)} ${className}`}>
      <span className="sr-only">{label ?? (passed ? 'Passed' : 'Failed')}: </span>
      {children}
    </span>
  );
}
