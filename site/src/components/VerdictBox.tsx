import type { ReactNode } from 'react';

type Props = {
  passed: boolean;
  children: ReactNode;
  className?: string;
};

export default function VerdictBox({ passed, children, className = '' }: Props) {
  const colors = passed
    ? 'border-[#a9dfbf] bg-[#e7f8ed] text-[#11613a]'
    : 'border-[#f5bdbb] bg-[#fff0ef] text-[#a12b27]';
  return (
    <span className={`flex items-center rounded-xl border ${colors} ${className}`}>
      <span className="sr-only">{passed ? 'Passed' : 'Failed'}: </span>
      <span
        aria-hidden="true"
        className={`grid size-[18px] shrink-0 place-items-center rounded-full font-sans text-[13px] font-bold leading-none text-white ${passed ? 'bg-[#198451]' : 'bg-[#d6403a]'}`}
      >
        {passed ? '✓' : '×'}
      </span>
      {children}
    </span>
  );
}
