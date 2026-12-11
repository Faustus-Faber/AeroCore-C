import type { SVGProps } from 'react';

type IconProps = SVGProps<SVGSVGElement> & { size?: number };

export function WindIcon({ size = 16, ...props }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" {...props}>
      <path d="M1.5 5.5h8.2a1.8 1.8 0 1 0-1.8-1.8" />
      <path d="M1.5 8.5h11.3a1.7 1.7 0 1 1-1.7 1.7" />
      <path d="M1.5 11.5h5.8a1.4 1.4 0 1 1-1.4 1.4" />
    </svg>
  );
}

export function ChartBarIcon({ size = 16, ...props }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <path d="M2 13.5h12" />
      <rect x="3" y="8" width="2.5" height="5.5" rx="0.5" />
      <rect x="6.75" y="4.5" width="2.5" height="9" rx="0.5" />
      <rect x="10.5" y="2.5" width="2.5" height="11" rx="0.5" />
    </svg>
  );
}

export function ShieldScopeIcon({ size = 16, ...props }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <circle cx="8" cy="8" r="5.5" />
      <circle cx="8" cy="8" r="2" />
      <path d="M8 1.5v2M8 12.5v2M1.5 8h2M12.5 8h2" />
    </svg>
  );
}

export function ChipIcon({ size = 16, ...props }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <rect x="4" y="4" width="8" height="8" rx="1" />
      <rect x="6.2" y="6.2" width="3.6" height="3.6" rx="0.4" />
      <path d="M6 1.8v2.2M10 1.8v2.2M6 12v2.2M10 12v2.2M1.8 6h2.2M1.8 10h2.2M12 6h2.2M12 10h2.2" />
    </svg>
  );
}

export function SunMoonIcon({ dark, size = 15, ...props }: IconProps & { dark: boolean }) {
  return dark ? (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" {...props}>
      <circle cx="8" cy="8" r="3" />
      <path d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M12.6 3.4l-1.1 1.1M4.5 11.5l-1.1 1.1" />
    </svg>
  ) : (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <path d="M12.8 9.8A5.3 5.3 0 0 1 6.2 3.2a5.5 5.5 0 1 0 6.6 6.6Z" />
    </svg>
  );
}

export function ChevronDownIcon({ size = 14, ...props }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <path d="M3.5 5.25 7 8.75l3.5-3.5" />
    </svg>
  );
}

export function PlayBoltIcon({ size = 14, ...props }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <path d="M8.1 1.5 3.2 7.6h3.5L5.9 12.5l4.9-6.1H7.3L8.1 1.5Z" />
    </svg>
  );
}

export function ResetIcon({ size = 14, ...props }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <path d="M2.5 7a4.5 4.5 0 1 1 1.2 3.05" />
      <path d="M2.5 10.5V7.5h3" />
    </svg>
  );
}

export function SearchIcon({ size = 14, ...props }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" {...props}>
      <circle cx="6.2" cy="6.2" r="4" />
      <path d="m9.2 9.2 2.8 2.8" />
    </svg>
  );
}
