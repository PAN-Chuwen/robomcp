export function Logo({ className = "size-6" }: { className?: string }) {
  // A two-link arm over a tray: the product in one glyph.
  return (
    <svg viewBox="0 0 24 24" aria-hidden className={className}>
      <rect x="0.5" y="0.5" width="23" height="23" rx="6.5" fill="var(--fg)" />
      <path d="M6 17.5 9.5 9.5 15.5 7.5" fill="none" stroke="var(--panel)" strokeWidth="1.8" strokeLinecap="round"
        strokeLinejoin="round" />
      <path d="M15.5 7.5 17.5 10M15.5 7.5 18.2 6.6" stroke="var(--accent)" strokeWidth="1.8" strokeLinecap="round" />
      <circle cx="9.5" cy="9.5" r="1.6" fill="var(--accent)" />
      <path d="M4.5 18.5h6" stroke="var(--panel)" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}
