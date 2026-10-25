// Status is never colour alone: a dot (shape varies for queued / running) next to the status word.

const DOT: Record<string, string> = {
  succeeded: "bg-good",
  completed: "bg-fg-2",
  failed: "bg-bad",
  error: "bg-error",
  running: "bg-accent live-dot",
  queued: "border border-faint bg-transparent",
};

export function StatusDot({ status, className = "" }: { status: string; className?: string }) {
  return <span aria-hidden className={`inline-block size-2 shrink-0 rounded-full ${DOT[status] ?? "bg-faint"} ${className}`} />;
}

export function StatusBadge({ status }: { status: string }) {
  return (
    <span className="badge">
      <StatusDot status={status} />
      {status}
    </span>
  );
}
