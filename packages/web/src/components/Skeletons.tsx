// Loading placeholders shaped like the page they stand in for, so navigation does not flash an empty screen.

function Bar({ className }: { className: string }) {
  return <span aria-hidden className={`skeleton block ${className}`} />;
}

function Frame({ children }: { children: React.ReactNode }) {
  return (
    <div role="status" aria-label="Loading">
      <div className="h-11 border-b border-line" />
      <div className="mx-auto flex max-w-[1320px] flex-col gap-5 px-4 pt-5 pb-16 sm:px-6">
        <div className="flex flex-col gap-3">
          <Bar className="h-3 w-20" />
          <Bar className="h-7 w-72" />
          <div className="flex gap-1.5">
            <Bar className="h-5 w-24" />
            <Bar className="h-5 w-32" />
            <Bar className="h-5 w-28" />
          </div>
        </div>
        {children}
      </div>
    </div>
  );
}

export function PageSkeleton() {
  return (
    <Frame>
      <div className="pane h-64" />
    </Frame>
  );
}

export function ExperimentSkeleton() {
  return (
    <Frame>
      <div className="grid gap-px overflow-hidden rounded-xl border border-line bg-line md:grid-cols-2 xl:grid-cols-[1.5fr_1fr_1fr_1fr]">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="flex flex-col gap-3 bg-panel p-5">
            <Bar className="h-3 w-24" />
            <Bar className={i ? "h-8 w-20" : "h-11 w-40"} />
            <Bar className="h-2 w-full" />
          </div>
        ))}
      </div>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
        <div className="pane flex flex-col gap-2 p-4">
          {[0, 1, 2, 3, 4].map((i) => (
            <div key={i} className="flex items-center gap-2">
              <Bar className="h-3 w-24" />
              {[0, 1, 2, 3, 4, 5].map((j) => <Bar key={j} className="size-[26px] rounded-md" />)}
            </div>
          ))}
        </div>
        <div className="pane h-60" />
      </div>
    </Frame>
  );
}

export function ReplaySkeleton() {
  return (
    <Frame>
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
        <div className="pane viewer-bg grid aspect-[16/10] max-h-[70vh] place-items-center">
          <span className="flex items-center gap-2 text-xs text-muted">
            <span className="live-dot size-1.5 rounded-full bg-accent" /> Loading episode…
          </span>
        </div>
        <div className="pane h-96" />
      </div>
    </Frame>
  );
}
