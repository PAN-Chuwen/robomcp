"use client"; // error boundaries must be client components

import { useEffect } from "react";

export default function Error({ error, retry }: { error: unknown; retry: () => void }) {
  useEffect(() => {
    console.error(error);
  }, [error]);
  const message = error instanceof globalThis.Error ? error.message : String(error);
  return (
    <main className="grid min-h-[70dvh] place-items-center px-4">
      <div className="flex max-w-md flex-col items-center gap-3 text-center">
        <span className="size-2.5 rounded-full bg-bad" />
        <h1 className="text-xl font-semibold tracking-[-0.01em]">Something went wrong</h1>
        <p className="font-mono text-xs break-all text-muted">{message}</p>
        <p className="text-sm text-muted">Is the platform API running on its configured URL?</p>
        <button className="btn mt-1" onClick={() => retry()}>Try again</button>
      </div>
    </main>
  );
}
