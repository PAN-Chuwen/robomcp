import Link from "next/link";

export default function NotFound() {
  return (
    <main className="grid min-h-[70dvh] place-items-center px-4">
      <div className="flex max-w-sm flex-col items-center gap-3 text-center">
        <p className="font-mono text-xs text-muted">404</p>
        <h1 className="text-xl font-semibold tracking-[-0.01em]">Nothing here</h1>
        <p className="text-sm text-muted">
          This project, experiment or episode does not exist, or it belongs to another organisation.
        </p>
        <Link href="/" className="btn mt-1">← All projects</Link>
      </div>
    </main>
  );
}
