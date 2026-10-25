import Link from "next/link";
import { StatusDot } from "@/components/StatusBadge";
import { getProjectExperiments, getProjects } from "@/lib/api/queries";
import { getMe } from "@/lib/api/server";
import { pct, shortId } from "@/lib/format";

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

interface Props {
  projectId?: string | null;
  experimentId?: string | null;
}

/** App navigation: org, projects, and the experiments of the current project with their live success rate. */
export async function Sidebar({ projectId = null, experimentId = null }: Props) {
  const me = await getMe();
  if (!me) return null;
  const [projects, experiments] = await Promise.all([
    getProjects(),
    projectId ? getProjectExperiments(projectId) : Promise.resolve([]),
  ]);

  const nav = (
    <nav className="flex flex-col gap-6 px-3 py-4" aria-label="Main">
      <div className="flex flex-col gap-0.5">
        <p className="eyebrow px-2 pb-1.5">Projects</p>
        {projects.map((p) => {
          const active = p.id === projectId;
          return (
            <Link key={p.id} href={`/projects/${p.id}`} aria-current={active && !experimentId ? "page" : undefined}
              className={`flex items-center gap-2 rounded-md px-2 py-1.5 text-[13px] transition-colors ${
                active ? "bg-panel font-medium text-fg shadow-[var(--shadow)] ring-1 ring-line" : "text-fg-2 hover:bg-hover hover:text-fg"
              }`}>
              <span aria-hidden className={`grid size-4 place-items-center rounded text-[9.5px] font-semibold uppercase ${
                active ? "bg-accent text-panel" : "bg-subtle text-muted ring-1 ring-line"}`}>
                {p.name.slice(0, 1)}
              </span>
              <span className="truncate">{p.name}</span>
            </Link>
          );
        })}
        {projects.length === 0 && <p className="px-2 text-xs text-muted">No projects yet.</p>}
      </div>

      {projectId && (
        <div className="flex flex-col gap-0.5">
          <p className="eyebrow flex items-center justify-between px-2 pb-1.5">
            <span>Experiments</span>
            <span className="font-mono tracking-normal normal-case">{experiments.length}</span>
          </p>
          {experiments.map((e) => {
            const active = e.id === experimentId;
            const done = e.results.episodes - (e.results.by_status.queued ?? 0) - (e.results.by_status.running ?? 0);
            return (
              <Link key={e.id} href={`/experiments/${e.id}`} aria-current={active ? "page" : undefined}
                className={`group flex items-center gap-2 rounded-md px-2 py-1.5 text-[13px] transition-colors ${
                  active ? "bg-panel font-medium text-fg shadow-[var(--shadow)] ring-1 ring-line" : "text-fg-2 hover:bg-hover hover:text-fg"
                }`}
                title={`${e.status} · ${done}/${e.results.episodes} episodes finished`}>
                <StatusDot status={e.status} />
                <span className="min-w-0 flex-1 truncate">{e.name ?? shortId(e.id)}</span>
                <span className="font-mono text-[11.5px] text-muted tabular-nums">
                  {e.results.scored ? pct(e.results.success_rate) : "—"}
                </span>
              </Link>
            );
          })}
          {experiments.length === 0 && <p className="px-2 text-xs text-muted">No experiments yet.</p>}
        </div>
      )}
    </nav>
  );

  const account = (
    <div className="flex items-center gap-2 border-t border-line px-4 py-3">
      <span aria-hidden className="grid size-7 shrink-0 place-items-center rounded-full bg-subtle text-[11px] font-semibold uppercase text-fg-2 ring-1 ring-line">
        {me.email.slice(0, 1)}
      </span>
      <div className="min-w-0 flex-1 leading-tight">
        <p className="truncate text-[12.5px] text-fg" title={me.email}>{me.email}</p>
        <p className="truncate font-mono text-[11px] text-muted">{me.api_key_prefix}…</p>
      </div>
      <form action="/auth/sign-out" method="post">
        <button type="submit" className="rounded-md px-1.5 py-1 text-xs text-muted transition-colors hover:bg-hover hover:text-fg"
          title="Sign out">
          Sign out
        </button>
      </form>
    </div>
  );

  const brand = (
    <Link href="/" className="flex items-center gap-2.5">
      <Logo />
      <span className="flex flex-col leading-tight">
        <span className="text-[13.5px] font-semibold tracking-[-0.01em]">RoboMCP</span>
        <span className="text-[11.5px] text-muted">{me.org_name}</span>
      </span>
    </Link>
  );

  return (
    <>
      <aside className="app-sidebar sticky top-0 hidden h-dvh flex-col border-r border-line bg-subtle/50 lg:flex">
        <div className="flex h-14 items-center px-5">{brand}</div>
        <div className="min-h-0 flex-1 overflow-y-auto">{nav}</div>
        {account}
      </aside>
      <details className="app-sidebar-mobile group sticky top-0 z-30 border-b border-line bg-bg/90 backdrop-blur-md lg:hidden">
        <summary className="flex h-[49px] cursor-pointer list-none items-center gap-3 px-4 [&::-webkit-details-marker]:hidden">
          {brand}
          <span className="ml-auto inline-flex items-center gap-1.5 rounded-md border border-line bg-panel px-2 py-1 text-xs text-fg-2">
            <svg aria-hidden viewBox="0 0 16 16" className="size-3.5">
              <path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
            Menu
          </span>
        </summary>
        <div className="max-h-[70dvh] overflow-y-auto border-t border-line bg-bg">
          {nav}
          {account}
        </div>
      </details>
    </>
  );
}
