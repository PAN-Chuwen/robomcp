import Link from "next/link";
import type { ReactNode } from "react";

/** Breadcrumb trail; the last item is the current page. */
export function Crumbs({ items }: { items: { href?: string; label: string }[] }) {
  return (
    <nav aria-label="Breadcrumb" className="flex min-w-0 items-center gap-1.5 text-[13px]">
      {items.map((it, i) => (
        <span key={i} className={`flex min-w-0 items-center gap-1.5 ${i < items.length - 1 ? "max-sm:hidden" : ""}`}>
          {i > 0 && (
            <svg aria-hidden viewBox="0 0 16 16" className="size-3 shrink-0 text-faint">
              <path d="M6 3.5 10.5 8 6 12.5" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
          )}
          {it.href ? (
            <Link href={it.href} className="truncate text-muted transition-colors hover:text-fg">
              {it.label}
            </Link>
          ) : (
            <span className="truncate font-medium text-fg">{it.label}</span>
          )}
        </span>
      ))}
    </nav>
  );
}

/** Sticky top bar of a page: breadcrumbs on the left, page-level status / actions on the right. */
export function TopBar({ crumbs, children }: { crumbs: { href?: string; label: string }[]; children?: ReactNode }) {
  return (
    <div className="sticky top-0 z-20 border-b border-line bg-bg/80 backdrop-blur-md max-lg:top-[49px]">
      <div className="mx-auto flex h-11 max-w-[1320px] items-center gap-3 px-4 sm:px-6">
        <Crumbs items={crumbs} />
        <div className="ml-auto flex shrink-0 items-center gap-2">{children}</div>
      </div>
    </div>
  );
}

/** Page body container: one max width for every page. */
export function PageBody({ children, wide = false }: { children: ReactNode; wide?: boolean }) {
  return (
    <main className={`mx-auto flex w-full flex-col gap-5 px-4 pt-5 pb-16 sm:px-6 ${wide ? "max-w-[1600px]" : "max-w-[1320px]"}`}>
      {children}
    </main>
  );
}
