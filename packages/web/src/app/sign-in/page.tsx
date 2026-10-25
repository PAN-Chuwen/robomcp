import type { Metadata } from "next";
import { Logo } from "@/components/Logo";
import { safeNext, SIGN_IN_ERRORS, type SignInError } from "@/lib/auth-helpers";

export const metadata: Metadata = { title: "Sign in" };

const first = (v: string | string[] | undefined) => (Array.isArray(v) ? v[0] : v);

export default async function SignIn({ searchParams }: PageProps<"/sign-in">) {
  const sp = await searchParams;
  const error = first(sp.error) as SignInError | undefined;
  const next = safeNext(first(sp.next));
  return (
    <main className="viewer-bg grid min-h-dvh place-items-center px-4 py-12">
      <div className="flex w-full max-w-sm flex-col gap-6">
        <div className="flex flex-col items-center gap-3 text-center">
          <Logo className="size-10" />
          <div>
            <h1 className="text-lg font-semibold tracking-[-0.01em]">Sign in to RoboMCP</h1>
            <p className="text-sm text-muted">Evaluation and replay for embodied-agent harnesses</p>
          </div>
        </div>
        <form action="/auth/sign-in" method="post" className="pane flex flex-col gap-4 p-6">
          <input type="hidden" name="next" value={next} />
          <label className="flex flex-col gap-1.5 text-[13px] font-medium">
            API key
            <input
              name="key"
              type="password"
              required
              autoComplete="off"
              spellCheck={false}
              placeholder="rmcp_…"
              className="rounded-lg border border-line bg-bg px-3 py-2 font-mono text-[13px] font-normal text-fg transition-colors outline-none placeholder:text-faint focus:border-accent focus:ring-2 focus:ring-accent-soft"
            />
          </label>
          {error && error in SIGN_IN_ERRORS && (
            <p role="alert" className="flex items-center gap-2 text-[13px] text-bad">
              <span className="size-1.5 rounded-full bg-bad" />
              {SIGN_IN_ERRORS[error]}
            </p>
          )}
          <button className="cursor-pointer rounded-lg bg-fg px-3 py-2 text-[13px] font-medium text-panel transition-opacity hover:opacity-90" type="submit">
            Sign in
          </button>
          <p className="text-xs text-muted">
            The key stays on the server in an httpOnly cookie and is only sent to the platform API. Create one with{" "}
            <code className="chip">robomcp-platform create-api-key</code>.
          </p>
        </form>
      </div>
    </main>
  );
}
