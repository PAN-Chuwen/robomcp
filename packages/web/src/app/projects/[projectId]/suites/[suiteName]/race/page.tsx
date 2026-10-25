import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { PageBody, TopBar } from "@/components/Crumbs";
import { Race, type RacePanel } from "@/components/Race";
import { getAllEpisodes, getProject, getProjectExperiments, getVersions } from "@/lib/api/queries";
import { api, getArtifact } from "@/lib/api/server";
import { metric } from "@/lib/metrics";
import { poseTrackFromLog, tcpOffset } from "@/lib/poses";
import { MAX_LANES, pickRaceExperiments, raceLane, raceQuery, raceSpace } from "@/lib/race";
import { joinRun } from "@/lib/run";
import { configText, groupBySuite, perturbationChips, runLabels, suiteFromSlug, suiteSlug } from "@/lib/suites";

export const metadata: Metadata = { title: "Race" };

const first = (v: string | string[] | undefined) => (Array.isArray(v) ? v[0] : v);
const all = (v: string | string[] | undefined) => (Array.isArray(v) ? v : v ? [v] : []);
const int = (v: string | undefined) => {
  const n = Number.parseInt(v ?? "", 10);
  return Number.isFinite(n) ? n : null;
};

/** Pose frames per second sent to the browser: four lanes of 8 Hz stay small and still play smoothly (interpolated). */
const RACE_HZ = 8;

export default async function RacePage({ params, searchParams }: PageProps<"/projects/[projectId]/suites/[suiteName]/race">) {
  const { projectId, suiteName } = await params;
  const sp = await searchParams;
  const name = suiteFromSlug(suiteName);
  const [project, experiments, versions] = await Promise.all([
    getProject(projectId),
    getProjectExperiments(projectId),
    getVersions(projectId),
  ]);
  const group = groupBySuite(experiments, versions.suites).find((g) => g.name === name);
  if (!group) notFound();

  const agents = new Map(versions.agents.map((a) => [a.id, a]));
  const labels = runLabels(group.experiments.map((e) => ({
    id: e.id, name: e.name ?? e.id.slice(0, 8), harness: agents.get(e.agent_version_id)?.name ?? e.agent_version_id.slice(0, 8), created_at: e.created_at,
  })));
  const selected = pickRaceExperiments(group.experiments, all(sp.e).filter(Boolean));
  const space = raceSpace(selected);
  const task = group.tasks.find((t) => t === first(sp.task)) ?? group.tasks[0] ?? null;
  const seedAsked = int(first(sp.seed));
  const seed = seedAsked !== null && space.seeds.includes(seedAsked) ? seedAsked : (space.seeds[0] ?? null);
  const repeatAsked = int(first(sp.repeat)) ?? 0;
  const repeat = repeatAsked >= 0 && repeatAsked < space.repeats ? repeatAsked : 0;
  const ids = selected.map((e) => e.id);
  const base = `/projects/${projectId}/suites/${suiteSlug(group.name)}`;
  const href = (q: { task?: string | null; seed?: number | null; repeat?: number | null }) =>
    `${base}/race${raceQuery({ task: q.task ?? task, seed: q.seed ?? seed, repeat: q.repeat ?? repeat, experiments: ids })}`;

  const client = await api();
  let goal: string | null = null;
  const panels: RacePanel[] = await Promise.all(
    selected.map(async (e): Promise<RacePanel> => {
      const agent = agents.get(e.agent_version_id);
      const ep = (await getAllEpisodes(e.id)).find((x) => x.task_key === task && x.seed === seed && x.repeat_index === repeat) ?? null;
      const common = {
        id: e.id,
        label: labels.get(e.id) ?? e.name ?? e.id.slice(0, 8),
        harness: agent ? `${agent.name} v${agent.version}` : e.agent_version_id.slice(0, 8),
        config: agent ? configText(agent.config) : "",
        episodeId: ep?.id ?? null,
        status: ep?.status ?? null,
        tokens: ep ? metric(ep, "prompt_tokens") : null,
        toolCalls: ep ? metric(ep, "tool_calls") : null,
        seconds: ep ? metric(ep, "seconds") : null,
        failures: Object.keys((ep?.metrics?.failures as Record<string, number> | undefined) ?? {}),
      };
      const empty = { lane: null, poses: null, tcp: null };
      if (!ep) return { ...common, ...empty, note: `This experiment has no episode for ${task} · seed ${seed} · repeat ${repeat}.` };
      if (!ep.episode_log_uri) return { ...common, ...empty, note: `The episode is ${ep.status}; its episode log is uploaded when it finishes.` };
      const [trace, log] = await Promise.all([
        ep.trace_uri ? getArtifact(client, ep.id, "trace") : null,
        getArtifact(client, ep.id, "episode_log"),
      ]);
      if (log === null) return { ...common, ...empty, note: "The episode log is missing." };
      const run = joinRun(trace, log);
      goal ??= run.start?.goal ?? null;
      const poses = poseTrackFromLog(log, run.steps.map((s) => s.step), RACE_HZ);
      const tcp = poses ? tcpOffset(poses, "gripper", run.steps.map((s) => s.truth.gripper.position)) : null;
      return { ...common, note: null, lane: raceLane(run, poses), poses, tcp };
    }),
  );
  const chips = perturbationChips(group.taskSpecs);
  const offered = group.experiments;

  return (
    <>
      <TopBar crumbs={[{ href: `/projects/${projectId}`, label: project.name }, { href: base, label: group.name }, { label: "Race" }]} />
      <PageBody wide>
        <header className="flex flex-col gap-3">
          <p className="eyebrow">Race · {group.name} · same scene, same injected failures</p>
          <h1 className="text-[22px] leading-tight font-semibold tracking-[-0.015em]">
            {goal ?? task ?? "No task"}
            {goal && task && <span className="ml-2 font-mono text-[14px] font-normal text-muted">{task}</span>}
          </h1>
          {chips.length > 0 && (
            <div className="flex flex-wrap gap-1.5">{chips.map((c) => <span key={c} className="chip">{c}</span>)}</div>
          )}
        </header>

        <section className="pane flex flex-col gap-3 px-4 py-3">
          <Picker label="Task">
            {group.tasks.map((t) => <Chip key={t} href={href({ task: t })} active={t === task} mono>{t}</Chip>)}
          </Picker>
          <div className="flex flex-wrap gap-x-6 gap-y-3">
            <Picker label="Seed">
              {space.seeds.map((s) => <Chip key={s} href={href({ seed: s })} active={s === seed} mono>{s}</Chip>)}
            </Picker>
            {space.repeats > 1 && (
              <Picker label="Repeat">
                {Array.from({ length: space.repeats }, (_, r) => <Chip key={r} href={href({ repeat: r })} active={r === repeat} mono>r{r}</Chip>)}
              </Picker>
            )}
          </div>
          <form action={`${base}/race`} className="flex flex-wrap items-end gap-2 border-t border-line pt-3">
            {task && <input type="hidden" name="task" value={task} />}
            {seed !== null && <input type="hidden" name="seed" value={seed} />}
            {repeat > 0 && <input type="hidden" name="repeat" value={repeat} />}
            {Array.from({ length: MAX_LANES }, (_, i) => (
              <label key={i} className="flex min-w-48 flex-1 flex-col gap-1 text-xs text-muted">
                Lane {"ABCD"[i]}
                <select name="e" defaultValue={ids[i] ?? ""} className="rounded-lg border border-line bg-panel px-2 py-1.5 text-[13px] text-fg">
                  <option value="">—</option>
                  {offered.map((e) => <option key={e.id} value={e.id}>{labels.get(e.id) ?? e.name}</option>)}
                </select>
              </label>
            ))}
            <button type="submit" className="btn">Race these</button>
          </form>
        </section>

        {panels.length === 0 ? (
          <p className="pane px-6 py-14 text-center text-sm text-muted">This suite has no experiments to race.</p>
        ) : (
          <Race key={`${task}:${seed}:${repeat}:${ids.join(",")}`} panels={panels} />
        )}

        <p className="text-xs text-muted">
          Lanes share the seed, so the scene and the slip RNG are the same; they differ only where the harnesses choose
          differently. The clock is simulated robot time plus a short pause per call, not the agent&apos;s wall-clock (LLM
          latency is left out). Tool calls run up live; tokens and failure codes are episode totals, shown at the
          finish. <Link href={base} className="link">Back to the suite comparison</Link>.
        </p>
      </PageBody>
    </>
  );
}

function Picker({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <span className="eyebrow w-14 shrink-0">{label}</span>
      {children}
    </div>
  );
}

function Chip({ href, active, mono, children }: { href: string; active: boolean; mono?: boolean; children: React.ReactNode }) {
  return (
    <Link href={href} scroll={false} aria-current={active ? "true" : undefined}
      className={`rounded-md px-2 py-0.5 text-xs transition-colors ${mono ? "font-mono" : ""} ${
        active ? "bg-fg text-panel" : "bg-subtle text-fg-2 hover:bg-hover hover:text-fg"}`}>
      {children}
    </Link>
  );
}
