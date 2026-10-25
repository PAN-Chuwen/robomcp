import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { PageBody, TopBar } from "@/components/Crumbs";
import { Race, type RacePanel } from "@/components/Race";
import { getAllEpisodes, getProject, getProjectExperiments, getVersions } from "@/lib/api/queries";
import { api, getArtifact } from "@/lib/api/server";
import { taskTitle } from "@/lib/labels";
import { metric } from "@/lib/metrics";
import { poseTrackFromLog, tcpOffset } from "@/lib/poses";
import { contested, firstContested, MAX_LANES, outcomeSplits, pickRaceExperiments, raceLane, raceQuery, raceSpace } from "@/lib/race";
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
  const repeatAsked = int(first(sp.repeat)) ?? 0;
  const repeat = repeatAsked >= 0 && repeatAsked < space.repeats ? repeatAsked : 0;
  // Without an explicit choice, open on a (task, seed) where the racing harnesses disagree: that is the race worth watching.
  const laneEpisodes = await Promise.all(selected.map((e) => getAllEpisodes(e.id)));
  const splits = outcomeSplits(laneEpisodes, repeat);
  const askedTask = group.tasks.find((t) => t === first(sp.task)) ?? null;
  const seedAsked = int(first(sp.seed));
  const fallback = firstContested(splits, askedTask ? [askedTask] : group.tasks, space.seeds);
  const task = askedTask ?? fallback.task;
  const seed = seedAsked !== null && space.seeds.includes(seedAsked) ? seedAsked : fallback.seed;
  const taskContested = (t: string) => space.seeds.some((s) => contested(splits.get(`${t}:${s}`)));
  const ids = selected.map((e) => e.id);
  const base = `/projects/${projectId}/suites/${suiteSlug(group.name)}`;
  const href = (q: { task?: string | null; seed?: number | null; repeat?: number | null }) =>
    `${base}/race${raceQuery({ task: q.task ?? task, seed: q.seed ?? seed, repeat: q.repeat ?? repeat, experiments: ids })}`;

  const client = await api();
  let goal: string | null = null;
  const panels: RacePanel[] = await Promise.all(
    selected.map(async (e, i): Promise<RacePanel> => {
      const agent = agents.get(e.agent_version_id);
      const ep = laneEpisodes[i].find((x) => x.task_key === task && x.seed === seed && x.repeat_index === repeat) ?? null;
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
      if (!ep.episode_log_uri) return { ...common, ...empty, note: `The episode is ${ep.status}; its episode log is uploaded when it finishes. Reload the page then to race it.` };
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
            {taskTitle(task, goal)}
            {task && <span className="ml-2 font-mono text-[14px] font-normal text-muted">{task}</span>}
          </h1>
          {goal && goal !== taskTitle(task, goal) && (
            <p className="-mt-1.5 text-[13px] text-muted"><span className="font-mono text-[11px] text-faint">prompt</span> {goal}</p>
          )}
          {chips.length > 0 && (
            <div className="flex flex-wrap gap-1.5">{chips.map((c) => <span key={c} className="chip">{c}</span>)}</div>
          )}
        </header>

        <section className="pane flex flex-col gap-3 px-4 py-3">
          <Picker label="Task">
            {group.tasks.map((t) => (
              <Chip key={t} href={`${base}/race${raceQuery({ task: t, repeat, experiments: ids })}`} active={t === task} mono contested={taskContested(t)} title={taskTitle(t)}>{t}</Chip>
            ))}
          </Picker>
          <div className="flex flex-wrap gap-x-6 gap-y-3">
            <Picker label="Seed">
              {space.seeds.map((s) => (
                <Chip key={s} href={href({ seed: s })} active={s === seed} mono contested={contested(splits.get(`${task}:${s}`))}>{s}</Chip>
              ))}
            </Picker>
            {space.repeats > 1 && (
              <Picker label="Repeat">
                {Array.from({ length: space.repeats }, (_, r) => <Chip key={r} href={href({ repeat: r })} active={r === repeat} mono>r{r}</Chip>)}
              </Picker>
            )}
            <span className="flex items-center gap-1.5 self-center text-[11px] text-muted">
              <span className="size-1.5 rounded-full bg-bad" /> the lanes disagree: some succeed, some fail
            </span>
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

function Chip({ href, active, mono, contested, title, children }: {
  href: string;
  active: boolean;
  mono?: boolean;
  contested?: boolean;
  title?: string;
  children: React.ReactNode;
}) {
  return (
    <Link href={href} scroll={false} aria-current={active ? "true" : undefined}
      title={[title, contested ? "the racing harnesses disagree here" : null].filter(Boolean).join(" · ") || undefined}
      className={`inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-xs transition-colors ${mono ? "font-mono" : ""} ${
        active ? "bg-fg text-panel" : "bg-subtle text-fg-2 hover:bg-hover hover:text-fg"}`}>
      {children}
      {contested && <span aria-label="outcomes differ" className="size-1.5 rounded-full bg-bad" />}
    </Link>
  );
}
