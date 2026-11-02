import type { Metadata } from "next";
import Link from "next/link";
import { AutoRefresh } from "@/components/AutoRefresh";
import { PageBody, TopBar } from "@/components/Crumbs";
import { Replay } from "@/components/Replay";
import { StatusBadge } from "@/components/StatusBadge";
import { getEpisode, getExperiment, getProject, getProjectExperiments, getVersions } from "@/lib/api/queries";
import { api, getArtifact } from "@/lib/api/server";
import { beliefTrack, describeDivergence, describeReveal } from "@/lib/belief";
import { type EndState, runEndState } from "@/lib/endstate";
import { formatDate, formatMetric, shortId } from "@/lib/format";
import { taskTitle } from "@/lib/labels";
import { poseTrackFromLog } from "@/lib/poses";
import { pickRaceExperiments, raceQuery } from "@/lib/race";
import { joinRun } from "@/lib/run";
import { groupBySuite, suiteSlug } from "@/lib/suites";

export const metadata: Metadata = { title: "Episode replay" };

const METRICS: [string, string][] = [
  ["tool_calls", "tool calls"],
  ["model_calls", "model calls"],
  ["prompt_tokens", "prompt tokens"],
  ["verifier_rounds", "verifier rounds"],
  ["blocked_actions", "blocked"],
  ["seconds", "seconds"],
];

export default async function EpisodePage({ params }: PageProps<"/episodes/[episodeId]">) {
  const { episodeId } = await params;
  const client = await api();
  const ep = await getEpisode(episodeId);
  const [experiment, trace, log] = await Promise.all([
    getExperiment(ep.experiment_id),
    ep.trace_uri ? getArtifact(client, episodeId, "trace") : null,
    ep.episode_log_uri ? getArtifact(client, episodeId, "episode_log") : null,
  ]);
  const [project, versions, siblings] = await Promise.all([
    getProject(experiment.project_id),
    getVersions(experiment.project_id),
    getProjectExperiments(experiment.project_id),
  ]);
  // race this episode's scene: this experiment in lane A, the newest run of the suite's other harnesses beside it
  const suite = versions.suites.find((v) => v.id === experiment.suite_version_id);
  const group = suite ? groupBySuite(siblings, versions.suites).find((g) => g.name === suite.suite_name) : undefined;
  const others = group ? pickRaceExperiments(group.experiments.filter((x) => x.agent_version_id !== experiment.agent_version_id), [], 3) : [];
  const raceHref = suite
    ? `/projects/${project.id}/suites/${suiteSlug(suite.suite_name)}/race${raceQuery({
      task: ep.task_key, seed: ep.seed, repeat: ep.repeat_index, experiments: [experiment.id, ...others.map((x) => x.id)],
    })}`
    : null;
  const run = joinRun(trace, log);
  // Poses are parsed and downsampled here, so the client gets a compact track instead of the raw log.
  const poses = log ? poseTrackFromLog(log, run.steps.map((s) => s.step)) : null;
  const belief = beliefTrack(run);
  const s = run.start;
  const m = ep.metrics ?? {};
  const fingerprint = (run.header?.fingerprint ?? (m.fingerprint as Record<string, string> | undefined)) || {};
  const verdictContradicts = run.lastVerdict !== null && ep.success !== null && run.lastVerdict.passed !== ep.success;
  const scoredStep = run.scored?.after ?? run.steps[run.steps.length - 1]?.step;
  // Only an episode with nothing to replay yet refreshes itself: once the replay is up, a refresh must not reset it.
  const waiting = trace === null && log === null && (ep.status === "queued" || ep.status === "running");

  return (
    <>
      <TopBar
        crumbs={[
          { href: `/projects/${project.id}`, label: project.name },
          { href: `/experiments/${experiment.id}`, label: experiment.name ?? shortId(experiment.id) },
          { label: `${ep.task_key} · seed ${ep.seed} · r${ep.repeat_index}` },
        ]}
      >
        {raceHref && (
          <Link className="btn text-xs" href={raceHref} title="the same task and seed under every harness of this suite">
            Race other harnesses
          </Link>
        )}
        <AutoRefresh active={waiting} seconds={5} />
        <StatusBadge status={ep.status} />
      </TopBar>
      <PageBody wide>
        <header className="flex flex-col gap-3">
          <p className="eyebrow">
            Episode · {ep.task_key} · seed {ep.seed} · repeat {ep.repeat_index}
          </p>
          <h1 className="text-[22px] leading-tight font-semibold tracking-[-0.015em]">{taskTitle(ep.task_key, s?.goal)}</h1>
          {s?.goal && s.goal !== taskTitle(ep.task_key, s.goal) && (
            <p className="-mt-1.5 text-[13px] text-muted"><span className="font-mono text-[11px] text-faint">prompt</span> {s.goal}</p>
          )}
          <div className="flex flex-wrap items-center gap-1.5">
            {s && <span className="chip">mode {s.mode}</span>}
            {s?.model && <span className="chip">{s.model}</span>}
            {s && <span className="chip">slip {s.slip}{s.slip_mode ? ` · ${s.slip_mode}` : ""}</span>}
            {run.header?.perception && <span className="chip">perception {run.header.perception}</span>}
            {(run.header?.mujoco ?? s?.mujoco) && <span className="chip">MuJoCo {run.header?.mujoco ?? s?.mujoco}</span>}
            {poses && <span className="chip">3D · {poses.times.length} frames</span>}
          </div>
        </header>

        <Verdict
          status={ep.status}
          success={ep.success}
          error={ep.error}
          scoredStep={scoredStep}
          divergences={belief.atScored.map((d) => ({ step: d.step, text: describeDivergence(d) }))}
          revealed={belief.revealed.map((d) => ({ step: d.step, text: describeReveal(d) }))}
          verifier={run.lastVerdict}
          verdictContradicts={verdictContradicts}
          final={run.done?.final ?? null}
          end={runEndState(run)}
        />

        <dl className="grid grid-cols-3 gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-6">
          {METRICS.map(([k, label]) => (
            <div key={k} className="bg-panel px-4 py-2.5">
              <dt className="text-[11px] text-muted">{label}</dt>
              <dd className={`font-mono text-[15px] tabular-nums ${k === "blocked_actions" && Number(m[k]) > 0 ? "text-bad" : ""}`}>
                {formatMetric(m[k])}
              </dd>
            </div>
          ))}
        </dl>

        {run.warnings.length > 0 && (
          <ul className="rounded-xl border border-warn/40 px-4 py-2 font-mono text-xs text-warn">
            {run.warnings.map((w) => (
              <li key={w}>⚠ {w}</li>
            ))}
          </ul>
        )}

        {trace === null && log === null ? (
          <div className="pane grid place-items-center gap-1 px-6 py-16 text-center">
            <p className="text-[15px] font-medium">{waiting ? "Nothing to replay yet" : "Nothing to replay"}</p>
            <p className="max-w-md text-sm text-muted">
              {waiting
                ? `This episode is ${ep.status}. Its trace and episode log are uploaded when it finishes; this page checks every few seconds until then.`
                : ep.status === "error"
                  ? "The episode errored before it uploaded a trace or an episode log, so there is no run to step through."
                  : "No trace or episode log was uploaded for this episode."}
            </p>
          </div>
        ) : (
          <Replay run={run} poses={poses} />
        )}

        <footer className="meta flex flex-col gap-1 border-t border-line pt-4">
          <span>
            {Object.keys(fingerprint).length > 0 && `fingerprint ${Object.entries(fingerprint).map(([k, v]) => `${k}=${v}`).join(" ")} · `}
            attempt {ep.attempts}
            {ep.started_at && ` · started ${formatDate(ep.started_at)}`}
            {ep.finished_at && ` · finished ${formatDate(ep.finished_at)}`}
          </span>
          <span>episode {ep.id}</span>
        </footer>
      </PageBody>
    </>
  );
}

function Verdict({ status, success, error, scoredStep, divergences, revealed, verifier, verdictContradicts, final, end }: {
  revealed: { step: number; text: string }[];
  end: EndState | null;
  status: string;
  success: boolean | null;
  error: string | null;
  scoredStep: number | undefined;
  divergences: { step: number; text: string }[];
  verifier: { passed: boolean; reason: string } | null;
  verdictContradicts: boolean;
  final: string | null;
}) {
  if (status === "error") {
    return (
      <section className="rounded-xl border border-error/40 bg-panel px-5 py-4">
        <p className="flex items-center gap-2 font-medium"><span className="size-2 rounded-full bg-error" />No result: the episode errored</p>
        {error && <p className="mt-1 font-mono text-xs text-fg-2">{error}</p>}
        <p className="mt-1 text-xs text-muted">Errored episodes are excluded from the scored count.</p>
      </section>
    );
  }
  if (success === null) return null;
  const tone = success ? "border-good/40" : "border-bad/45";
  return (
    <section className={`relative overflow-hidden rounded-xl border bg-panel px-5 py-4 ${tone}`}>
      <span aria-hidden className={`absolute inset-y-0 left-0 w-1 ${success ? "bg-good" : "bg-bad"}`} />
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="text-[15px] font-semibold">
          {success ? "Succeeded" : "Failed"}
          <span className="text-sm font-normal text-muted">
            {" "}· scored from the environment&apos;s truth at step {scoredStep}, not from the agent&apos;s claim
          </span>
        </h2>
      </div>
      {!success && end && (
        <p className="mt-2 text-sm text-fg-2">
          <span className="font-medium text-fg">At the end:</span> in the tote {end.inTray.length ? end.inTray.join(", ") : "nothing"}
          {end.knockedOver.length > 0 && <> · <span className="text-bad">knocked over {end.knockedOver.join(", ")}</span></>}
          {" "}· {end.reported ? <>reported infeasible: “{end.reported}”</> : "nothing reported infeasible"}
        </p>
      )}
      {!success && divergences.length > 0 && (
        <div className="mt-2 flex flex-col gap-1">
          <p className="text-sm font-medium text-fg">Why: the agent&apos;s belief diverged from the truth</p>
          {divergences.map((d) => (
            <p key={d.text} className="text-sm text-fg-2">
              {d.text}{" "}
              <Link href={`#step-${d.step}`} className="link whitespace-nowrap">Jump to step {d.step} →</Link>
            </p>
          ))}
          {final && <p className="mt-1 text-xs text-muted">The agent finished saying: “{final}”</p>}
        </div>
      )}
      {!success && divergences.length === 0 && (
        <p className="mt-2 text-sm text-fg-2">
          The agent&apos;s belief matched the truth when it was scored, so it knew the scene: the failure is in what it
          chose to do (or not do), not in what it saw.
          {final && <span className="mt-1 block text-xs text-muted">The agent finished saying: “{final}”</span>}
        </p>
      )}
      {revealed.length > 0 && (
        <div className="mt-2 flex flex-col gap-1">
          <p className="text-sm font-medium text-fg">
            {success ? "Recovered: the world changed behind the agent's back, and a read caught it" : "A read caught a change the agent had missed"}
          </p>
          {revealed.map((d) => (
            <p key={d.text} className="text-sm text-fg-2">
              {d.text}{" "}
              <Link href={`#step-${d.step}`} className="link whitespace-nowrap">Jump to step {d.step} →</Link>
            </p>
          ))}
        </div>
      )}
      {verifier && (
        <p className={`mt-2 text-xs ${verdictContradicts ? "text-bad" : "text-muted"}`}>
          Verifier {verifier.passed ? "passed" : "failed"}: {verifier.reason}
          {verdictContradicts && " — contradicts the eval check"}
        </p>
      )}
    </section>
  );
}
