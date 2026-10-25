# Development

Active work only; direction and order in `docs/roadmap.md` (details: `scenarios-plan.md`, `platform-plan.md`).

## Scenarios, phase A (from `scenarios-plan.md`)

- [ ] Contact monitor per skill (arm vs table / tray / obstacles / other objects, steps + peak force): truth gets
      bodies, observation gets joint tracking error and stall
- [ ] Failure codes on skill results (`grasp_missed`, `blocked`, `unreachable`, `ik_residual`, `dropped`,
      `gate_blocked`); a stalled approach must not report `grasp missed`
- [ ] IK accepts up to 10 mm residual while the grasp budget is 6 mm: tighten to ≤ 4 mm or re-seed, rerun
      `probe_grasp.py`
- [ ] Reachability map per model hash; safety gate and scene generator use it instead of the `WORKSPACE` box
- [ ] Episode metrics: collision steps, peak force, path length, sim time, tokens; then rerun the eval (ideal and
      delayed slip)

## Roadmap step 2: perception from cameras

- [ ] Wrist camera on the SO-101 camera mount; look pose that parks the arm out of the top camera's view
- [ ] Perception modes `seg-depth`, `colour-depth`, `vlm-point-depth` behind `Perception`; sensor perturbations
      (depth noise, extrinsic offset, resolution) in experiment `Perturbations`
- [ ] Observations as detections (label, position, uncertainty, seen-at step, visible fraction); skills re-detect
      with the wrist camera before closing; oracle only as an upper-bound mode
- [ ] Rerun the eval per perception mode and record what perception alone costs

## M1: platform skeleton

- [ ] Postgres row-level security on every tenant table (`org_id = current_setting('app.org_id')`), with the API
      connecting as a non-owner role and setting `app.org_id` per transaction
- [ ] Enforce roles (owner / admin / member) and add API-key management endpoints (list, create, revoke)
- [ ] Episode fingerprint columns (image digest + the episode log's `fingerprint`: model / code hash, MuJoCo version)
- [ ] Experiment cancellation; worker aborts the runner when its heartbeat reports a lost claim (it currently
      finishes the episode and drops the result)
- [ ] Split into the planned `packages/{env,harness,api,worker,web}` layout (API and worker share one package now)
- [ ] Worker container image + compose service; CI job running `make test` against a Postgres service
- [ ] Presigned URLs for `trace_uri` / `episode_log_uri` on episode reads, so the web app can open replays

## M2: web app

- [ ] GitHub OAuth sign-in with organisations and roles, replacing API-key sign-in; then the cookie should carry a
      server-side session id (or a sealed token) instead of the raw API key it holds now
- [ ] Session cookie `secure` follows the request protocol; behind a TLS-terminating proxy, trust `X-Forwarded-Proto`
      or force `secure` in production
- [ ] Comparison: list the discordant pairs with both episode ids (needs an API endpoint), so each piece of evidence
      links to its two replays
- [ ] Replay: carry the agent's last observation forward as its belief and diff that against later truth; per-step
      diffs cannot show the delayed slip, because the episode log records truth at the same instant as the
      (still correct) observation and the cube only slips afterwards
- [ ] Replay: frames / video once workers store them; link the eval check's before/after scenes side by side
- [ ] Experiment list: server-side pagination (the page asks for the API's maximum of 200); episode filters by task
      and seed (needs API query parameters)
- [ ] Start experiments from the UI (suite version × agent version × seeds × repeats)
- [ ] CI job for packages/web: `npm ci && npm test && npm run lint && npm run typecheck && npm run build`, plus a
      route-handler test for sign-in against a stubbed API
