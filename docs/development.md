# Development

Active work only; direction and order in `docs/roadmap.md` (details: `scenarios-plan.md`, `platform-plan.md`).

## Roadmap step 1 leftovers

- [ ] Reachability map per model hash for the scene generator (step 3); the gate keeps its box, IK refuses the rest
- [ ] Web: show failure codes and arm contacts on the episode page (metrics are in the API already)

## Roadmap steps 2-3: perception and kitting

- [ ] Wrist camera on the SO-101 camera mount; re-detect before closing the gripper
- [ ] `vlm-point-depth` perception mode (the model points in the image, depth lifts it); log the points so replay
      does not call the model again
- [ ] Detection uncertainty in observations (visible fraction is there; no positional uncertainty yet)
- [ ] Kitting: place_in_tray picks slots by clearance only; it ignores item heights (a 5 cm can next to a cube)
- [ ] Kitting: the soap sometimes reads as already in the tote under colour perception (1 of 8 seeds); find out why
- [ ] place(): the held-object offset correction can produce an absurd target (578 mm away) when the grip is odd;
      bound the offset (a held item is within ~3 cm of the tip) or skip the correction
- [ ] Kitting is too easy for gemini-flash in bare mode (15/15): harder variants (sensor error, more items than the
      tote holds, tighter turn budget, more seeds) so the harness axes separate
- [ ] Verifier trusts the executor's prose: it passed an order whose infeasible part was explained but never
      reported; give the verifier the report_infeasible status (and failure codes) as facts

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
