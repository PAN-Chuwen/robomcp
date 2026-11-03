# Development

Active work only; direction and order in `docs/roadmap.md` (details: `scenarios-plan.md`, `platform-plan.md`).

## Roadmap step 1 leftovers

- [ ] Reachability map per model hash for the scene generator (step 3); the gate keeps its box, IK refuses the rest
- [ ] Clutter generator: keep random items clear of the cup and the box, not only of the scenario item (hidden seed 18: a box beside the cup; world_model's picks were blocked 4 times, hierarchical failed too)
- [ ] Web: show failure codes and arm contacts on the episode page (metrics are in the API already)

## Roadmap steps 2-3: perception and kitting

- [ ] kitting-hard does not separate the harnesses at n = 20 (verify / plan 20/20, hierarchical 19/20, bare and
      closed-loop 18/20, orchestrator 17/20): more seeds, a tighter tool budget, or a weaker model
- [ ] Orchestrator spends the most tokens (94k / episode) for no reliability gain; look at when it calls
      inspect_image and whether the vision answer changes any decision

- [ ] Wrist camera on the SO-101 camera mount; re-detect before closing the gripper
- [ ] `vlm-point-depth` perception mode (the model points in the image, depth lifts it); log the points so replay
      does not call the model again
- [ ] Detection uncertainty in observations (visible fraction is there; no positional uncertainty yet)
- [ ] Kitting: place_in_tray picks slots by clearance only; it ignores item heights (a 5 cm can next to a cube)

## Harness strategies (research 2026-11-02)

- [ ] Look-ahead in a simulator copy (Embodied Tree of Thoughts, arXiv 2512.08188): a `simulate(actions)` tool on a
      scratch MjData built from perceived state (not truth), K candidate plans, best one executed
- [ ] Lessons across tasks: learn on one task set (e.g. kitting), test on another (clutter); the clutter result
      (note 48) only shows transfer across seeds of the same tasks
- [ ] Harness plugins, follow-ups: split the dsh plugin into todo / delegate / goal rounds / compaction (its prompt note
      describes them together); make frozen lessons a before_loop plugin instead of `_with_memory` calls in every
      skeleton; let the skeletons take `Run` instead of (harness, robot, tools, goal, scene, res)
- [ ] Agent skill library (the Claude Code sense, harness side, above the tools): each skill a name + description
      the model always sees and a body (procedure, optionally a code macro over the tools) loaded on demand; frozen
      in the agent version like lessons. Seed it from successful `code`-harness programs (Voyager / ASI) and compare
      with text lessons on reliability and tokens
- [ ] `Task` has no perception setting: eval defaults to oracle, so drawer_hidden / deep_bin / restock see hidden
      items; give tasks a required camera mode before LLM evals on the cell
- [ ] `executor_model` experiment: strong planner, weak executor (flash-lite) on kitting-hard and clutter
- [ ] dsh on DeepSeek's own model (V4.1-Flash, thinking mode): `llm.py` must send `thinking` and pass
      `reasoning_content` back with tool calls; our DeepSeek default `deepseek-chat` was scheduled for removal
      on 2026-07-24 (unverified whether it still answers)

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
- [ ] Replay: frames / video once workers store them; link the eval check's before/after scenes side by side
- [ ] Experiment list: server-side pagination (the page asks for the API's maximum of 200); episode filters by task
      and seed (needs API query parameters)
- [ ] Start experiments from the UI (suite version × agent version × seeds × repeats)
- [ ] CI job for packages/web: `npm ci && npm test && npm run lint && npm run typecheck && npm run build`, plus a
      route-handler test for sign-in against a stubbed API

## Deferred: two arms (single-arm work comes first)

The two-arm cell, its tools and the coordination skeletons (central_critique, dialog, dag; central is classic + the
two_arm plugin) stay in the code and in the tests, but are not developed further for now. Open items for later:

- [ ] Layer leak: `agent/coordination.py` imports `ARM_BASES` / `ARM_FACING` from `robot/layouts.py`, so the harness
      knows the cell's geometry from code instead of through MCP. Report arm bases in the scene (or reset result) and
      read them there; this changes observations, so check old two-arm logs still replay
- [ ] Coordination: `lens_conflict` and dag check target points only; two arms sweeping across their fronts at once
      still collide (two_orders, up to 90 N)
- [ ] Multi-arm episode logs: a call returns one step late when another job runs in that tick; `poses` / `events`
      per record cover both arms (web timeline would misattribute motion)
- [ ] Soap in the cell gets flung off the table in 4/8 restock seeds (low-friction contact artefact)
