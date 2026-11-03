# RoboMCP

SO-101 robot arm in MuJoCo tabletop scenes (tabletop, kitting, clutter), exposed to LLM agents as MCP tools, plus hand-written agent harnesses (bare / verify / plan presets and five architectures) and an eval platform that compares harness designs.

## Architecture

```
robomcp/
├── pyproject.toml / uv.lock        # uv workspace root (members: packages/*, except web); entry points robomcp-server,
│                                   #   robomcp-agent
├── docker-compose.yml              # dev services: Postgres 16 (host :5442), MinIO (host :9010, console :9011)
├── .env.example                    # copy to .env: compose credentials, ROBOMCP_DATABASE_URL, queue timings
├── Makefile                        # make dev | services | migrate | api | worker | web | test | test-unit | down
├── typings/mujoco/                 # stubgen-generated stubs for MuJoCo's compiled bindings (pyright);
│                                   #   regenerate command in typings/mujoco/__init__.pyi
├── examples/
│   ├── loop_before_function_calling.py   # agent loop with regex-parsed text actions (offline demo)
│   └── loop_with_function_calling.py     # same loop with structured tool calls
├── docs/                           # roadmap.md, platform-plan.md, scenarios-plan.md, development.md,
│                                   #   engineering-notes.md
├── scripts/probe_*.py              # measured mechanisms: grasp tolerance, camera, gripper signal,
│                                   #   obstacle contacts, cloth cost and pinch, camera depth estimation,
│                                   #   grasp slip (friction / mass / speed), kitting failure rates, a box behind / a cup over an item
├── tests/
│   ├── test_architectures.py       # code, dsh, hierarchical and world_model driven by a scripted model
│   ├── test_harness_plugins.py     # reobserve, recovery, verify, plan, state tracker, thinking tools, delegate; which
│   │                               #   plugins a skeleton runs (config errors)
│   ├── test_cell_tasks.py          # relay / relay_slip / tower / two_orders / contested: scripted solutions per seed,
│                                   #   one arm alone fails, layouts by reach region
│   ├── test_cell_tasks_mcp.py      # the 8 cell tasks solved over MCP by scripted clients (5 seeds each), layouts
│                                   #   from reset_scene, harness passes scene + scenario, bit-exact replays, two agents
│                                   #   sharing the drawer
│   ├── test_cell_tools.py          # place_on / weigh / grip_handle / pull / release / rake / tray as MCP tools: failure
│                                   #   codes, run_parallel weighing, pull gate, single-arm tool list unchanged
│   ├── test_clutter.py             # a cup hides an item until lifted; a box behind an item must be moved first
│   ├── test_coordination.py        # central / central_critique / dialog / dag driven by scripted models on the relay
│                                   #   cell: success, recovery from a slid cube, lens checks, dag overlap vs a chain
│   ├── test_hard_tasks.py          # weights / rake / drawer / hanoi / deep bin / restock cells: scripted policies per
│                                   #   seed succeed, naive ones fail; place_on at level 4
│   ├── test_kitting.py             # cluttered layouts, orders checked from truth, infeasible needs a report
│   ├── test_multi_arm.py           # two-arm cell: per-arm IK reach, scheduler (simultaneous, deterministic,
│                                   #   arm_busy), handover through the lens, arm-arm contacts
│   ├── test_multi_arm_server.py    # MCP tools on the cell: lockstep clock and agent groups, wait, run_parallel,
│                                   #   rejected calls, gate per arm, replay with delayed slips, harness batching
│   ├── test_memory.py              # memory option: lessons in each architecture's prompts (none: unchanged);
│                                   #   distil filter, consolidate merge / fallback, learn loop provenance
│   ├── test_perception.py          # camera estimates, hidden objects absent, seeded sensor error
│   ├── test_replay.py              # replay reproduces scripted runs (also noisy camera), flags divergence
│   ├── test_scene_export.py        # 3D replay geometry covers every logged body
│   ├── test_safety.py              # gate blocks unsafe coordinates before anything moves
│   ├── test_sim.py                 # grasp signal, failure codes, stall detection, IK budget, contacts
│   └── test_tools_catalogue.py     # the catalogue and the served MCP tools agree (names, arguments, arm, gate)
└── src/robomcp/                    # four layers; the MCP boundary sits between robot/ (below) and agent/ (above)
    ├── robot/                      # BELOW MCP, the robot side. A real SO-101 replaces only sim/; the rest stays
    │   ├── sim/                    # MuJoCo stand-in for the hardware: TabletopSim in layers (each calls only those below)
    │   │   ├── types.py            #   Arm (prefix, base pose, addresses; to_local / radial / polar), Job, ObjectState,
    │   │   │                       #   Container, Drawer, SkillError, arm constants, SCENES (tabletop | kitting | clutter |
    │   │   │                       #   cell | cell_weights | cell_rake | cell_drawer | cell_hanoi | cell_bin | cell_restock
    │   │   │                       #   | cell_tower | cell_orders | cell_contested)
    │   │   ├── world.py            #   World: state, arms / trays / drawers found by name, reset, observe vs truth, task
    │   │   │                       #   rules, contact monitor (arm-arm too), pose track, rendering, live frames, pacing,
    │   │   │                       #   physics stepping (_drive)
    │   │   ├── control.py          #   Control: mink IK in the arm's frame, joint moves with stall detection, gripper
    │   │   ├── scheduler.py        #   Scheduler: lockstep clock for several arms (start / advance, Job)
    │   │   ├── disturbances.py     #   Disturbances: slip (immediate | delayed), co-worker, slide_back
    │   │   └── tabletop.py         #   TabletopSim: all layers + a synchronous call per primitive (pick, place_in_tray, …)
    │   ├── primitives/             # motion primitives: the deterministic controllers behind the motion tools, each a step
    │   │   │                       #   generator fn(sim, arm, *args) (PRIMITIVES registry; WHILE_GRIPPING_HANDLE)
    │   │   ├── motion.py           # move_to, set_gripper, go_home, look_pose
    │   │   ├── pick_place.py       # pick, place, place_in_tray, place_on; cell rules (shifted grasp, carry clear of the
    │   │   │                       #   tallest item, adaptive stack hover)
    │   │   ├── weigh.py            # load from joint torques
    │   │   ├── drawer.py           # grip_handle, pull, release
    │   │   └── rake.py             # pull an out-of-reach item in with the rake
    │   ├── perception.py           # Perception seam: oracle | seg-depth | colour-depth (top RGB-D camera)
    │   ├── safety.py               # deterministic gate on move_to / place_at coordinates and pull length (its own GATED_TOOLS)
    │   ├── layouts.py              # seeded layouts for the cell* scenes (pure functions of a Random); reach regions
    │   │                           #   (private, in_lens), relay staging spots, handover spots
    │   └── model/                  # SO-101 MJCF + STL meshes (MuJoCo Menagerie, Apache-2.0); scene.xml
    │                               #   (three cubes, tray), kitting.xml (cubes, can, soap, walled tote), clutter.xml
    │                               #   (kitting + a tall box that blocks the jaw, an upside-down cup that hides an item),
    │                               #   cell_base.xml (included by every cell*.xml: two SO-101 attached as a_ / b_ facing
    │                               #   each other 0.55 m apart, table, top camera), cell.xml (cubes in A's region,
    │                               #   tote in B's), cell_weights.xml (look-alike 20 g / 100 g cubes, tote_a, tote_b),
    │                               #   cell_rake.xml (cube out of reach, rake on a rack), cell_drawer.xml (spring
    │                               #   drawer with a cube inside, tote in B's region), cell_hanoi.xml (34 / 28 / 22 mm
    │                               #   blocks, pegs marked on the table), cell_bin.xml (three cubes in a deep channel),
    │                               #   cell_restock.xml (drawer, cup over an item, look-alike weights, soap, two totes),
    │                               #   cell_tower.xml (two cubes per side, a build mark in the lens), cell_orders.xml
    │                               #   (tote_a / tote_b, cubes, can, soap, cup), cell_contested.xml (9 cm tray in the lens)
    ├── server/                     # THE MCP BOUNDARY (`python -m robomcp.server`, stdio); __init__ imports nothing
    │   ├── app.py                  # MCPServer + the 22 async tool functions (each one's signature = its MCP schema),
    │   │                           #   reset_scene (layout from robot.layouts.reset_layout), recording; `env`
    │   ├── env.py                  # Env: the simulator, its Clock and the episode log in one object (tests and replay
    │   │                           #   swap env.sim / env.clock / env.episode)
    │   ├── clock.py                # Clock(env): lockstep clock for several arms (agent groups, rounds, ticks), how one
    │   │                           #   call runs (catalogue args, safety gate, start / end step); one-arm sync path
    │   ├── episode_log.py          # EpisodeLog(path, sim): observation + truth + poses + events per call;
    │   │                           #   environment_fingerprint (ENV_SOURCES: robot/**, server/**)
    │   └── tools.py                # tool catalogue: every MCP tool, its motion primitive and arguments, two-arm only?,
    │                               #   takes `arm`? Read by the clock and the harness; light (no simulator)
    ├── agent/                      # ABOVE MCP: model + harness = the agent; talks to the robot only through MCP tools
    │   ├── llm.py                  # OpenAI-compatible client (DeepSeek / Gemini), token + cache accounting
    │   ├── harness.py              # Harness = model + harness (the agent): run an episode, _call (step numbers), traces;
    │   │                           #   config axes, presets, SUPPORTS (which plugins a skeleton runs), memory option
    │   ├── loop.py                 # Run (one episode as plugins see it) + tool_loop: the executor loop, the only agent,
    │   │                           #   with hook points before_model / after_tool / before_done
    │   ├── plugins/                # code attached to the loop's hooks (+ before_loop / after_loop), switchable:
    │   │                           #   recovery, planning, reobserve, verify (the axes); state_tracker (closed_loop),
    │   │                           #   thinking_tools (orchestrator), dsh (todo, delegate, goal rounds, compaction),
    │   │                           #   two_arm (central)
    │   ├── skeletons/              # the loop's shape, one file each (SKELETONS): classic, hierarchical, code,
    │   │                           #   world_model, central_critique, dialog, dag
    │   ├── prompts.py              # every prompt (and the recovery hints) in one place
    │   ├── observation.py          # parse_json, scene_of, brief, trays_in, unmet: reading replies and tool results
    │   ├── coordination.py         # what the two-arm skeletons share: reach / lens geometry, check_action,
    │   │                           #   lens_conflict, execute (a wave as one run_parallel), History
    │   └── memory.py               # lessons across episodes: distil (from failures, with truth in hindsight),
    │                               #   screen (no coordinates / seeds / object names), consolidate (≤ 12), learn loop
    ├── eval/                       # tasks, scoring from truth, replay, 3D export
    │   ├── tasks.py                # eval tasks with scene-based success checks; each names its scene and
    │   │                           #   scenario (items pre-placed in the tote, a co-worker who unpacks one); select()
    │   ├── tasks_cell.py           # two-arm collaboration tasks (relay, relay_slip, tower, two_orders, contested),
    │   │                           #   registered into tasks.TASKS
    │   ├── replay.py               # re-run an episode log on a fresh sim (several arms: one task per agent group
    │   │                           #   through the clock), compare each step (scene, ok / message / error, grams,
    │   │                           #   run_parallel results) and its start / end step, write viewer
    │   ├── replay.html             # static replay viewer (frames + timeline + per-step check)
    │   └── scene_export.py         # visual geometry (scene.json + meshes.bin) for the web 3D replay
    └── apps/                       # entry points
        ├── cli.py                  # robomcp-agent run | eval | learn | replay | console
        ├── console.py              # web console server (MJPEG stream, events, POST /run)
        └── console.html            # console page
packages/
├── platform/                       # robomcp-platform: SaaS backend (M1 skeleton)
│   ├── pyproject.toml              # entry points robomcp-platform (admin CLI), robomcp-worker
│   ├── alembic.ini                 # migrations; file names YYYYMMDD_HHMMSS_slug
│   ├── src/robomcp_platform/
│   │   ├── config.py               # Settings (pydantic-settings, ROBOMCP_* env / .env)
│   │   ├── db.py                   # engine + sessionmaker factories
│   │   ├── models.py               # tenant tables; composite (org_id, id) FKs; status enums as CHECKs
│   │   ├── migrations/             # Alembic env + versions/ (initial schema + immutability trigger)
│   │   ├── security.py             # API keys: rmcp_ + 256-bit secret, stored as SHA-256 + display prefix
│   │   ├── hashing.py              # canonical-JSON content hashes for suite / agent versions
│   │   ├── stats.py                # Wilson score interval
│   │   ├── tenancy.py              # create org + owner + key, issue keys
│   │   ├── queue.py                # Postgres job queue: expand, claim (SKIP LOCKED), heartbeat, complete,
│   │   │                           #   fail, reap stale heartbeats
│   │   ├── results.py              # experiment aggregates (overall + per task)
│   │   ├── runner.py               # EpisodeSpec / EpisodeResult / EpisodeRunner; HarnessRunner runs the robomcp
│   │   │                           #   harness, scores from episode-log truth, uploads trace + episode log
│   │   ├── storage.py              # artifact store: S3/MinIO (path-style) or local directory
│   │   ├── worker.py               # robomcp-worker loop (runner on main thread, heartbeat thread)
│   │   ├── cli.py                  # robomcp-platform bootstrap | create-api-key
│   │   └── api/                    # FastAPI: app.py (factory), deps.py (session, bearer auth),
│   │                               #   schemas.py, routes.py (/v1)
│   └── tests/
│       ├── unit/                   # Wilson interval, key hashing (no DB)
│       └── integration/            # throwaway DB per session; tenancy, queue, experiments, migrations;
│                                   #   fakes.py: FakeRunner, ScriptedLLM (drives the real harness offline)
└── web/                            # robomcp-web: Next.js 16 (App Router) + TypeScript + Tailwind 4; BFF over the API
    ├── AGENTS.md                   # Next.js 16 agent rules (written by `next dev`; read node_modules/next/dist/docs)
    ├── scripts/gen-api.sh          # npm run gen:api: OpenAPI from create_app() → src/lib/api/{openapi.json,schema.d.ts}
    ├── scripts/screenshots.mjs     # npm run screenshots: capture pages at desktop / phone, dark / light (playwright-core,
    │                               #   WebGL via SwiftShader); dev key or sign-in; EPISODE_URL / ONLY to narrow
    ├── public/model/               # gitignored: scene.json + meshes.bin for the 3D replay (npm run gen:model, run by predev)
    └── src/
        ├── proxy.ts                # no session cookie → /sign-in?next=…
        ├── app/                    # / (projects), projects/[projectId] (grouped by suite), projects/[projectId]/suites/
        │                           #   [suiteName] (+ /race), experiments/[experimentId], compare,
        │                           #   episodes/[episodeId] (replay), sign-in; auth/sign-in + auth/sign-out route handlers;
        │                           #   loading / not-found / error; icon.svg
        │   └── @sidebar/           # parallel-route slot mirroring the pages: resolves the current project server-side
        ├── components/
        │   ├── Sidebar.tsx, Crumbs.tsx (TopBar, PageBody), Logo.tsx, StatusBadge.tsx, AutoRefresh.tsx, Skeletons.tsx
        │   ├── ForestPlot.tsx      # rate + Wilson 95% on one shared axis (HTML, percent-positioned)
        │   ├── OutcomeGrid.tsx, PassKCurve.tsx, StatusBar.tsx, ExperimentTable.tsx (forest of experiments, tick two)
        │   ├── Replay.tsx          # playback clock, scrubber, belief panel, agent timeline; 3D hero or top-down
        │   ├── Race.tsx            # up to 4 lanes of one (task, seed) on a shared clock; outcome when a lane ends
        │   ├── CostChart.tsx       # reliability vs mean tokens per harness, Wilson whiskers, Pareto front
        │   ├── browser.ts          # useDark, hasWebGL
        │   ├── SceneView.tsx       # top-down SVG: truth, trails, belief ghosts
        │   └── replay3d/           # Scene3D.tsx (react-three-fiber, loaded with ssr: false; `lite`: render on demand,
        │                           #   capped dpr, for multi-canvas pages), buildModel.ts (merged geometry, cached per scene)
        └── lib/
            ├── api/                # schema.d.ts (generated), server.ts (openapi-fetch client, key from cookie, unwrap),
            │                       #   queries.ts (per-request cached reads)
            ├── run.ts              # parse trace v3 + episode log, join by step (incl. subtask / check / reflect / think /
            │                       #   reobserve events of the newer harnesses)
            ├── events.ts           # agent-timeline view of each trace event; subtask attempts and their checks
            ├── camera.ts           # 3D framing: bodies' bounding spheres swept over the pose track, fit to the view
            ├── diff.ts             # observation vs truth per step (>1 mm, in_tray, holding, blocked)
            ├── belief.ts           # belief carry-forward: last observation a model read vs later truth; divergences,
            │                       #   reveals (a verifier read catching a slip)
            ├── poses.ts            # pose track: parse, downsample (server), playback clock, interpolation, TCP offset
            ├── timeline.ts         # scrubber spans sized by call duration, clock ↔ fraction
            ├── model.ts            # scene.json / meshes.bin parsing for the 3D replay
            ├── chart.ts, outcomes.ts, mosaic.ts, metrics.ts  # chart scales, outcome grid, 2×2 mosaic, metric summaries
            ├── suites.ts           # group by suite, harness rows, task matrix, reliability-vs-cost + Pareto front
            ├── race.ts             # race lanes, shared clock, lane selection, contested (task, seed)
            ├── labels.ts           # version labels, English task titles, fixed harness strings of older traces in English
            ├── interval.ts, scene-geometry.ts, compare.ts, format.ts, auth-helpers.ts
            └── *.test.ts, fixtures/  # vitest; fixtures: a bare-mode delayed slip (no poses), a plan-mode run with poses
```

Runtime output goes to `out/` (gitignored): `out/traces/*.jsonl`, `out/eval-*.json`, `out/traces/*.env.jsonl`, `out/live/frame.jpg`, `out/replays/<trace>/`.

## Tech stack

Python 3.12 + uv · MuJoCo 3 · mink (IK) · MCP Python SDK v2 (`MCPServer`, `input_schema`) · openai SDK against OpenAI-compatible endpoints · Pillow.
Platform: FastAPI · SQLAlchemy 2 + psycopg 3 · Alembic · pydantic-settings · Postgres 16 · MinIO (S3).
Web: Next.js 16 (App Router, Cache Components off) · React 19 · TypeScript · Tailwind 4 · openapi-typescript + openapi-fetch · vitest.

## Quick start

```bash
uv sync
uv run robomcp-server                                   # MCP server over stdio
uv run robomcp-agent run "把红色方块放进托盘" --mode plan --seed 1 --slip 0.5 --slip-mode delayed
uv run robomcp-agent eval --modes bare,verify,plan --seeds 1,2 [--slip 0.5 --slip-mode delayed]
uv run robomcp-agent learn --mode verify --tasks clutter --seeds 1-10 --perception colour-depth \
    --out out/memory/verify-clutter.json                # build a lesson bank; jq .agent_config gives the version config
uv run robomcp-agent replay out/traces/<run>.jsonl      # exit 1 if any step diverges from the log
uv run robomcp-agent console                            # http://127.0.0.1:8765
uv run pytest

# platform backend (packages/platform); needs Docker
cp .env.example .env
make dev                                                # compose up --wait, alembic upgrade head, API on :8000
uv run --package robomcp-platform robomcp-platform bootstrap --org-name Acme --org-slug acme --email you@example.com
make worker                                             # robomcp-worker: runs queued episodes with the harness (needs an LLM key)
make test                                               # unit + integration (creates/drops robomcp_test_<random>)

# web app (packages/web; Node 22+); needs the API running
make web                                                # npm install + next dev on :3000; sign in with an API key
cd packages/web && npm test && npm run lint && npm run typecheck && npm run build
npm run gen:api                                         # after changing API schemas: regenerate src/lib/api/schema.d.ts
```

API key: `DEEPSEEK_API_KEY` or `GEMINI_API_KEY` in `.env` (gitignored); on macOS the Gemini key can also come from the Keychain service `gemini-api-key`. `LLM_PROVIDER` / `LLM_MODEL` override the defaults.

## CLI / tool reference

- MCP tools: `get_scene`, `look`, `pick`, `place_in_tray` (`tray`: a tray / tote by name, empty = the first),
  `place_at`, `move_to`, `set_gripper`, `go_home`, `park` (arm upright at `LOOK_Q`), `wait` (let `seconds` of sim time
  pass, 0–60), cell skills `place_on(object_name)`, `weigh()` (answers `grams`), `grip_handle(drawer)`, `pull(dx, dy)`
  (gated: finite, at most 0.10 m), `release()`, `rake(object_name)`, `reset_scene` (`groups`: the arms each agent
  controls), `report_infeasible`, `end_agent`, `run_parallel` (several motion tools of one agent at the same step),
  `start_recording`, `save_recording`. Every motion tool and `get_scene` / `wait` / `report_infeasible` / `end_agent`
  take `arm` (default `a`); the full list with each tool's primitive and flags is `robomcp.server.tools.CATALOGUE`. Motion
  tools return `{ok, message, error, scene}`; `error` is a failure code
  (`SkillError` in `robot/sim/types.py`: `grasp_missed`, `blocked`, `unreachable`, … plus `gate_blocked`, and from the clock
  `invalid_args`, `unknown_arm`, `group_busy`, `agent_ended`, `reset`).
- Harness hides `look`, `start_recording`, `save_recording`, `reset_scene`, `end_agent`, `run_parallel` from the model
  (`HIDDEN_TOOLS`); `park` / `wait`, the cell tools (`server.tools.MULTI_ARM_TOOLS`) and the `arm` / `tray` arguments are
  shown only in scenes with several arms (the single-arm tool list is what it was). There, motion tool
  calls the model issues in one message go out as one `run_parallel`, and the harness calls `end_agent` when the
  model is done. `HarnessResult.sim_seconds` (eval rows, platform metric `sim_seconds`): the clock when the last call
  returned — makespan; thinking costs no sim time.
- Harness = one skeleton (`agent/skeletons/`) + plugins (`agent/plugins/`). bare / verify / plan / closed_loop /
  orchestrator / dsh / central are the classic skeleton with different plugins; a new switchable behaviour is a
  Plugin on the loop's hooks, not an `if` in a skeleton. Only `tool_loop` is an agent; planner, verifier, reflector,
  critic are single model calls. A plugin a skeleton cannot run (SUPPORTS) is a config error.
- Agent config (platform agent versions, `Harness(config=…)`): `mode` picks a preset (`bare` | `verify` | `plan` |
  `closed_loop` | `hierarchical` | `orchestrator` | `code` | `dsh` | `world_model` | `world_model_llm` | two arms:
  `central` | `central_critique` | `dialog` | `dag`; all but the first three set `harness`), and any axis overrides it: `policy` (`code` | `llm`, world_model only), `planning` (`none` | `upfront`), `verification` (`none` | `end`), `reobserve` (bool: read the
  scene again before accepting "done"), `recovery` (`free` | `guided`: hint per failure code). See `harness.AXES`.
  `executor_model` (a model name) runs the executor loop on a second model; planner, verifier and reflector stay on
  the main one. `memory` (`{"lessons": [str, …]}`, ≤ 12, each ≤ 300 chars) appends the lessons to every model-facing
  prompt except verifiers' (`harness.memory_note`; no lessons: prompts unchanged) and logs a `memory` trace event; the
  mode name stays the preset's. Frozen in the agent version, so its content hash pins the bank.
- `robomcp-agent learn --mode M --tasks <keys or scene> --seeds 1-10 --out F [--perception P --slip S --slip-mode D]`:
  runs seed by seed, every task per seed, with the bank as it stands; after each episode that failed or needed
  recovery it distils ≤ 2 lessons and consolidates; rewrites F after every episode (lessons with source episodes,
  per-episode outcome and usage, distillation usage apart, `agent_config` ready to POST as an agent version).
- Env read by the server: `ROBOMCP_SCENE` (`tabletop` | `kitting` | `clutter` | `cell` | `cell_weights` | `cell_rake` |
  `cell_drawer` | `cell_hanoi` | `cell_bin` | `cell_restock` | `cell_tower` | `cell_orders` | `cell_contested`: two
  arms; `reset_scene(seed)` lays `cell` and the `cell_*` task scenes out with `layouts.scene_layout`), `ROBOMCP_SETUP`
  (the task scenario's `setup` as JSON: `in_tray`, `cover`, `block`, `rules`, `slide_back`), `ROBOMCP_COWORKER_AFTER`, `ROBOMCP_PERCEPTION` (`oracle` | `seg-depth` |
  `colour-depth`), `ROBOMCP_DEPTH_NOISE_M`, `ROBOMCP_EXTRINSIC` (`dx,dy,dz,yaw_deg`), `ROBOMCP_LIVE_DIR` (write live
  frames + real-time pacing), `ROBOMCP_SLIP` (failure probability), `ROBOMCP_SLIP_MODE` (`immediate` | `delayed`).
  With a camera, `get_scene` first moves the arm to its look pose; hidden objects are absent from observations.
- Platform API (`Authorization: Bearer rmcp_…`, OpenAPI at `/docs`): `GET /healthz`, `GET /v1/me`,
  `POST|GET /v1/projects`, `POST /v1/projects/{id}/suites/{name}/versions` (201 new / 200 identical tasks),
  `POST /v1/projects/{id}/agent-versions` (201 / 200), `POST /v1/experiments` (expands tasks × seeds × repeats),
  `GET /v1/experiments/{id}` (status + successes / scored + Wilson 95%, per task),
  `GET /v1/experiments/{id}/episodes?status=&limit=&offset=`.
- Web pages: `/` projects · `/projects/{id}` experiments grouped by suite (tick two → comparison) ·
  `/projects/{id}/suites/{name}?runs=latest` harnesses on one suite (reliability vs cost, task × harness) ·
  `/projects/{id}/suites/{name}/race?task=&seed=&repeat=&e=…` up to 4 replays on one clock · `/experiments/{id}?status=&offset=`
  tallies, pass^k, episodes · `/compare?baseline=&candidate=` · `/episodes/{id}#step-N` replay · `/sign-in`;
  `POST /auth/sign-in` (validates the key with `GET /v1/me`, sets the cookie), `POST /auth/sign-out`.
  Env: `ROBOMCP_API_URL` (server side only); `ROBOMCP_DEV_API_KEY` in `packages/web/.env.local` skips sign-in
  outside production builds.
- Platform env: `ROBOMCP_DATABASE_URL`, `ROBOMCP_TEST_DATABASE_URL` (test server), `ROBOMCP_HEARTBEAT_INTERVAL_S`,
  `ROBOMCP_HEARTBEAT_TIMEOUT_S`, `ROBOMCP_MAX_ATTEMPTS`, `ROBOMCP_WORKER_RUNNER` (`module:factory`).

## Design principles

- **Geometry in code, decisions in the model.** Motion primitives and derived facts (e.g. `distance_to_tray_m`) are computed deterministically; the model chooses what to do.
- **Success is judged from scene state**, never from the model's claim — both in the verifier and in eval checks.
- **The verifier gets facts, not more reasoning**: it sees the scene before and after execution.
- **Evals must be able to tell harnesses apart**; failure injection exists because the ideal sim made every mode score 10/10.

## Notes for AI assistants

- A run is a trace v3 (`<run>.jsonl`, agent side; each robot call carries its `step`) plus the environment's episode log (`<run>.env.jsonl`, observation + ground truth per call, written by the server when `ROBOMCP_EPISODE_LOG` is set). Each step record also carries `poses`: 25 Hz frames of every
  body's world pose during that call (`pose_bodies` in the header), which the 3D replay animates. Every robot call in the harness must go through `Harness._call`, or step numbers stop matching.
- Layers: `robot/` is below MCP (what a real cell has; only `robot/sim/` is simulation), `server/` is
  the boundary, `agent/` is above it and should reach the robot only through MCP tools, `eval/` scores and replays
  from the environment's own record, `apps/` are entry points. Known leak: `agent/coordination.py` imports arm bases
  from `robot/layouts.py` (docs/development.md).
- Vocabulary: a *tool* is what the model calls (MCP); a *motion primitive* (`robomcp.robot.primitives`) is the controller
  behind a motion tool; a *skill* means the Claude Code sense (a procedure for the model, harness side). `Job.skill`,
  `SkillError` and logged messages keep the old word "skill" so old episode logs still replay.
- Tools return observations (`sim.observe()`); ground truth (`sim.truth()`) is only for scoring, replay and failure injection. Primitives aim at `perceived_state`, never `object_state`.
- MuJoCo rendering must run on the main thread: keep MCP tools `async`. Sync tools run in worker threads and rendering hangs.
- Motion primitives are step generators (`pick(sim, arm, name)` etc.: set that arm's controls, `yield` once per physics
  step, never call `mj_step`, use only the simulator's public methods). The synchronous methods (`sim.pick`,
  `sim.place_in_tray`, …, optional `arm=`, default the first arm) drive one to completion in the old stepping order, so
  single-arm episode logs replay unchanged; `start(arm, primitive)` + `advance(until=…)` run several arms on one clock.
  A new motion tool = a primitive in `robot/primitives/` + its `PRIMITIVES` entry + a `Tool` in `server/tools.py` + the
  `@server.tool()` function in `server/app.py` (its MCP schema); `tests/test_tools_catalogue.py` checks they agree. Scripted disturbances
  (slip, co-worker, slide_back) belong to `robot/sim/disturbances.py`, not to a primitive. Any change under `robot/`,
  `server/` (`episode_log.ENV_SOURCES`) changes the environment fingerprint in new episode logs. Arm keys: `a` (single-arm scenes, prefix ""), `a` / `b` in the cell (prefixes `a_` / `b_`).
  Multi-arm `observe()` / `truth()` carry `grippers: {key: …}` instead of `gripper`; idle arms park at `LOOK_Q`.
- Lockstep clock (several arms; protocol in the `server/clock.py` docstring): physics advances only while no agent group
  is deciding, so a group that never calls freezes everyone until `end_agent`. One call per group at a time
  (`group_busy`); after `end_agent` only instant calls (`get_scene`, `report_infeasible`), and their step is fixed
  only once every group has ended. Each episode-log step carries `group`, `start_step`, `end_step` (`calls` for
  `run_parallel`); with several arms its `poses` / `events` cover everything since the previous record, whichever arm
  moved. One-arm scenes keep the synchronous path (`Clock._run_alone`): old logs replay bit for bit.
- Cell tools (motion tools, through the clock like pick): `place_on(name)` (stack hover min(top + 0.094, 0.138)), `weigh()` (grams from
  joint torques, ±3 g seeded noise; `too_close_to_weigh` nearer than 0.25 m), `grip_handle(drawer)` / `pull(dx, dy)` /
  `release()` (any other move while gripping: `holding_handle`), `rake(name)` (`in_reach` if pickable already). Scenes
  with several trays report `trays` by name and each object's `container` (no `tray` / `distance_to_tray_m`); scenes
  with drawers add `drawers` (handle, `open_m`, `opens_toward`). Trays are bodies with a `<body>_floor` geom, drawers
  slide-joint bodies with a `<body>_handle` geom; a layout entry may carry a support height (`(x, y, yaw, z)`). A scene
  may have no tray (Hanoi).
- Cell rules (`sim.cell_rules`, multi-arm scenes only; single-arm scenes must stay bit-identical for old logs): the
  grasp point shifts along the base -> object line so the fixed jaw (20 mm base-side of the tip) clears wide blocks by
  8 mm; pick / place carry 2 cm over the tallest perceived item and fall back to lower hovers when out of reach; wide
  blocks are released with 8 mm to spare. Task rules the physics does not enforce go in `setup["rules"]`
  (`no_larger_on_smaller`): the sim records `rule_violations` in truth after every motion and observation, so checks
  that only see the final state still catch a rule broken on the way.
- Coordination harnesses (`agent/coordination.py`) run as one agent group: the harness is the controller, two arms'
  actions in one wave go out as one `run_parallel`. Reach (ring 0.12–0.35 m, ±102°), the lens (both reach) and an
  arm's zone (parked when its tip is above 0.15 m) are computed in code; the lens is one arm's at a time (an arm may
  enter while the other leaves only 10 cm or more from its tip). Two arms carrying across their fronts at once
  collide (90 N measured in two_orders); neither the lens check nor the dag dispatcher catches that yet.
- MCP SDK v2 exposes tool schemas as `input_schema` (not `inputSchema`).
- `reset(seed)` seeds the failure-injection RNG; same seed + same actions reproduce the same failures (seed 1 slips on the first placement — used for demos).
- When changing harness prompts or tools, rerun the eval in both the ideal and the delayed-failure setting and report the numbers as they are.
- Commit style: conventional commits (`feat(robomcp): …`, `fix(robomcp): …`, `docs: …`; `feat(platform): …` for packages/platform,
  `feat(web): …` for packages/web).
- Platform: every tenant query filters by the principal's `org_id`; foreign rows are 404, never 403. Child tables
  reference parents via composite `(org_id, parent_id)` FKs, so cross-org links fail in the database too.
- Platform: queue functions never commit; run each in its own `sm.begin()` transaction. Lock episode rows before
  the experiment row. Worker writes are guarded by `claimed_by = me AND status = 'running'`.
- Platform: episode status `succeeded`/`failed` = task check passed / not; `error` = no result after
  `max_attempts`. `error` is excluded from the scored n.
- Web: the browser never calls the API. Server components and route handlers call `ROBOMCP_API_URL` (default
  `http://localhost:8000`) with the key from the httpOnly `robomcp_key` cookie (`lib/api/server.ts`); keep it that way
  (no client-side fetches, no `NEXT_PUBLIC_` API URL). Use `unwrap()` so 401 → sign-in and 404 → not-found.
- Web: Next.js 16 differs from older versions (`proxy.ts` instead of middleware, async `params` / `searchParams`,
  `PageProps<"/route">` helpers); read `packages/web/node_modules/next/dist/docs/` before changing framework code.
  Pure logic lives in `src/lib` with vitest tests; components only render.
- Web: when API schemas change, run `npm run gen:api` and commit `openapi.json` + `schema.d.ts` with the change.
- Platform: schema changes go through `make migrate`-able Alembic revisions (`alembic -c packages/platform/alembic.ini
  revision --autogenerate -m …`); suite_versions / agent_versions are immutable (DB trigger).

## Docs references

- `README.md` — overview, results table, how to run
- `docs/roadmap.md` — direction: kitting use case, perception from cameras, harness design space, order
- `docs/platform-plan.md` — SaaS platform plan, measured mechanisms, milestones
- `docs/scenarios-plan.md` — obstacles, cloth and other arm concerns: probes, phases, order
- `docs/development.md` — active todos
- `docs/engineering-notes.md` — motivation / difficulty / resolution per decision, architecture (interview prep); add an entry for every notable change
