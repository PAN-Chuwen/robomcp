# RoboMCP

An SO-101 robot arm in MuJoCo, exposed to LLM agents as MCP tools; nine hand-written agent harnesses; and an
eval platform (queue, workers, statistics, 3D replay) that measures which harness design is worth its tokens.

让大模型 Agent 通过 MCP 操作物理仿真里的机械臂，并用一个评测平台回答："哪种 harness 设计值得它花的 token？"

```
                 ┌──────────── web (Next.js) ─────────────┐
                 │ suites · reliability vs cost · 3D race │   browser never calls the API (BFF)
                 └───────────────────┬────────────────────┘
                                     │
   API (FastAPI) ── Postgres queue ── workers ── harness (bare | verify | plan | closed_loop |
        │              MinIO artifacts │          hierarchical | orchestrator | code | dsh | world_model)
        │                              │                 │  MCP (stdio)
        │                              │                 ▼
        └── experiments = suite × agent version × seeds   server.py  22 tools (tools.py), writes the episode log
                                                          ▼
                                       robot/primitives/  pick, place, weigh, rake … (one per motion tool)
                                                          ▼
                                       robot/sim/  IK (mink) → MuJoCo, lockstep clock; top RGB-D camera perception
                                                tabletop (3 cubes, tray) | kitting (cubes, can, soap, tote)
                                                | clutter (kitting + a tall box and an upside-down cup)
```

## What is in here

- **Environment** (`src/robomcp/robot/`: `sim/`, `primitives/`, perception, safety; the MCP boundary `server.py`, `tools.py`)
  - Motion tools (pick, place in the tray, place at x/y, …) return `{ok, message, error, scene}`. Each is carried out
    by a motion primitive: a deterministic controller (IK, approach, grasp, stall check). The model decides which
    tool to call; the geometry stays in code.
  - `error` is a failure code: `grasp_missed`, `blocked`, `unreachable`, `gate_blocked`, and others.
  - Every failure comes from a signal a real arm has:
    - a missed grasp comes from the gripper joint;
    - "blocked" means a joint stalled more than 0.02 rad short of its target;
    - IK refuses targets it cannot reach within 4 mm, which is inside the 6 mm grasp tolerance.
- **Perception** (`perception.py`)
  - Object positions come from a top RGB-D camera, using either colour masks or a perfect segmenter, back-projected through depth.
  - Before looking, the arm moves to a pose that keeps it out of the camera's view.
  - An object that is hidden is absent from the observation.
  - Depth noise and camera-calibration error are seeded, so replays stay exact.
  - Ground truth stays in the environment's episode log, which is used for scoring and replay only.
- **Scenes** (`model/`)
  - The tabletop scene: three cubes and a tray.
  - A kitting scene: orders are packed into a walled tote, among the items a can and a bar of soap that cannot be lifted.
  - A clutter scene: the kitting items plus a tall box that can stand behind an item and block the jaw, and an upside-down cup that can hide an item from the camera.
  - Task scenarios: a wrong item already sitting in the tote, a co-worker who unpacks one item, a box in the way, or a cup over the target.
- **Harnesses** (`agent/harness.py`, `agent/architectures.py`)
  - `bare`, `verify` and `plan` are presets over four axes: planning, verification, reobserve-before-done, and guided recovery.
  - Three further architectures:
    - `closed_loop`: a world state, code checks after each skill, and change feedback to the model;
    - `hierarchical`: subtasks with postconditions that code checks, a reflector that diagnoses failures, and replanning of only the rest of the plan;
    - `orchestrator`: the agent calls "thinking tools" itself (planner, a verifier that sees facts, and a vision check of the camera image);
    - `code`: CodeAct style; the model writes one async Python program against the robot tools, sees its log and exception, and may rewrite it;
    - `dsh`: an inference-time reproduction of DeepSeek Harness: goal rounds, a todo list, delegation to a sub-agent, and compaction of old tool results;
    - `world_model`: task-and-motion-planning style; the model only parses the order into a goal, a belief of where things are and macros (pack, clear, search, unpack, report) are code, and a rule policy (or, in `world_model_llm`, the model) picks the next macro.
- **Platform** (`packages/platform`)
  - Orgs, projects, immutable suite and agent versions.
  - A Postgres job queue with fair share across orgs and heartbeats.
  - Workers that upload the trace and episode log of every episode.
  - Statistics: Wilson 95% intervals, pass^k, and an exact McNemar test for paired comparisons.
- **Web** (`packages/web`)
  - Experiments are grouped by task suite.
  - Reliability vs cost: success rate against tokens per episode, with the Pareto front.
  - A task × harness grid.
  - Episode replay in 3D, with "agent belief vs truth" ghosts.
  - A race page: four harnesses on the same task and seed, played on one clock.
- **Probes** (`scripts/probe_*.py`): every environment decision started from a measurement, for example grasp tolerance, IK residual, camera error, slip versus friction, mass and speed, and natural failure rates. The findings are written up in `docs/engineering-notes.md`.

## Results

Gemini Flash (`gemini-flash-latest`). Success is scored from ground truth, never from the model's claim. Each row
is one experiment.

**1. Delayed silent failure (tabletop, p = 0.5 slip after placing), 5 tasks × 3 seeds**

| Harness | Success | Tokens / episode |
|---|---|---|
| bare | 8/15 (30–75%) | 14.9k |
| **bare + reobserve** | **15/15** (80–100%) | **26.2k** |
| plan | 15/15 | 32.7k |
| verify | 15/15 | 35.9k |

Looking again before accepting "done" gets the verifier's reliability without a verifier call, using 27% fewer
tokens than `verify`. The paired comparison with bare is 7 to 0, exact McNemar p = 0.016.

**2. Camera instead of oracle coordinates (tabletop, ideal), 15 episodes each:** bare, verify and plan all score
15/15 with the camera, and still 15/15 with 2 mm depth noise and a 3 mm + 0.5° calibration error. Perception
errors cause the occasional `grasp_missed`, and every harness recovers from it.

**3. Kitting orders (colour camera), 5 orders × 3 seeds:** every configuration scores 15/15 except `plan` at 13/15.
In those two failures:
- the soap was explained in prose but never reported as infeasible, and the verifier trusted that explanation (this is fixed: the verifier now sees reports and failure codes);
- a misread scene led to an absurd placement target.

**4. Kitting, hard (wrong item in the tote, co-worker, infeasible item, sensor error), 5 tasks × 4 seeds**

| Harness | Success (Wilson 95%) | Tokens / episode | Tool calls |
|---|---|---|---|
| verify | 20/20 (84–100%) | 83k | 13.0 |
| plan | 20/20 (84–100%) | 90k | 13.4 |
| **hierarchical** | 19/20 (76–99%) | **38k** | 10.3 |
| bare | 18/20 (70–97%) | 75k | 12.7 |
| closed-loop | 18/20 (70–97%) | 79k | 12.4 |
| orchestrator | 17/20 (64–95%) | 94k | 11.1 (+1.9 thinking calls) |

- **Hierarchical costs less than half of verify's tokens** (38k vs 83k): each subtask runs in a short, fresh context, and code checks the postconditions instead of an LLM.
- **The rates overlap** at n = 20, so this run does not separate the reliable harnesses.
- **The orchestrator is the most expensive harness here and not the most reliable.** It calls its thinking tools about twice per episode, and the vision check costs the most. The first run errored on 5 episodes because the vision tool read the MCP field `mimeType`, but SDK v2 names it `mime_type`. The row above is the rerun after that fix.

**5. Clutter (box in the way, cup over the target), 4 tasks × 5 seeds**

| Harness | Success | Tokens / episode |
|---|---|---|
| **hierarchical** | **19/20** | 43k |
| closed-loop | 15/20 | 65k |
| dsh | 15/20 | 101k |
| verify | 13/20 | 123k |
| code | 12/20 | 7k |
| bare | 10/20 | 72k |
| orchestrator | 8/20 | 52k |

Hierarchical vs verify, paired: 6 to 0, p = 0.031. The task that separates them is `hidden_plain`: the order names
an item that sits under the cup, and the prompt does not say it might be hidden. Only hierarchical lifts the cup
to look (5/5); the others report the item as missing.

**6. Fresh seeds, code frozen first.** `world_model` was designed after seeing the clutter results, and each fix
was checked on seeds already seen. So the code was frozen (`e58b7d3`) and compared once on seeds no run had used.

| Suite | Harness | Success | Tokens / episode | Paired vs verify |
|---|---|---|---|---|
| clutter, seeds 11–20 (40) | **world_model** | **38/40** | **0.45k** | 12 to 1, p = 0.003 |
| | world_model_llm | 37/40 | 2.6k | 12 to 2, p = 0.013 |
| | hierarchical | 37/40 | 48k | 11 to 1, p = 0.006 |
| | verify | 27/40 | 94k | — |
| kitting-hard, seeds 9–12 (20) | **world_model** | **18/20** | **0.29k** | 1 to 1, p = 1 |
| | world_model_llm | 18/20 | 2.5k | 0 to 0, p = 1 |
| | verify | 18/20 | 149k | — |
| | hierarchical | 17/20 | 72k | 2 to 3, p = 1 |

- **On clutter, the gap comes almost entirely from `hidden_plain`**, where verify scores 0/10. Without that task, verify scores 27/30 and world_model 29/30.
- **On kitting-hard, a task suite that existed before world_model, it ties verify** with about 500× fewer prompt tokens: the model is asked to read the order, and code does the rest.
- **Several failures share a seed across harnesses**: hidden seed 18 (world_model and hierarchical; a box stands next to the cup, and world_model's picks were blocked 4 times, though verify got through) and clutter_order seed 11 (three of the four). That points partly at the scene generator, which has no reachability or clearance check yet. Those seeds were kept in.

**7. Lessons learned across episodes.** `robomcp-agent learn` ran verify on clutter seeds 1–3 (12 episodes,
colour-depth camera), distilled lessons from each episode that failed or needed recovery, and merged them. The bank
settled at two lessons after the fourth episode: clear blockers from the outside in and keep the entrance free; when
the target is not in view but something could cover it, lift the cover before reporting the item missing. The bank
was frozen into an agent version (`memory.lessons`, read-only during the eval) and run on the same fresh seeds as
section 6, next to a plain verify run on the same day and the same code.

| Task (seeds 11–20) | verify, same day | verify + 2 lessons | Tokens / episode |
|---|---|---|---|
| hidden_plain | 0/10 | **10/10** | 7k → 44k |
| unblock | 8/10 | **10/10** | 147k → 86k |
| clutter_order | 8/10 | **9/10** | 343k → 133k |
| hidden | 10/10 | 10/10 | 77k → 50k |
| **Total** | 26/40 | **39/40** | 144k → 78k |

Paired: 13 to 0, p = 0.0002. The same-day verify run matches the previous day's (26/40 vs 27/40, 2 to 3, p = 1).
The lessons came from the same four tasks on other seeds, and the second one is close to the hidden_plain solution
written down; this shows transfer across seeds, not across tasks. world_model reaches 38/40 at 0.45k tokens.

Caveats: one model, small samples, synthetic scenes. Treat these numbers as a direction, not a benchmark.

## Run

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), Node 22+, and Docker (Docker Desktop or colima). The
harness talks to any OpenAI-compatible API: set `GEMINI_API_KEY` or `DEEPSEEK_API_KEY` in `.env`.

```bash
cp .env.example .env
make demo                 # Postgres + MinIO, migrations, API :8000, web :3000, 2 workers  (WORKERS=0: browse only)
make demo-status
make demo-stop

uv run robomcp-server     # the MCP server on its own (e.g. for Claude Code's .mcp.json)
uv run robomcp-agent run "把红色方块放进托盘" --mode closed_loop --seed 1 --slip 0.5 --slip-mode delayed
uv run robomcp-agent replay out/traces/<run>.jsonl      # step-by-step reproducibility check + viewer

uv run pytest && make test && (cd packages/web && npm test)
```

`docs/demo.md` is a five-minute walkthrough of the web app. `docs/roadmap.md` explains the direction behind it,
and `docs/engineering-notes.md` records the decisions and the measurements behind them.

## Credits

The SO-101 model and meshes in `src/robomcp/model/` come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) under the Apache License 2.0 (see `src/robomcp/model/LICENSE`); the scenes are added on top.
