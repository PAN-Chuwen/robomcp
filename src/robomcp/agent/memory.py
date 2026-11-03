"""Lessons across episodes (ReasoningBank, arXiv 2509.25140): distil an episode into short, general lessons, merge
them into a small bank, and run a build phase that does both after every episode.

The bank is a list of at most MAX_LESSONS sentences. It reaches the agent through the `memory` option of the agent
config (robomcp.agent.harness.memory_note), so a frozen bank is part of an agent version and its content hash: it
cannot change while an experiment runs. Learning only happens in `learn`, on seeds kept apart from the test seeds.

Hindsight is allowed here and only here: the distiller sees ground truth (which items the camera never saw, what
ended in the tote), the agent never does.
"""

from __future__ import annotations

import difflib
import json
import re
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from robomcp.agent.harness import MAX_LESSON_CHARS, MAX_LESSONS, TRACE_DIR, Harness, _json, harness_config

if TYPE_CHECKING:
    from robomcp.agent.harness import RunResult
    from robomcp.agent.tasks import Task

MAX_NEW = 2  # lessons distilled from one episode
NEAR_DUPLICATE = 0.9  # difflib ratio on normalised text above which two lessons count as the same (0.85 merged
# "当A时，先 get_scene 再决定" with "当B时，…": short lessons share most of their template)
SUMMARY_LINES, LINE_CHARS = 60, 200

DISTILL_PROMPT = """你在帮一台桌面/装箱机械臂的 agent 积累经验。下面是一集任务的记录：任务、结果（由环境真值判定，不是 agent 自己的说法）、
agent 的动作记录，以及事后才知道的真值事实（agent 当时看不到）。写出 0 到 2 条经验，让 agent 以后在别的场景里不再犯同样的错。
要求：
- 每条一句话，写成"当……时，……"，说清楚该怎么做，不超过 80 个字；
- 要通用：不写坐标、距离、seed，不写场景里的物体名（用类别描述，比如"倒扣的杯子""高盒子"），工具名可以写；
- 只写记录真正支持的经验；看不出原因、或者没有可学的，就返回空列表。
只输出 JSON：{"lessons": ["..."]}"""

CONSOLIDATE_PROMPT = """下面是一台机械臂 agent 积累的经验，带编号，标"新"的是刚加的。整理成一份不超过 {n} 条的清单：
合并重复或意思相近的条目（保留更具体、更可执行的说法），两条矛盾时保留新的，不要加记录里没有的内容；
每条一句话，不超过 80 个字，不写坐标、距离和场景里的物体名。
只输出 JSON：{{"lessons": [{{"text": "经验", "from": [合并自哪些编号]}}]}}"""

_NUMBERS = re.compile(r"\d+\.\d+|\d+\s*(?:mm|cm|m(?![a-z])|毫米|厘米|米)|[(（]\s*-?\d")
_SEED = re.compile(r"seed|种子", re.I)


# ------------------------------------------------------------------------------------------- episode facts


def _usage(llm) -> dict:
    u = llm.usage
    return {"calls": u.calls, "prompt": u.prompt, "completion": u.completion, "cache_hit": u.cache_hit}


def _delta(before: dict, after: dict) -> dict:
    return {k: after[k] - before[k] for k in before}


def _add(total: dict, part: dict) -> None:
    for k, v in part.items():
        total[k] = total.get(k, 0) + v


def _clip(text: str, n: int = LINE_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def outcome(success: bool, res: RunResult) -> str:
    """success / recovered (passed, but only after a failed skill, verdict or check) / failure."""
    if not success:
        return "failure"
    setbacks = res.failures or any(e["kind"] in ("verify", "check") and not (e.get("verdict", e).get("passed"))
                                   for e in res.events)
    return "recovered" if setbacks else "success"


def trace_summary(res: RunResult) -> str:
    """The agent's side of an episode in a few lines: plans, every skill call with its failure code, what the model
    said, verdicts and checks, and the end. Long episodes keep their first and last lines."""
    codes = {step: code for step, _, code in res.failures}
    lines = []
    for e in res.events:
        kind = e["kind"]
        if kind == "tool":
            status = f"失败 {codes.get(e['step'], '')}".strip() if e["step"] in codes else _clip(e["summary"], 80)
            lines.append(f"{e['name']}({json.dumps(e['args'], ensure_ascii=False)}) -> {status}")
        elif kind == "harness_call":
            if e["name"] not in ("get_scene", "reset_scene", "start_recording", "save_recording"):
                lines.append(f"[harness] {e['name']}({json.dumps(e['args'], ensure_ascii=False)})")
        elif kind == "say":
            lines.append(f"[说] {e.get('text') or ''}")
        elif kind in ("start", "done", "scored_steps", "memory", "recording"):
            continue
        else:
            data = {k: v for k, v in e.items() if k not in ("t", "kind")}
            lines.append(f"[{kind}] {json.dumps(data, ensure_ascii=False)}")
    lines = [_clip(line) for line in lines]
    if len(lines) > SUMMARY_LINES:
        head = SUMMARY_LINES // 5
        lines = lines[:head] + [f"…（省略 {len(lines) - SUMMARY_LINES} 行）"] + lines[head - SUMMARY_LINES:]
    lines.append(f"结束：{_clip(res.final_text or '')}；上报做不到：{_clip(res.reported) if res.reported else '无'}")
    return "\n".join(lines)


def _observed(episode_log: str) -> set[str]:
    """Every object name that appeared in any observation of the episode."""
    names: set[str] = set()
    for line in Path(episode_log).read_text().splitlines():
        r = json.loads(line)
        obs = r.get("observation") if r.get("kind") == "step" else None
        scene = obs.get("scene", obs) if isinstance(obs, dict) else None
        if isinstance(scene, dict):
            names |= {o["name"] for o in scene.get("objects", [])}
    return names


COVER_M = 0.03  # an unseen item this close (horizontally) to another object was under it or behind it


def _dist(a: dict, b: dict) -> float:
    return sum((p - q) ** 2 for p, q in zip(a["position"][:2], b["position"][:2])) ** 0.5


def truth_diff(res: RunResult) -> str:
    """Hindsight from ground truth, without positions: what was on the table, what was in the tote before and after,
    what moved or fell, what the agent never saw and what stood on top of it, what was reported."""
    from robomcp.agent.architectures import UPRIGHT_DROP_M

    before = {o["name"]: o for o in res.truth_before.get("objects", [])}
    after = {o["name"]: o for o in res.truth_after.get("objects", [])}
    tray0 = sorted(n for n, o in before.items() if o["in_tray"])
    tray1 = sorted(n for n, o in after.items() if o["in_tray"])
    moved = sorted(n for n in before.keys() & after.keys() if not after[n]["in_tray"] and _dist(before[n], after[n]) > 0.01)
    fallen = sorted(n for n in before.keys() & after.keys() if not after[n]["in_tray"]
                    and after[n]["position"][2] < before[n]["position"][2] - UPRIGHT_DROP_M)
    unseen = sorted(before.keys() - _observed(res.episode_log)) if res.episode_log else []
    # The trace only says "scene read": without this the distiller cannot know a cup stood where the cube was.
    over = {n: [m for m in before if m != n and _dist(before[m], before[n]) < COVER_M] for n in unseen}
    held = res.truth_after.get("gripper", {}).get("holding")
    return "\n".join([
        f"箱子里，开始：{tray0 or '无'}；结束：{tray1 or '无'}",
        f"在桌上被挪动过的：{moved or '无'}；倒了的：{fallen or '无'}",
        f"桌上的物体：{sorted(before)}",
        f"真实存在、但整集里相机一次都没看到的：{unseen or '无'}"
        + "".join(f"；{n} 和 {'、'.join(m)} 在同一处（被盖住或挡住）" for n, m in over.items() if m),
        f"结束时夹爪里：{held or '无'}；环境收到的不可行上报：{res.truth_after.get('reported_infeasible') or '无'}",
    ])


# ---------------------------------------------------------------------------------------------- distillation


def screen(lesson, object_names: Iterable[str] = ()) -> str | None:
    """Why a lesson cannot go into the bank (None: it can). Lessons must transfer to other scenes: no
    coordinates, distances or seeds, no names of this scene's objects."""
    if not isinstance(lesson, str) or not lesson.strip():
        return "empty"
    if len(lesson) > MAX_LESSON_CHARS:
        return "too long"
    if _NUMBERS.search(lesson):
        return "coordinates or distances"
    if _SEED.search(lesson):
        return "mentions a seed"
    low = lesson.lower()
    named = [n for n in object_names if n.lower() in low]
    return f"names a scene object ({named[0]})" if named else None


def distill(llm, task_goal: str, outcome: str, trace_summary: str, truth_diff: str, *,
            object_names: Iterable[str] = (), dropped: list | None = None) -> list[str]:
    """Ask the model for 0-2 general lessons from one episode. Lessons that fail `screen` are left out (and
    appended to `dropped` as {"lesson", "reason"} when a list is given)."""
    result = {"success": "成功", "recovered": "成功，但中途失败过、靠恢复才完成", "failure": "失败"}.get(outcome, outcome)
    msg = llm.chat([{"role": "system", "content": DISTILL_PROMPT},
                    {"role": "user", "content": f"任务：{task_goal}\n结果：{result}\n动作记录：\n{trace_summary}\n"
                                                f"事后真值：\n{truth_diff}"}])
    try:
        raw = _json(msg.content or "").get("lessons") or []
    except (json.JSONDecodeError, AttributeError):
        raw = []
    names = list(object_names)
    kept = []
    for lesson in raw if isinstance(raw, list) else []:
        reason = screen(lesson, names)
        if reason is None:
            kept.append(lesson.strip())
        elif dropped is not None:
            dropped.append({"lesson": lesson, "reason": reason})
    return kept[:MAX_NEW]


# --------------------------------------------------------------------------------------------- consolidation


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def dedupe(items: list[tuple[str, list[int]]]) -> list[tuple[str, list[int]]]:
    """Deterministic merge: a lesson equal or nearly equal to an earlier one replaces it (the newer wording wins,
    sources are joined, and it counts as newest); the newest MAX_LESSONS stay."""
    out: list[tuple[str, list[int]]] = []
    for text, src in items:
        same = next((i for i, (t, _) in enumerate(out)
                     if difflib.SequenceMatcher(None, _norm(t), _norm(text)).ratio() >= NEAR_DUPLICATE), None)
        if same is not None:
            _, old = out.pop(same)
            src = sorted(set(old) | set(src))
        out.append((text, list(src)))
    return out[-MAX_LESSONS:]


def merge(llm, lessons: list[str], new: list[str], *,
          object_names: Iterable[str] = ()) -> list[tuple[str, list[int]]]:
    """Merge new lessons into the bank: [(lesson, indices into lessons + new it came from)], at most MAX_LESSONS.

    With an existing bank the model merges; when its answer is unusable (no JSON, empty, too many, a lesson that
    fails `screen`), `dedupe` does. Without new lessons the bank is returned as it is."""
    items = [(t, [i]) for i, t in enumerate(lessons + new)]
    if not new:
        return items
    if not lessons:
        return dedupe(items)
    listing = "\n".join(f"{i + 1}. {'（新）' if i >= len(lessons) else ''}{t}" for i, (t, _) in enumerate(items))
    msg = llm.chat([{"role": "system", "content": CONSOLIDATE_PROMPT.format(n=MAX_LESSONS)},
                    {"role": "user", "content": listing}])
    try:
        raw = _json(msg.content or "").get("lessons")
    except (json.JSONDecodeError, AttributeError):
        raw = None
    names = list(object_names)
    merged: list[tuple[str, list[int]]] = []
    for entry in raw if isinstance(raw, list) else []:
        text = entry.get("text") if isinstance(entry, dict) else entry
        if screen(text, names) is not None:
            return dedupe(items)
        src = entry.get("from") if isinstance(entry, dict) else None
        src = sorted({i - 1 for i in src if isinstance(i, int) and 1 <= i <= len(items)}) if isinstance(src, list) else []
        if not src:  # unattributed: the closest input
            src = [max(range(len(items)), key=lambda i: difflib.SequenceMatcher(
                None, _norm(items[i][0]), _norm(text)).ratio())]
        merged.append((text.strip(), src))
    if not merged or len(merged) > MAX_LESSONS:
        return dedupe(items)
    return merged


def consolidate(llm, lessons: list[str], new: list[str], *, object_names: Iterable[str] = ()) -> list[str]:
    """The bank after adding `new`: duplicates merged, at most MAX_LESSONS (see `merge`)."""
    return [t for t, _ in merge(llm, lessons, new, object_names=object_names)]


# ------------------------------------------------------------------------------------------------ build phase


async def learn(tasks: list[Task], seeds: list[int], out: Path, config: dict, llm, *, distill_llm=None,
                perception: dict | None = None, slip: float = 0.0, slip_mode: str = "immediate",
                trace_dir: Path = TRACE_DIR, log: Callable[[str], None] = print) -> dict:
    """Build phase: run every (seed, task) in order, seed by seed, each with the bank as it stands; after every
    episode that did not simply succeed, distil lessons and merge them in. `out` is rewritten after each episode:
    the bank with each lesson's source episodes, every episode's outcome and token usage, and `agent_config`, the
    config to freeze as a platform agent version. Distillation tokens are counted apart from the episodes'."""
    config = {k: v for k, v in config.items() if k != "memory"}
    harness_config(config)  # fail before the first episode
    distill_llm = distill_llm or llm
    bank: list[tuple[str, list[int]]] = []  # (lesson, source episode indices)
    doc = {"version": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": config,
           "tasks": [t.key for t in tasks], "seeds": seeds, "perception": perception, "slip": slip,
           "slip_mode": slip_mode, "model": getattr(llm, "model", ""), "lessons": [], "episodes": [],
           "usage": {"episodes": {}, "distillation": {}}, "agent_config": {**config, "memory": {"lessons": []}}}
    out.parent.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for task in tasks:
            index = len(doc["episodes"])
            row: dict = {"index": index, "task": task.key, "seed": seed, "lessons_in": len(bank), "success": False,
                         "outcome": None, "error": None, "trace": "", "distilled": [], "dropped": [],
                         "episode_usage": {}, "distill_usage": {}}
            current = [t for t, _ in bank]
            try:
                h = Harness(mode=config.get("mode", "plan"), verbose=False, slip=slip, slip_mode=slip_mode,
                            llm=llm, trace_dir=trace_dir, perception=perception, scene=task.scene,
                            config={**config, "memory": {"lessons": current}}, scenario=task.scenario)
                res = await h.run(task.goal, seed=seed)
                row["episode_usage"] = _usage(h.llm)
                row["success"] = bool(task.check(res.truth_before, res.truth_after))
                row["outcome"], row["trace"] = outcome(row["success"], res), res.trace_path
            except Exception as e:  # network hiccups etc.: record and keep going, the bank stays as it was
                row["error"] = f"{type(e).__name__}: {e}"[:200]
            if row["outcome"] in ("failure", "recovered"):
                before = _usage(distill_llm)
                try:
                    names = [o["name"] for o in res.truth_before.get("objects", [])]
                    new = distill(distill_llm, task.goal, row["outcome"], trace_summary(res), truth_diff(res),
                                  object_names=names, dropped=row["dropped"])
                    row["distilled"] = new
                    merged = merge(distill_llm, current, new, object_names=names)
                    sources = [src for _, src in bank] + [[index]] * len(new)
                    bank = [(t, sorted({e for i in src for e in sources[i]})) for t, src in merged]
                except Exception as e:
                    row["error"] = f"distill: {type(e).__name__}: {e}"[:200]
                row["distill_usage"] = _delta(before, _usage(distill_llm))
            row["lessons_after"] = len(bank)
            doc["episodes"].append(row)
            _add(doc["usage"]["episodes"], row["episode_usage"])
            _add(doc["usage"]["distillation"], row["distill_usage"])
            doc["lessons"] = [{"text": t, "sources": src} for t, src in bank]
            doc["agent_config"] = {**config, "memory": {"lessons": [t for t, _ in bank]}}
            out.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
            mark = "!" if row["error"] else {"success": "✓", "recovered": "~", "failure": "✗"}[row["outcome"]]
            log(f"{task.key:<16}seed={seed:<3} {mark}  lessons {row['lessons_in']} -> {len(bank)}"
                f"{'  +' + ' | '.join(row['distilled']) if row['distilled'] else ''}")
    return doc
