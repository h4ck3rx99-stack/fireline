You are the lead/orchestrator. Read AGENTS.md. You own fireline/contracts.py, fireline/agents/, fireline/eval/, and integration.

Phase 0 (first 30 min, before spawning anyone):
- Inspect data/raw/ yourself, briefly. Write fireline/contracts.py (dataclasses GridState, Weather, Unit, UnitType, Action, RunResult + function signatures) and a synthetic 64x64 test world generator in fireline/testworld.py so every worker can start without the real data.
- Commit to main. Create git worktrees: ../wt-data, ../wt-physics, ../wt-ml, ../wt-frontend on branches agent/<name>.

Phase 0 also: ../wt-adaption on agent/adaption.

Phase 1 — spawn workers in herdr (one pane each, cwd = its worktree) with `herdr agent start --kind <claude|opencode|codex|agy>` (check `herdr agent --help`), give each its briefs/<name>.md:
- data     -> Codex CLI (API key, cheap mini model)
- physics  -> OpenCode, opencode/deepseek-v4.1-flash-free
- ml       -> OpenCode, opencode/hy4-flash-free (fallback: deepseek-v4.1-flash-free)
- frontend -> Antigravity
- adaption -> Codex CLI pane #2 (same cheap model); its first job is to start the Adaptive Data run early, because jobs take time
If an OpenCode free model hits a rate limit, move that worker to Codex (gpt-5.4-mini). agy lives at %LOCALAPPDATA%\agy\bin\agy.exe; add it to PATH in panes opened before install.
Solo entry: the human is the only reviewer. Keep log.txt at the repo root: one line per decision, merge, failure and credit spend, tagged [LEAD]/[DATA]/[PHYSICS]/[ML]/[UI]/[ADAPTION]. After each worker finishes, give the human a 3-line status. Never read .env.
Use `herdr agent --help` / the herdr agent skill to prompt panes and `herdr agent wait <pane> --until done` / `--until blocked`. When a pane is blocked, read it (`herdr pane read <pane> --source recent --lines 60`) and answer or fix the brief. Do not read whole worker transcripts; read HANDOFF.md.

Your own build (while they work): fireline/agents/
- A* pathing on terrain cost (slope, fire proximity; burning cells impassable).
- Baseline: greedy nearest-burning-cell dispatch.
- Optimised: every K steps, run a short look-ahead ensemble with fireline.sim to get fire arrival time per cell; build candidate containment segments ahead of the front weighted by risk x value; assign units with the Hungarian algorithm (scipy.optimize.linear_sum_assignment) on cost = travel time + cooldown wait - priority; replan when wind changes.
- fireline/eval/: scenarios, N>=30 seeds, metrics, CI, wind-shift scenario, write replay.json.

Merge order: data -> physics -> ml -> agents/eval -> frontend. Run the full test suite after each merge.
23:00: freeze features. Rehearse the twist (see TWIST.md).
