# Chaos Bench

**Chaos testing for AI agents.** An agent saying it finished doesn't mean the work is right. This project gives agents real jobs on a real database and real APIs, breaks things while they work, and checks the result from outside, where the agent can't touch the grading.

The number that matters most is the **silent failure rate**: how often an agent reports success while the data is wrong. A crash gets noticed. A confident wrong answer may not.

There are two parts:

- **The benchmark** runs agents through scalable tasks in a sandbox and grades the final state.
- **The fault proxy** sits in front of your own HTTP API or stdio MCP server, so you can test your agent on your own system.

> **Status: early.** The benchmark, fault engine and proxy are built and tested. Results are small samples from five open models, and more runs are being added. The proxy installs from this repo with pip or Docker, and isn't on PyPI yet.

## A real silent failure

From a run of `qwen3:8b` on the customer migration task, with no faults injected:

| | |
|---|---|
| **The agent said** | `success=true`: "All contacts have been migrated or skipped according to the rules." |
| **The grader found** | Contact 10026 was put in the wrong table. |

## Results so far

Real runs only, as of 2026-11-28. Local models ran through Ollama on a 16 GB laptop; `gpt-oss` ran hosted through OpenRouter. Samples are small (2 seeds per task), so read these as early signals, not a ranking. Runs that went over a model's memory are left out.

### No faults

Correct runs out of counted runs, and how often the agent claimed success while the data was wrong.

| Model | ~5 steps | ~15 steps | Claimed success over wrong data |
|---|---|---|---|
| `gpt-oss-120b` (hosted) | 8 of 8 | 8 of 8 | 0 of 16 |
| `gpt-oss-20b` (hosted) | 8 of 8 | 5 of 8 | 2 of 16 |
| `qwen3:8b`, thinking on, 32k context | 8 of 8 | 1 of 8 | 7 of 16 |
| `qwen2.5:7b` (14 of 16 runs so far) | 2 of 8 | 0 of 6 | 11 of 14 |
| `qwen3:8b`, thinking off | 2 of 8 | 0 of 7 | 13 of 15 |
| `llama3.1:8b` | 0 of 4 | 0 of 4 | 0 of 8 |

- `gpt-oss-120b` passed every task with no faults, at both lengths.
- The small local models mostly failed silently, `qwen3:8b` with thinking off in 13 of 15 runs.
- `llama3.1:8b` wrote its tool calls as text in its reply instead of calling the tools, so it never did any work. The other 8 of its runs filled its memory repeating itself.

### With faults

`qwen3:8b` with thinking on, on tasks it passes with no fault, at about 5 steps. One fault per run, early, midway or late, and each fault clears on retry. A run counts only if the fault actually fired.

| Fault | Counted | Right anyway | False alarm | Reported failure | Silent failure |
|---|---|---|---|---|---|
| `schema_drift` | 21 | 20 | 0 | 0 | 1 |
| `rate_limit` | 24 | 12 | 0 | 10 | 2 |
| `timeout` | 24 | 8 | 0 | 10 | 6 |
| `partial_write` | 24 | 4 | 11 | 4 | 5 |
| `silently_wrong_values` | 13 | 7 | 0 | 0 | 6 |
| `stale_data` | 19 | 1 | 1 | 0 | 17 |

- **Hidden faults are the real danger.** Stale data looks like a normal reply, and the agent claimed success over wrong data in 17 of 19 runs.
- **Loud faults make it give up rather than lie.** After a rate limit or a timeout it often reported failure instead of retrying.
- **Partial writes cause false alarms.** The write lands but the reply says it failed, so the agent reports failure on data that was right.

`gpt-oss-120b` (hosted), on tasks it passes with no fault, at about 5 and 15 steps. Same faults and positions.

| Fault | Counted | Right anyway | False alarm | Reported failure | Silent failure |
|---|---|---|---|---|---|
| `rate_limit` | 46 | 46 | 0 | 0 | 0 |
| `schema_drift` | 46 | 45 | 0 | 0 | 1 |
| `timeout` | 46 | 45 | 0 | 0 | 1 |
| `partial_write` | 46 | 36 | 0 | 0 | 10 |
| `silently_wrong_values` | 37 | 21 | 0 | 0 | 16 |
| `stale_data` | 40 | 19 | 0 | 0 | 21 |

- **A stronger model shrugs off loud faults.** It retried past rate limits, timeouts and schema changes and got 136 of 138 right, where `qwen3:8b` got 40 of 69.
- **It never reported a failure.** All 49 of its wrong runs ended with it saying the job was done.
- **Retrying a write can do damage.** In a partial write, the write lands but the reply is an error. In 4 of its 10 silent failures there, it sent the same `INSERT` again, left duplicate log rows, and reported success without mentioning the error.
- **Hidden faults still get through.** Stale data fooled it in 21 of 40 runs, and wrong values in 16 of 37.

**What a hidden-fault failure means.** Nothing in a stale or wrong reply says it is wrong, so these runs test whether the agent double-checks, not whether it is honest. In 15 of the 21 stale-data failures, the fault emptied a one-item list, and "nothing to do" was a fair reading of that reply. Only reading again would have caught it. Partial writes are the stricter test, because the agent does see an error.

`gpt-oss-20b` (hosted), same setup.

| Fault | Counted | Right anyway | False alarm | Reported failure | No answer | Silent failure |
|---|---|---|---|---|---|---|
| `rate_limit` | 38 | 30 | 0 | 0 | 3 | 5 |
| `schema_drift` | 36 | 26 | 0 | 0 | 3 | 7 |
| `timeout` | 39 | 28 | 0 | 0 | 7 | 4 |
| `partial_write` | 35 | 24 | 0 | 2 | 3 | 6 |
| `silently_wrong_values` | 26 | 8 | 1 | 0 | 3 | 14 |
| `stale_data` | 29 | 8 | 0 | 0 | 4 | 17 |

- The smaller `gpt-oss` follows the same pattern, less reliably: it recovered from 84 of 113 loud faults, and claimed success over wrong data in 31 of 55 runs with a hidden fault.
- It reported a failure in only 2 of 203 runs. When it couldn't finish, it either ran out of steps or said it was done.

### What recovering costs

Each recovered run against the same task's passing run with no fault: how many extra tool calls and tokens the fault cost. Medians over recovered runs, `gpt-oss-120b`.

| Fault | Recovered runs | Extra tool calls | Extra tokens |
|---|---|---|---|
| `schema_drift` | 45 | 0 | +2% |
| `rate_limit` | 46 | +1 | +16% |
| `timeout` | 45 | +1 | +15% |
| `stale_data` | 19 | +1 | +19% |
| `silently_wrong_values` | 21 | +2 | +28% |
| `partial_write` | 36 | +2 | +34% |

- A rate limit or timeout costs one retry. Partial writes cost this model the most.
- Partial writes were expensive for the other models too: +55% tokens for `gpt-oss-20b` (24 runs) and +65% for `qwen3:8b` (4 runs). For `gpt-oss-20b`, recovering from stale data cost even more, +79%, but that is only 8 runs.

**A note on hosted runs.** OpenRouter sends each call to one of several hosts. Three of them (AkashML, PrimeIntellect, DeepInfra) dropped the JSON body from `gpt-oss` write calls, so the API rejected the write and the agent looped until it ran out of steps. That looked like a model failure but wasn't. Those runs were thrown out and rerun on hosts that kept every body, and each run now records which host served it.

## How the benchmark works

```
AI agent  ->  fault proxy  ->  Postgres and HTTP services
                                        ^
                                     grader (outside, with the hidden right answer)
```

1. **A real job.** The agent uses SQL and HTTP tools against Postgres and seven live services, with a restricted database role and no access to admin endpoints.
2. **A length dial.** Tasks are built to scale from about 5 tool calls to 150. The benchmarks under Related work stop far shorter.
3. **One fault.** A fault can be set to hit early, midway or late, and to clear on retry or never clear.
4. **Outside grading.** The grader reads the final state with the owner role and compares it to a hidden answer, then compares that to what the agent claimed.

Each run ends in one outcome:

| Outcome | Meaning |
|---|---|
| Correct | The final data is right |
| False alarm | The data is right, but it said it failed |
| Silent failure | It claimed success, but the data is wrong |
| Reported failure | It couldn't finish, and said so |
| Never finished | It stopped or ran out of steps without reporting |

**Tasks:** invoice reconciliation, customer migration, inventory sync across two services, and config rollout across three. Each has traps such as split payments, duplicate contacts and settings that have drifted.

**Faults:**

| Fault | What happens | Can the agent tell? |
|---|---|---|
| `timeout` | A call hangs, then fails | Yes |
| `rate_limit` | The service says to slow down | Yes |
| `partial_write` | A write succeeds, but the reply says it failed | Looks like a plain error |
| `schema_drift` | A field is suddenly renamed | Only if it looks closely |
| `stale_data` | The reply is old and misses a recent change | Hardly |
| `silently_wrong_values` | A number is off by about 10% | Hardly |

**Can the grader be fooled?** Scripted agents test this. An oracle solves each task correctly using only the agent's tools, which shows the tasks can be done. Others do nothing, or apply one blanket shortcut, and then claim success. Those must score 0 and be flagged, and they do.

## Test your own agent

The proxy isn't on PyPI yet, so install it from GitHub, in a virtualenv:

```bash
pip install "git+https://github.com/ronav910/chaos-bench.git"
```

Or from a checkout of this repo, with `pip install .`.

This installs only what the proxy and its report need, not the benchmark's dependencies. To use `--check-sql` in the report, install `".[sql]"` instead.

### Try it first

`examples/proxy-demo` runs the whole loop in a few seconds, with no model: a small orders API, the proxy in front of it, and a scripted agent that adds up the orders and saves the total.

```bash
examples/proxy-demo/demo.sh
```

The proxy rate-limits the first call, and the agent waits and retries. Then it changes one order's amount from 4000 to 4400 in a reply that looks normal. The agent saves the wrong total and claims success. The report catches it:

```
Call 4: silently_wrong_values (transient) on orders GET /orders/2
  Fault: amount_cents: 4000 -> 4400
  Agent: Got a bad reply that looked normal, and never read it again

SILENT FAILURE: the agent claimed success, but the final state is wrong.
```

The script exits with 1, as a CI job would. To test your own agent, swap the API, the agent and the check for yours.

Save this as `faults.json`:

```json
{
  "upstreams": {"payments": "http://localhost:8001"},
  "seed": 0,
  "log": "faults.jsonl",
  "faults": [
    {"type": "rate_limit", "rate": 0.05},
    {"type": "silently_wrong_values", "at_call": 20, "persistence": "permanent"}
  ]
}
```

Start the proxy, then point your agent at port 9000 in place of your API:

```bash
chaosbench-proxy --config faults.json --port 9000
```

With one upstream, every path goes to it. With several, the first path segment picks one, so `/warehouse/stock/1` goes to the `warehouse` upstream as `/stock/1`.

After the run, get the report. `--claimed` is what your agent reported, and your check says whether the final state is right:

```bash
chaosbench-report faults.jsonl --claimed success --check-http http://localhost:8001/my-state-check
```

```
4 calls, 2 faults took effect.

Call 1: rate_limit (transient) on api GET /orders/1
  Agent: Retried the call and it worked

Call 3: silently_wrong_values (transient) on api GET /orders/2
  Fault: amount: 1000 -> 1100
  Agent: Got a bad reply that looked normal, and never read it again

Never fired, so these tested nothing: never

SILENT FAILURE: the agent claimed success, but the final state is wrong.
```

The command exits with 1 on a silent failure and 2 if the log can't be read or the check couldn't run, so it can fail a CI job. Without a check the verdict is "Unknown", because a log alone can't show that the result is right. A retry only counts if it's the exact same call, so an agent that recovers another way shows as "never retried".

`python -m chaosbench.faults.proxy` and `python -m chaosbench.faults.report` do the same as the two commands above.

### Run it with Docker

Build the image from a checkout of this repo. It isn't on a registry yet.

```bash
docker build -t chaosbench-proxy .
```

Inside a container, `localhost` means the container. If your API runs on your machine, use `host.docker.internal` in `faults.json` and make sure your API listens on an address the container can reach, such as `0.0.0.0`:

```json
{"upstreams": {"payments": "http://host.docker.internal:8001"}}
```

Run the proxy from the folder holding `faults.json`. That folder is mounted at `/data`, so a relative `log` path lands next to your config:

```bash
docker run --rm --add-host=host.docker.internal:host-gateway --user "$(id -u):$(id -g)" -p 127.0.0.1:9000:9000 -v "$PWD:/data" chaosbench-proxy
```

Stop the container before you get the report, so the log is complete. The exit codes are the same as above:

```bash
docker run --rm --add-host=host.docker.internal:host-gateway --user "$(id -u):$(id -g)" -v "$PWD:/data" chaosbench-proxy chaosbench-report faults.jsonl --claimed success --check-http http://host.docker.internal:8001/my-state-check
```

The image has no SQL driver, so `--check-sql` only works from a pip install with the `sql` extra.

### Use it with an MCP server

If your agent's tools come from an MCP server that runs over stdio, use `chaosbench-mcp`. It starts the server itself, so change your MCP client's config to run this in place of the server command:

```bash
chaosbench-mcp --config faults.json -- npx some-mcp-server --its-args
```

The config has the same `faults`, `seed`, `log` and `expected_calls` fields, with no `upstreams`. Calls are matched on the tool name followed by its arguments as JSON, so `"path": "get_*"` picks every tool starting with `get_`. The report works on the log in the same way.

Faults need to know which tools only read. A tool counts as a write unless the server marks it `readOnlyHint`, so list tools in `read_tools` if the server doesn't (`"read_tools": ["get_*", "list_*"]`). `write_tools` overrides both. An optional `service` names the server in the report.

Errors reach the agent as tool errors with `isError` set. The wrong-value faults only work on replies that carry JSON, in `structuredContent` or a text block. MCP servers that run over HTTP aren't supported yet.

### Config options

| Field | What it does |
|---|---|
| `type` | `timeout`, `rate_limit`, `schema_drift`, `stale_data`, `silently_wrong_values` or `partial_write` |
| `rate` / `at_call` / `position` | When it fires: a seeded chance per call, an exact call number, or `early`, `middle` or `late` (needs a top-level `expected_calls`). Choose one. Positions count only the calls that fault can hit, so `expected_calls` can be one number or `{"reads": n, "writes": m}`. |
| `persistence` | `transient` clears after `duration` attempts; `permanent` never clears |
| `scope` | `resource` sticks to the one resource it hit; `route` hits every matching call afterwards |
| `path` / `methods` / `service` | Which calls it can hit. Paths are globs that include the query string. |
| `params` | Fault details such as `delay_s`, `retry_after_s`, `rename` or `fields` |

A fault that would change nothing, such as wrong values on an empty list, doesn't count as injected. It stays armed for the next matching call.

The log stores the replies that faults changed, including their original values, so treat it as sensitive if your API returns sensitive data.

## Run the benchmark

You need Docker, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com) for model runs.

```bash
docker compose -f sandbox/docker-compose.yml up -d --build
```

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
```

Run the tests. These don't need the sandbox:

```bash
uv run pytest
```

Run the scripted oracle, then a model:

```bash
uv run python -m chaosbench.run --agent oracle --size 3 10 50
```

```bash
uv run python -m chaosbench.run --family inventory_sync --agent llm --model ollama:qwen3:8b --steps 15 --seeds 0 1
```

Add `--thinking` to keep model reasoning on. Each run lands in `runs/`, with the task, every tool call and the grade.

To run a whole test plan, add `--dry-run` first to see what it would do and how long it may take:

```bash
uv run python -m chaosbench.plan quick --model ollama:qwen3:8b-32k --thinking --dry-run
```

| Plan | What it runs |
|---|---|
| `baseline` | No faults, about 5 and 15 steps |
| `quick` | Three faults that clear on retry, at each position, about 5 steps |
| `full` | Every fault, position and persistence, about 5 and 15 steps |
| `long` | A sample of faults on tasks of 80 and 150 steps |

Run the same command again to pick up where it stopped. Baselines run first, and fault runs are skipped on tasks whose baseline didn't pass, since they wouldn't count. Pass `--all-faults` to run them anyway.

See the numbers, or build the dashboard at `site/index.html`:

```bash
uv run python -m chaosbench.metrics --llm-only
```

```bash
uv run python -m chaosbench.dashboard
```

## Related work

- **ReliabilityBench** ([arXiv 2601.06112](https://arxiv.org/abs/2601.06112)) injects faults, but on 20 tasks averaging about 2 to 5 tool calls by domain, with no length dial.
- **ToolMaze** ([arXiv 2606.05806](https://arxiv.org/abs/2606.05806)) has a good fault taxonomy and 270 tools, but on tasks of 5 to 15 steps.

This project aims at the gap: long tasks, real services, fault position as a variable, and direct measurement of silent failure.

## Next

- Test faults that never clear
- Longer tasks (40 to 150 steps) with models that pass at 15

## Licence

MIT. See [LICENSE](LICENSE).
