# Spec reference

An agent is one YAML file in `specs/`. `paf chat secure_assistant` loads
`specs/secure_assistant.yaml`; subagent and background-agent specs live in
subfolders and resolve by bare name the same way.

A spec has two kinds of keys:

- **pydantic-ai keys** (`name`, `model`, `instructions`, `model_settings`,
  `capabilities`, …) are read by pydantic-ai's `AgentSpec`.
- **paf keys** (everything else on this page) configure paf's capabilities.
  A block only takes effect when the agent's **profile** includes the
  capability it configures. A `shell:` block on a profile without `Shell` does
  nothing.

Every block is optional. An absent block or key falls back to the default listed
here. Unknown keys inside most blocks are ignored, so older specs keep loading.
The security policies are the exception: `gating`, `guardrails.injection` and
`shell.command_policy` **refuse to load** when malformed or when they contain an
unknown key, because a half-applied security policy is worse than none.

Paths accept `~`. Relative paths in blocks that take a root are relative to the
repository root.

Each capability's behaviour (tools, data, limits) is in
[Capabilities](capabilities/README.md); this page is only the knobs.

Contents: [Identity and model](#identity-and-model) ·
[Run limits](#run-limits) · [Files and code](#files-and-code) ·
[Execution](#execution) · [Security](#security) · [Memory and recall](#memory-and-recall) ·
[Context](#context) · [Web and vision](#web-and-vision) ·
[Orchestration](#orchestration) · [Benchmark prompts](#benchmark-prompts)

---

## Identity and model

### `name`

The agent's name. Keep it equal to the file name.

### `profile`

**Required.** The capability allowlist for this agent: which capabilities may be
built at all. `build_agent` raises if a spec declares no profile, or names one
that isn't registered, so a typo can never widen what an agent can do.

| Profile | For | Includes |
| --- | --- | --- |
| `assistant` | your own everyday agent (no shipped spec uses it) | conversation, memory, files, shell, git, codebase map, vault, web, browser, vision, skills, subagents, planning, scheduled tasks, push |
| `demo` | trying new things | everything in `assistant`, plus MCP |
| `secure` | high-stakes work | persistence, conversation search, compaction, scoped files, sandboxed Python, workspace, output limits, and all three guards (InjectionGuard, ToolGating, Secrets). No shell, no network, no memory. |
| `longmemeval` | the memory benchmark | the minimum it needs |

Subagent leaves use their own profiles (`researcher`, `coding`). The definitions
live in `src/paf/capabilities/profiles.py`.

### `model`

The model, as `provider:model`. Anything pydantic-ai accepts works. Three
prefixes get paf's own clients, with a 120s read timeout and no SDK retries, so
a stalled server fails instead of hanging the turn:

| Prefix | Server |
| --- | --- |
| `openrouter:<slug>` | OpenRouter; needs `OPENROUTER_API_KEY` |
| `ollama:<tag>` | `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`) |
| `local:<model>` / `local-<name>:<model>` | Any OpenAI-compatible server (llama.cpp `llama-server`, NInfer, vLLM, ...) |

`local:` uses the default endpoint and `local-<name>:` a named one, so specs
can target several local servers. `<name>` is lowercase letters and digits,
starting with a letter. `<model>` goes to the server as-is and may contain
colons. Each endpoint reads its settings from the environment, with the prefix
`LOCAL_` for the default endpoint and `LOCAL_<NAME>_` for a named one:

| Variable | Default | Meaning |
| --- | --- | --- |
| `…BASE_URL` | `http://127.0.0.1:8080/v1` for `local:`; required for a named endpoint | The server's `/v1` URL |
| `…API_KEY` | `local` | Sent as the API key; most local servers ignore it |
| `…TIMEOUT` | `120` | Read timeout in seconds |
| `…MAX_CONCURRENCY` | no limit | At most this many requests in flight to the endpoint at once, across every agent in the process |

Set `MAX_CONCURRENCY` when the server runs fewer requests at a time than paf
might send, for example a one-slot server shared by the main agent and
subagents. Requests then wait in paf instead of in the server's queue, where
the read timeout would count the wait. A missing or invalid setting, or a
malformed `local…` string, is an error when the agent is built, so a bad
subagent spec fails when the roster loads.

Subagent leaves, the background agents (memory, thread summarizer, keyword
curator) and the `visual.model` call build their models the same way, so a
leaf can run on a named local endpoint with `model: local-coder:<model>`.

### `instructions`

The system prompt. A string or a list of strings. Capabilities append their own
instructions (how to use their tools, what the runtime will refuse) after it.

### `model_settings`

Passed to the model as-is (`temperature`, `max_tokens`, provider-specific keys
such as `openrouter_reasoning` or `extra_body`). Absent means pydantic-ai's
defaults.

### `capabilities`

pydantic-ai native capabilities declared directly in YAML (for example
`StepPersistence`, web search, thinking). Only types the profile allows will
resolve.

### Other pydantic-ai keys

`description`, `retries`, `end_strategy`, `tool_timeout`, `metadata`,
`output_schema`, `deps_schema` are pydantic-ai's own; see its `AgentSpec`.
PAF defaults agent output and tool retries to 3 when omitted. A spec may set
`retries` to an integer or separately configure `tools` and `output`; explicit
per-tool retry limits still apply. These are model-correctable retries, not
automatic network retries.

---

## Run limits

### `usage_limits`

| Key | Default | Meaning |
| --- | --- | --- |
| `request_limit` | `50` (pydantic-ai's) | Most model requests one turn may make before it stops. |

### `approvals`

| Key | Default | Meaning |
| --- | --- | --- |
| `timeout` | `600` | Seconds an approval request waits for a person before the call is denied. |

See [Approvals](security/approvals.md).

---

## Files and code

### `filesystem`

The file tools (`read_file`, `write_file`, `edit_file`, `list_directory`,
`search_files`, `find_files`, `file_info`, `create_directory`). They are always
confined to `root_dir`: no `..` traversal, no escaping through symlinks, and
`.git/`, `.env`, key files and [git hook directories](security/sandbox.md#git-hooks)
are read-only.

| Key | Default | Meaning |
| --- | --- | --- |
| `root_dir` | repository root | The only directory the tools can reach. |
| `deny_secret_files` | `false` | Refuse to read, write, list or search credential files at any depth (`.env*`, keys, `.ssh/`, …; [the list](security/sandbox.md#secret-files)). |
| `denied_patterns` | `[]` | Extra globs (relative to the root) the tools refuse entirely. |
| `read_only` | `false` | Offer only the read tools: no `write_file`, `edit_file` or `create_directory`. Shell, Python and git can still change files. A subagent leaf inherits `true` from its parent and can't turn it off. |

### `git`

| Key | Default | Meaning |
| --- | --- | --- |
| `root` | repository root | The repository the git tools operate on. Paths are confined to it. |

### `codebase_map`

| Key | Default | Meaning |
| --- | --- | --- |
| `scan_root` | repository root | The tree to index. The index is built on demand and kept fresh. |

### `vault`

A folder of Markdown notes (an Obsidian vault, say).

| Key | Default | Meaning |
| --- | --- | --- |
| `root` | `data/vault/` | The vault directory. Your real vault is reached only by naming it here. |
| `allow` | whole root | Glob subtrees the agent may use. |
| `deny` | none | Glob subtrees it may not. Deny wins over allow. |

### `workspace`

The `<workspace>` block the model sees every turn: where each tool family's
relative paths start, and the user's time zone.

| Key | Default | Meaning |
| --- | --- | --- |
| `expose_paths` | `true` | `false` hides host paths (your home directory, the tool roots) from the model. Use it for locked-down agents. |
| `notes` | `[]` | Extra lines added to the block (for example, "Projects live under ~/projects"). |
| `project_roots.within` | off | The `within` list holds allowed absolute parent directories for project roots, such as `[~/projects]`. An absent block or `within: []` disables the feature. Invalid policy raises an error. When enabled, file tools, shell, Python, git, and codebase map follow the conversation’s project root; a broken root refuses the turn. Vault and skills keep their agent roots. |

To opt in, choose the host directories where this agent may use project roots:

```yaml
workspace:
  project_roots:
    within: [~/projects]
```

Each project has one optional root shared by file tools, shell, Python, git, and
codebase map. A project without a root, or an unassigned conversation, uses the
spec's tool roots. An archived project keeps its root. In a directory outside a
Git work tree, Git tools are omitted and the workspace block explains why.
A delegated leaf's explicit `filesystem.root_dir` overrides the project for all
five tools; otherwise those tools follow the parent project's root.

The policy is checked on assignment and reread at every turn start. Symlinks are
resolved before checking containment. Missing directories, roots outside the
policy, and missing assigned project records refuse execution with a repair
message. Invalid policy also raises an error; it never silently disables the
feature. Only an absent `project_roots` block or explicit `within: []` turns it off.

Project/root changes apply on the next turn. The session retains its loaded
model, instructions, and other capability settings across root rebuilds; start
a new session to load changes to those settings. Wait for delegated tasks and
background shell commands to finish before changing project roots or policy.
Memory consolidation, keyword curation, and thread summarization are independent
of these roots and continue normally.

---

## Execution

### `shell`

`run_command` (foreground) and `start_command` (background).

| Key | Default | Meaning |
| --- | --- | --- |
| `cwd` | repository root | Where commands run. |
| `allow_interactive` | `false` | Permit commands classified as interactive, including SSH. Must be a boolean. Command approval rules still apply; this does not provide an interactive terminal. |
| `background_commands` | `true` | Expose detached shell commands. Set `false` for a foreground-only shell; the agent itself can still run in the background. |
| `default_timeout` | `30` | Seconds a `run_command` call may run when the model doesn't ask for more. Must be a positive number. |
| `executor` | `backend: local` | Where commands execute: on the host, or in a Docker container. See [`executor`](#executor). |
| `command_policy` | none | What happens to each command before it runs: allow, ask for approval, or block. See [Shell command policy](security/shell-command-policy.md). |

With no `command_policy`, the shell falls back to a first-word deny-list:
`rm rmdir mkfs dd format shutdown reboot halt poweroff init`. That list only
checks the first word, so `ls; rm x` gets through it. Use `command_policy`
instead. A `command_policy` replaces the deny-list.

### `python`

`run_python`: model-written Python, run in a throwaway Docker container.

| Key | Default | Meaning |
| --- | --- | --- |
| `cwd` | repository root | The workspace mounted into the container. |
| `allow_unsandboxed` | `false` | `true` permits `executor.backend: local` (running on the host). Leave it off. |
| `default_timeout` | `30` | Seconds a call may run when the model doesn't ask for more. |
| `max_timeout` | `120` | The most a call may ask for. |
| `executor` | see below | Overrides the strict defaults, key by key. |

`run_python`'s executor starts from the strictest settings: `backend: docker`,
`mode: run` (a fresh container per call), `workspace_readonly: true`, a 64 MB
non-executable `/tmp`, and `max_writable_size: 100m`.

### `executor`

Used under `shell:` and `python:`. Docker keys are ignored with `backend: local`.
Asking for Docker on a host without it **fails at build time**; it never falls
back to running on the host.

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `local` (shell), `docker` (python) | `local` runs on the host; `docker` runs in a locked-down container. |
| `mode` | `exec` (shell), `run` (python) | `exec`: one long-lived container, state persists between commands. `run`: a fresh container per command. |
| `image` | `python:3.12-slim` | Container image. |
| `network` | `none` | Docker network. `none` means no network at all. |
| `user` | your uid:gid | The container user. Never root. |
| `read_only` | `true` | Read-only root filesystem. |
| `memory` | `1g` | Memory limit. |
| `cpus` | `1.0` | CPU limit. |
| `pids_limit` | `256` | Process limit (stops fork bombs). |
| `workspace` | `/workspace` | Where `cwd` is mounted inside the container. |
| `workspace_readonly` | `false` | Mount the workspace read-only. |
| `writable` | `[]` | Workspace subpaths that stay writable when the workspace is read-only (for example `[out]`). |
| `max_writable_size` | none | Cap on what a call may leave in `writable` paths (`100m`, `1g`, or bytes). Needs `mode: run`. |
| `tmpfs` | `[]` | Extra tmpfs mounts (`/tmp:rw,size=64m,noexec`). |
| `exclude` | [secret files](security/sandbox.md#secret-files) | Files blanked inside the container: the real file stays on the host and an empty one is mounted over it. |
| `prepare_python` | `false` | For a foreground-only Docker shell, create a separate per-run Python environment in an online setup container and run commands in a child-owned offline container. |
| `setup_command` | uv setup | Trusted setup command for `prepare_python`. The default creates a venv, installs uv, and runs `uv sync --locked` against the project. |
| `setup_timeout` | `300` | Maximum seconds for Python environment preparation. |

`prepare_python` also handles JS projects when setup installs them the way the
sandbox expects: everything setup installs goes under `/paf-coding`, and each
`/paf-coding/js/<dir>/node_modules` is mounted over the project's
`<dir>/node_modules` for the offline commands. The image in
[`docker/coding-sandbox`](https://github.com/landonmclain/paf/blob/main/docker/coding-sandbox/Dockerfile) (Python 3.12 + uv,
Node 22 with npm, pnpm and yarn 1, git) ships a setup script that does this:

```yaml
shell:
  background_commands: false
  executor:
    backend: docker
    prepare_python: true
    image: paf-coding:py312-node22   # docker build -t paf-coding:py312-node22 docker/coding-sandbox
    setup_command: paf-prepare
    setup_timeout: 600
    memory: 4g          # JS builds need more than the 1g default
    cpus: "4"
    pids_limit: 1024    # Node worker threads count against this
```

`paf-prepare` runs `uv sync --locked` for the first `uv.lock` in the root,
`backend/`, `server/` or `api/`, and installs JS packages (`npm ci`,
`pnpm install --frozen-lockfile` or `yarn install --frozen-lockfile`) for each of
the root, `frontend/`, `web/`, `client/`, `ui/` and `app/` that has a lockfile.
A project without lockfiles still gets a sandbox, just without dependencies.
Builds that fetch from the network (such as `next/font/google`) fail offline.

See [Sandbox](security/sandbox.md).

---

## Security

Each of these needs its capability in the profile; today only `secure` has them.

### `gating`

Per-call allow / approve / block rules for any tool, optionally conditioned on
a path argument. See [Tool gating](security/tool-gating.md).

### `guardrails`

| Key | Meaning |
| --- | --- |
| `injection` | Prompt-injection screening of tool results. See [Prompt injection](security/prompt-injection.md). |

### `secrets`

| Key | Default | Meaning |
| --- | --- | --- |
| `allowed` | unrestricted | Environment variables a `$SECRET:NAME` handle may resolve. `[]` resolves nothing. Absent means any variable may be named (the legacy behaviour). |

See [Secrets](security/secrets.md).

---

## Memory and recall

### `memory`

| Key | Default | Meaning |
| --- | --- | --- |
| `consolidate_turns` | `5` | Complete user turns between background consolidation passes. |
| `consolidate_every` | `30` | Legacy, in minutes; accepted but no longer gates anything. Use `consolidate_turns`. |
| `max_memory_size` | `65536` | Characters of `MEMORY.md` injected per request, at most. |
| `pairwise_review` | `true` | Run the pairwise reviewer (merge duplicates, apply updates) after each pass. |
| `render` | scoped defaults | Token budgets for the scoped render: `global_tokens` (2000), `project_tokens` (2500), `history_tokens` (1000), `mentioned_tokens` (300), `history_days` (30), `mentioned_max` (5), `redundancy` (0.8). |

### `search`

`search_conversation_history`: BM25 over the full transcript.

| Key | Default | Meaning |
| --- | --- | --- |
| `max_matches` | `10` | Hits returned. |
| `context_lines` | `5` | Lines of context around each hit. |
| `bm25_k1` | `1.5` | BM25 term-frequency saturation. |
| `bm25_b` | `0.75` | BM25 length normalisation. |
| `scope` | `conversation` | `conversation` searches this conversation; `all` searches every conversation in the run store. |

### `keywords`

Relevance hints: short pointers to matching skills and notes, injected per turn
with no model call.

| Key | Default | Meaning |
| --- | --- | --- |
| `inject` | `true` | `false` builds the capability but injects nothing. |
| `top_k` | `3` | Most hints per turn. |
| `min_score` | `2.5` | Score floor for a hint. |
| `query_turns` | `2` | Recent user prompts the match reads. |
| `curate` | `false` | Maintain the vocabulary in the background. This sends skill and note digests to the model provider, so it's off unless you opt in. |
| `curate_limit` | `25` | Sources curated per pass. |
| `curate_cooldown_s` | `300` | Minimum seconds between passes. |

---

## Context

### `compact`

Keeps long conversations within budget. Compaction trims at turn boundaries and
never cuts into the turn in progress.

| Key | Default | Meaning |
| --- | --- | --- |
| `target_tokens` | `4000` | Live history size that triggers the emergency mid-turn ladder. Set high (a large share of the context window) for live use. |
| `turn_boundary` | `true` | Trim at the start of each turn, so the prompt prefix stays stable (and cached) for the whole turn. `false` is the old mid-turn behaviour. |
| `turn_boundary_target` | `target_tokens` | Routine budget for the turn-boundary trim. |
| `window_max_messages` | `10` | Messages examined before the oldest are evicted. |
| `window_keep_messages` | `20` | Recent messages kept after eviction. |
| `clear_tool_max_tokens` | `500` | Above this size, an old tool result may be collapsed to a placeholder. |
| `clear_tool_keep_pairs` | `4` | Most-recent tool call/result pairs that are never cleared. |
| `min_clear_tokens` | none | Skip a clear that reclaims fewer tokens than this. Clearing rewrites history and invalidates the prompt cache from that point, so a tiny reclamation costs more than it saves. |
| `clamp_max_part_tokens` | `50000` | A single message part larger than this is cut to head and tail. |
| `clamp_head_chars`, `clamp_tail_chars` | `2000` each | What a clamp keeps. |

---

## Web and vision

### `web`

| Key | Default | Meaning |
| --- | --- | --- |
| `search_domains` | a list of documentation sites | Domains `fetch_web_page` may pull into context. Search itself is never restricted. |
| `search_backend` | `auto` | `auto` (Tavily if `TAVILY_API_KEY` is set, else DuckDuckGo), `tavily`, or `duckduckgo`. |

### `browser`

| Key | Default | Meaning |
| --- | --- | --- |
| `allowed_domains` | `localhost`, `127.0.0.1`, `::1` | Hosts (and their subdomains) the browser may reach. A non-empty list replaces the default. |
| `block_private_addresses` | `true` | Refuse loopback, private and link-local addresses even when allowlisted. `false` lets an allowlisted private host through. Cloud metadata (`169.254.169.254`) is always refused. |

Because the default allowlist is loopback and loopback is a private address, the
default browser reaches nothing until you list a host (and, for a local one, set
`block_private_addresses: false`). See [Web and vision](capabilities/web-and-vision.md#browser).

### `visual`

| Key | Default | Meaning |
| --- | --- | --- |
| `model` | none | The vision model that describes images. Absent means images go to the main model unchanged. A `visual:` block without `model` is an error. |
| `model_settings` | none | Settings for the vision calls. |

---

## Orchestration

### `subagents`

| Key | Default | Meaning |
| --- | --- | --- |
| `agents` | `[writer_subagent]` | Leaf specs the agent may delegate to. |
| `max_concurrent` | `5` | Background tasks per conversation. |

### `skills`

| Key | Default | Meaning |
| --- | --- | --- |
| `libraries` | `data/skills/` | Directories scanned for `SKILL.md` files. |

### `mcp`

| Key | Default | Meaning |
| --- | --- | --- |
| `config` | none | Path to a Claude-Desktop-style `mcpServers` JSON. Servers and their credentials live there, not in the spec. Needs the `demo` profile. |

---

## Benchmark prompts

Read only by the benchmark harness: `search_only_instructions`,
`search_only_no_readturn_instructions`, `thread_summary_instructions`. Each
replaces or extends `instructions` for one experimental arm. Background-agent
specs also use `retries` and `max_item_chars`.
