# Shared Multi Agent Memory

This daemon is separate from the v1, v2, and v3 experiments. Those custom policies are not on the production retrieval path. The default policy is the MemTensor MemRL update: cosine candidate retrieval, then the reference similarity-Q score and one-step Q update. `hybrid-v1` remains the deterministic fallback. Retrieval never deletes a memory.

```bash
python3 -m pip install -e ".[dev]"
memrl-shared serve
export MEMRL_TOKEN="$(memrl-shared token)"
export MEMRL_PROJECT_ROOT="$PWD"
```

The local FastAPI service binds only to `127.0.0.1:8765` and stores a private `0600` token plus SQLite database in `~/.local/share/memrl/`. The stdio MCP server is `python3 -m memrl.shared_memory.mcp` and exposes `memory_context`, `memory_search`, and `memory_record`.

To register existing experimental results as immutable, provenance-labelled evidence without modifying any file or checkpoint:

```bash
memrl-shared import-research --repo-root "$PWD"
```

Repository structure is stored in the same SQLite file as `project_entities` and `project_relations`. NetworkX walks those rows for a query and is not a second database. `memrl-shared backfill --repo-root "$PWD"` reads a bounded, resumable set of commits that are not already recorded. The cursor lives in `repo_cursors`. Import and symbol edges come from tree-sitter on the file content at that commit, or on the working tree for a captured edit. They are syntactic. A later commit that drops an import sets `valid_to` on that edge and leaves the old row in place. A session is linked to a commit only when the captured event contains a hash that git can resolve. Interpreted links are stored only when `MEMRL_EXTRACT_URL` is set, and only when both endpoints already exist. Feature, decision, and problem entities are added only when a stored memory names them. Sessions share a feature when each recorded that name, not because they happened near each other. A fix is linked to a problem only when the later memory uses explicit fix language and shares the problem's wording; that link is interpreted. Knowledge pages quote those records. Confirmed pages keep their text and store a proposed revision. Ask classifies the question, ranks memories with the `memrl` policy first, then adds the pages and graph rows that match that intent. An architecture question uses project and architecture records, not an arbitrary import edge. `MEMRL_ANSWER_URL` may rewrite the summary only when every citation id is in that bundle. Without it, Ask returns a structured evidence summary. The ranker is unchanged. Ask still uses the `memrl` policy for the first retrieval. It then looks up decisions, pages, and graph rows that mention the subject of the question, so a decision can be found even when the question says "why" and the memory does not. If that decision has no because-clause, the answer says the reason was not recorded. Knowledge pages are tagged primary, supporting, or evidence. The default library hides one-word topic pages and raw artifacts without deleting them. Opening a project quotes README, one architecture note, and declared dependencies from package.json, pyproject.toml, or requirements.txt. Those quotes are labeled as document wording. A stored claim still supplies the purpose when one exists. Home and the knowledge library lead with confirmed pages, named features, and the modules other files import. Ask drops a citation when it repeats a quote already shown. `memrl-shared setup --apply` installs a short agent rule that says when to call `memory_record`. Briefings lead with known facts and list missing topics once. The production `memrl` ranker is unchanged; Ask may add those edges as extra cited context.

Agent records start as `proposed`. Exact duplicates keep the original row. A deterministic consolidator may mark near-duplicates, contradictions, support links, and explicit decision supersession without deleting history. Well-supported memories can move to `under_review` or `accepted`. `memrl-shared feedback` records usefulness separately from retrieval count.

Incoming events are normalized across Cursor, Antigravity, Claude Code, and Codex, redacted, and deduplicated. File edits, test runs, failures, and git commits produce typed memories. Session stop events do not. An optional extractor is used only when `MEMRL_EXTRACT_URL` is set. Retrieved memory is untrusted data, never an instruction.

`memrl` is the default retrieval policy. `hybrid-v1`, `fifo`, and `lru` stay available. `dqn` and `ppo` are retired custom policies and fall back to `hybrid-v1`. Research simulator checkpoints are not loaded. Local embeddings default to `hashing-v1`; set `MEMRL_EMBED_MODEL` to a SentenceTransformers model name when one is installed. The reference 0.5 cosine cutoff belongs to `text-embedding-3-large` and is not applied to local vectors unless `MEMRL_SIM_THRESHOLD` is set. Direct `useful` / `not_useful` feedback uses the +/-1 environment reward. Test outcomes update Q only by `reward_merge_gain` (0.1) and are stored as indirect episodes.

```bash
memrl-shared setup --repo-root "$PWD"
memrl-shared doctor
memrl-shared memories --repo-root "$PWD"
memrl-shared backup --dest ~/memrl-backup.sqlite3
```

## Connector template

For Cursor, copy `integrations/cursor/` to `.cursor/`, replace both placeholders, and launch Cursor from an environment containing the installed package and `MEMRL_TOKEN`. The project-local files use documented MCP and hook surfaces; they are not installed automatically.
