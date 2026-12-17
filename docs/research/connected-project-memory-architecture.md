# Connected project memory — research and integration study

Date: 2026-11-10. This is a design study. It does not change schemas, retrieval, or application behavior.

Inspected source, not only documentation:

| Project | What was read | Pin |
|---|---|---|
| A-MEM | Shallow clone of `https://github.com/agiresearch/A-mem` | `ceffb86`, 2025-12-12 |
| Microsoft GraphRAG | Shallow clone of `https://github.com/microsoft/graphrag` | `34b2b67`, 2026-11-01, package version 3.3.0 |
| NetworkX | Shallow clone of `https://github.com/networkx/networkx` | `e59d718`, 2026-11-04, `__version__` `3.7.1rc0.dev0` |
| LlamaIndex property graph | Raw files from `main` of `https://github.com/run-llama/llama_index` | `5f95c79fc38b`, 2026-11-10. A sparse clone of the tree did not check out. |
| Repository Memory | arXiv `2510.01003` and the ICLR 2026 paper text. No implementation repository was found. | Paper says code will be released upon publication. |
| MemRL product | `memrl/shared_memory/` in this repository | Working tree on 2026-11-10 |

## A. Executive recommendation

Build a **constrained hybrid** and do not adopt A-MEM, GraphRAG, or LlamaIndex as runtime dependencies.

Keep SQLite as the only store. Keep `select_memrl` in `memrl/shared_memory/research_rl.py` as the production ranker. Add a typed, evidence-bearing graph as new tables read by a short-lived NetworkX graph. Borrow three ideas, not three frameworks:

1. From A-MEM, the memory-note shape (keywords, context, tags, links) and the habit of looking at a few neighbors when a new memory arrives. Do not copy its in-place rewrite of neighbor text.
2. From GraphRAG, typed entity and relationship extraction, plus optional community summaries for broad questions. Do not copy Leiden-on-parquet, gleaning loops, or the GraphRAG package.
3. From the Repository Memory paper, two facts the current hooks do not have: real git history, and summaries of files that actually change often. Reimplement that locally. There is no public module to import.

NetworkX is the right computational layer. It is BSD-3-Clause, already used inside GraphRAG, and small enough for one developer repository. LlamaIndex's property-graph index is a cleaner API than GraphRAG's pipeline, but it is not better enough to justify `llama-index-core` and a second graph store.

The first useful slice is structural and temporal, with almost no model calls: sessions, files, commits, and imports become entities and typed edges with provenance. Model-written interpretation is a later, optional pass stored as proposed knowledge, never as a silent overwrite.

## B. Research implementation comparison

### A-MEM

Reusable surface, from `agentic_memory/memory_system.py`:

- `MemoryNote` holds `content`, `keywords`, `links`, `context`, `category`, `tags`, `timestamp`, `last_accessed`, `retrieval_count`, and `evolution_history`.
- `AgenticMemorySystem.analyze_content` asks an LLM for keywords, one-sentence context, and tags.
- `process_memory` retrieves `k=5` neighbors and asks the LLM for `should_evolve`, `strengthen` (add links and replace tags), or `update_neighbor` (replace neighbor `context` and `tags`).
- `search_agentic` returns the vector hits and then walks `links`.
- `LLMController` supports OpenAI (`gpt-4o-mini` by default) and Ollama through LiteLLM.

What cannot be reused as a library:

- `ChromaRetriever` is constructed in `__init__`. `requirements.txt` requires `chromadb`. Adding the package would add a second store. Chroma's own license, read from `chroma-core/chroma` `LICENSE`, is Apache-2.0.
- The neighbor update writes new context onto the existing note. `evolution_history` is a field, but `process_memory` never appends to it. That violates MemRL's rule against silent overwrite.
- Neighbor identity is unsafe. `find_related_memories` returns Chroma rank indexes. `update_neighbor` then indexes `list(self.memories.values())[i]`. Dict order is not the retrieval order. Suggested link ids are whatever strings the model returns. This is not an evidence-grounded linker.
- `consolidate_memories` drops the Chroma collection and reinserts every note. That is a full rebuild, not an incremental update.
- `self.memories` is a process-local dict. Nothing here is SQLite.

Adaptation that is worth doing: when a new `shared_memories` row is written, optionally attach keywords and tags in `metadata_json`, and insert `memory_links` rows only when the target id exists in the same project and the link cites the source memory. Neighbor context changes become a new proposed knowledge revision, not an update of the old body.

### Microsoft GraphRAG

Inspected package `packages/graphrag` at version 3.3.0.

The indexing workflow is real code, not a diagram:

- `index/workflows/extract_graph.py` calls `index/operations/extract_graph/extract_graph.py`, which runs `GraphExtractor` per text unit. The prompt in `prompts/index/extract_graph.py` emits `("entity"<|>name<|>type<|>description)` and `("relationship"<|>source<|>target<|>description<|>strength)`, then `CONTINUE_PROMPT` / `LOOP_PROMPT` gleanings.
- `index/workflows/extract_graph_nlp.py` is the cheaper path: noun phrases via `build_noun_graph`, spaCy or a configured extractor, no LLM.
- `index/operations/cluster_graph.py` calls `graphs/hierarchical_leiden.py`, which calls `graspologic_native.hierarchical_leiden`. NetworkX is not the community algorithm.
- `index/workflows/create_community_reports.py` summarizes those communities with another LLM.
- Local search (`query/structured_search/local_search/mixed_context.py`) maps a query to entities, then packs relationships, covariates, community reports, and source text units.
- Global search reduces over community reports.
- Incremental mode exists: `index/workflows/update_entities_relationships.py` reads previous, delta, and output table providers and merges entities. Community workflows are then updated. Storage is parquet tables through `graphrag-storage`, not SQLite.

Do not depend on the distribution. `pyproject.toml` requires Python `>=3.11,<3.14`, `graspologic-native>=1.2,<1.3`, Azure identity and storage, `pandas~=3.0`, `numpy~=2.4`, `spacy`, `pyarrow`, and the sibling `graphrag-*` packages. MemRL currently declares Python `>=3.10` and does not want Azure.

Reusable without the package: the entity/relationship record shape, the idea of a source id on every extraction, the noun-phrase graph as a no-LLM baseline, and the local-versus-global query split. Copying prompt text requires keeping Microsoft's MIT copyright notice. The gleaning loop is a cost multiplier and should stay off by default.

### NetworkX

`networkx/algorithms/community/` in the inspected tree provides `louvain_communities`, `greedy_modularity_communities`, `asyn_lpa_communities`, and `girvan_newman`. It does not provide hierarchical Leiden. That algorithm is why GraphRAG depends on `graspologic-native`.

For a single project graph of sessions, files, decisions, and modules, NetworkX is enough:

- `MultiDiGraph` for typed, parallel edges.
- Edge attributes for `relation`, `evidence_id`, `valid_from`, `valid_to`.
- `descendants`, `shortest_path`, and `weakly_connected_components` for "what depends on this" and "what else moved with this".
- `louvain_communities` only when a broad question needs a component grouping. One level of communities is enough. Do not summarize those communities into summaries of summaries.

Load the graph from SQLite for the query, then discard it. Do not persist a NetworkX pickle beside the database.

Overhead: a few thousand nodes and tens of thousands of edges is ordinary for this library. No measurement was run on a MemRL database in this study.

### LlamaIndex property graph

Read from main, not from an installed package:

- `PropertyGraphIndex` in `llama-index-core/.../property_graph/base.py` runs `kg_extractors`, writes a `PropertyGraphStore`, and optionally embeds nodes in a separate vector store. The default store imported there is `SimplePropertyGraphStore`.
- `SimpleLLMPathExtractor` asks an LLM for free triples, capped by `max_paths_per_chunk` (default 10).
- `SchemaLLMPathExtractor` constrains entities and relations. The default schema is generic (`PERSON`, `ORGANIZATION`, `USED_FOR`, `PART_OF`), not a software schema.
- `ImplicitPathExtractor` uses structure already present on the node.
- `PGRetriever` unions sub-retrievers: vector, LLM synonym, text-to-cypher, and custom. Dedup is by node text.

This is the cleanest extraction API of the three. It is still the wrong dependency. Using it means accepting LlamaIndex's LLM, node, and storage abstractions, and either an in-memory graph or Neo4j/Nebula-style stores. MemRL already has the memories those nodes would duplicate. The schema extractor's prompt pattern can be copied into a small function beside `extract.py` if a local model is configured. The framework should not be imported.

### Repository understanding

"Improving Code Localization with Repository Memory" (arXiv 2510.01003, ICLR 2026) describes two stores and does not ship code. The paper states the source will be released upon publication. A GitHub search on 2026-11-10 did not find an implementation. Paper notes also mark the code as unavailable. Nothing from that work can be imported.

What the paper actually does, from the text:

- Episodic memory: up to 7,000 commits before a cutoff, with messages, timestamps, patches, and linked issues. Retrieval is query match against commit messages, then a drill-in to one commit.
- Semantic memory: the top 200 most-edited files, each summarized by an LLM that may look at dependencies. The appendix reports about $0.23 per file on GPT-4o, and about 45 minutes to build memory for SymPy (about 37 minutes crawling, 8 minutes summarization). Those figures are the authors' measurements on GPT-4o, not measurements on MemRL.
- The experiment improves LocAgent localization. It is not a project-memory product, and it assumes an issue-tracker link (`Fixes #123`) that MemRL does not capture.

Practical libraries that do exist:

- GitPython, BSD-style license confirmed from `gitpython-developers/GitPython` `LICENSE` (Redistribution clause, copyright Michael Trier and contributors). Use it to read commits, changed paths, and diffs. Do not shell out to unbounded history on every event.
- py-tree-sitter, MIT, copyright Max Brunsfeld and GitHub, confirmed from `tree-sitter/py-tree-sitter` `LICENSE`. Use it on files the current event or commit actually touched, to name functions, classes, and imports. Language grammars are separate packages and must be chosen per language. Python and TypeScript cover this repository. A full polyglot AST service is not required.
- Import graphs from tree-sitter are observed facts. Function summaries are interpretations and must be labeled as such.

LocAgent and Moatless are localization agents. They are out of scope. MemRL is not becoming an autonomous coding agent.

## C. Recommended architecture

```mermaid
flowchart LR
  subgraph evidence [Evidence]
    Hooks[Cursor and Antigravity hooks]
    Git[Git history via GitPython]
    Ast[Tree-sitter on changed files]
  end
  subgraph sqlite [SQLite source of truth]
    Events[shared_events]
    Memories[shared_memories]
    Links[memory_links]
    Entities[proposed project_entities]
    Rels[proposed project_relations]
    Pages[knowledge_pages]
  end
  subgraph derive [Derived, discardable]
    Nx[NetworkX MultiDiGraph]
    Rank[existing memrl ranker]
  end
  Hooks --> Events --> Memories
  Git --> Entities
  Ast --> Entities
  Memories --> Links
  Entities --> Rels
  Memories --> Pages
  Rels --> Nx
  Memories --> Rank
  Rank --> Answer[Ask, Timeline, Knowledge]
  Nx --> Answer
```

Six layers, mapped onto that flow.

### Layer 1 — Evidence ingestion

Already captured, through `hook.py` → `normalize.py` → `store.event` → `extract.py`:

- Session start and stop, when the agent sends them.
- File edit, delete, and rename as path observations. No diff.
- Tool name and a short command.
- Git commit subject only when the command line contains `git commit -m`.
- Pytest or npm test outcome, a short result line.
- Optional hint lines classified by regex.
- Optional `MEMRL_EXTRACT_URL`.

Worth adding, because the questions in the brief cannot be answered from hook text alone:

- The commit recorded by Git itself: hash, parents, author time, changed paths, and a size-capped diff. This is observed.
- Imports and symbol names in those changed paths. Observed.
- File-edit frequency, computed from commits, not from the model. Observed.

Not worth collecting yet: full terminal transcripts, embeddings of every file, issue-tracker crawls, or a second copy of the working tree. Cursor and Antigravity payload verification is a separate task and was not repeated here.

### Layer 2 — Structured extraction

Two grades of record:

| Grade | Examples | Who may write it |
|---|---|---|
| Observed | path edited, commit hash, import edge, test exit text, session id | Deterministic code |
| Interpreted | "this feature is the timeline", "this decision is why", entity descriptions | Optional local model, stored as `proposed` |

Interpreted rows must point at one or more observed ids. If the model is unavailable, observed rows still exist and the product still answers structural questions.

Do not run GraphRAG's gleaning loop. One extraction call per new session, or per changed file summary, is the ceiling for an individual developer.

### Layer 3 — Connected memory

Extend `memory_links` rather than inventing a parallel link store for memory-to-memory edges. Add project entities only where the endpoint is not a memory: files, symbols, commits, features.

Allowed relations are a closed set. Similarity is not a relation. A-MEM's `strengthen` action is allowed only when the target id is a real row. GraphRAG's free-text relationship description can sit in `note`, but the `relation` column stays typed.

Initial relation set:

- `session_modified_file`
- `commit_changed_file`
- `module_imports_module`
- `symbol_defined_in_file`
- `memory_supports_memory` (already `supports`)
- `memory_contradicts_memory` (already `contradicts`)
- `memory_supersedes_memory` (already `supersedes`)
- `decision_about_entity`
- `session_recorded_memory`

Feature and bug entities are interpreted. They appear only after a human confirms a page, or after a model proposal is explicitly accepted. They are not inferred from cosine neighbors.

### Layer 4 — Temporal knowledge

Keep three times, and do not collapse them:

- `occurred_at`: when the commit, edit, or session happened.
- `recorded_at`: when MemRL stored the row. This is today's `created_at`.
- `valid_from` / `valid_to`: when a claim was considered current. Supersession sets `valid_to` on the old relation and inserts a new one. The old memory body stays.

`consolidate.py` already links `supersedes` and `contradicts` without deleting rows. That function remains the policy for memories. Entity facts follow the same pattern. A-MEM's `update_neighbor` does the opposite and is rejected.

Uncertainty is the existing memory status: `proposed`, `under_review`, `accepted`, `superseded`, `rejected`. Do not add a second confidence ontology.

### Layer 5 — Hierarchical understanding

There are four derived texts, each a `knowledge_pages` row or a session card, each citing ids:

1. Session card. Already implemented in `history.py` from events. No model required.
2. File or module page. Observed imports and commits, plus an optional one-paragraph summary.
3. Feature page. Only from memories and relations a person or an accepted proposal tied to that name.
4. Project overview. The existing `overview` compilation. It quotes memories. It must not be a summary of feature summaries.

Louvain communities, if used, group entities for navigation. They do not become another summary tier. GraphRAG's community-report-of-reports is the distortion path this design avoids.

### Layer 6 — Retrieval and reasoning

The production ranker does not move. `SharedMemoryStore.context` still calls `_memrl_rank` and `select_memrl`: cosine candidates, then `0.5 * z(similarity) + 0.5 * z(Q)`, epsilon-greedy, then token packing.

Graph traversal is a second step, and only when the question needs connection or time:

- Specific memory questions stay on the ranker alone.
- "What depends on this file" and "which sessions touched this" are graph lookups from an entity id, not a new policy.
- "Why was this decided" is the ranker, then one hop along `supports` and `supersedes`.
- "How does this project work" reads the overview page and its source ids. It does not call Leiden.

Keyword overlap already filters Ask citations in `knowledge.ask`. Keep that. Do not add a vector database to "upgrade" it.

## D. Existing MemRL integration map

| Piece | File | Decision |
|---|---|---|
| Event ingest, dedup, secret redaction | `store.SharedMemoryStore.event` | Unchanged |
| Normalization | `normalize.normalize_event` | Unchanged. Git facts come from GitPython, not from a wider hook parser. |
| Deterministic extraction | `extract.extract_memories` | Extend later with observed file and commit memories. Keep the regex path. |
| Optional extractor URL | `extract._llm` | Remains the only product model hook for extraction. Do not route this through `memrl/llm/provider.py` until that research provider is deliberately wired. It is not wired today. |
| Links and supersession | `consolidate.consolidate_new` | Unchanged algorithm. New relation types can use the same `memory_links` table when both ends are memories. |
| Q-value retrieval | `research_rl.select_memrl`, `store._memrl_rank`, `policies.resolve` | Unchanged. Default policy stays `memrl`. Fallback stays `hybrid-v1`. |
| Embeddings | `embeddings.HashingEmbedder` | Unchanged. A sentence-transformer model remains optional via `MEMRL_EMBED_MODEL`. Do not require A-MEM's `all-MiniLM-L6-v2`. |
| Knowledge pages | `knowledge.sync_knowledge`, `save_page`, `accept_proposal`, `revert_page` | Unchanged contract: confirmed bodies are not overwritten; proposals and revisions stay. New pages are added by the compiler, not by a second compiler. |
| Sessions and file grouping | `history.session_detail`, `history._files` | Reuse. Attach real commit hashes here when git evidence exists. |
| API | `service.create_app` | Add read endpoints later. Do not add a graph service process. |
| Research trees | `memrl/` outside `shared_memory`, `memrl_v2/`, `memrl_v3/`, `experiments/` | Untouched. `OllamaProvider` there is not the product Ask path. Product Ask uses `knowledge._optional_answer` and `MEMRL_ANSWER_URL`. |
| Hooks | `hook.py`, `integrations/cursor`, `integrations/antigravity` | Unchanged in this study. |

Nothing in the current product becomes redundant. `memory_links` is the seed of the graph. Knowledge pages are the human projection. History is the episodic projection. The missing piece is observed repository structure.

## E. Data model proposal

Not a migration. Proposed tables, all scoped by `project_id`:

`project_entities`

- `id`, `project_id`, `kind` (`file`, `symbol`, `commit`, `module`, `feature`, `problem`)
- `name`, `locator` (path, qualified symbol, or commit hash)
- `origin` (`observed` or `interpreted`)
- `occurred_at`, `recorded_at`, `valid_to`
- `source_ref` (event id, memory id, or `git:<hash>`)

`project_relations`

- `id`, `project_id`, `source_id`, `target_id`, `relation`
- `origin`, `evidence_ref`, `note`
- `occurred_at`, `recorded_at`, `valid_from`, `valid_to`

Unique key: `(project_id, source_id, target_id, relation, evidence_ref)`. Re-ingesting the same commit does not add a second edge.

Memory-to-memory edges stay in `memory_links`. A relation may point at a memory id without copying the memory.

Entity description text, when a model writes it, is a `knowledge_pages` body or a proposed revision, with `knowledge_sources` pointing at the entity's evidence. It is not a column that later jobs overwrite.

## F. Knowledge consolidation strategy

On each new event, in the existing `record` / `event` path:

1. Extract memories exactly as today.
2. If the event names paths or a commit-like command, upsert observed file entities and `session_modified_file` edges.
3. If `git rev-parse` succeeds for the project root, attach the commit that actually contains those paths when one can be resolved. If it cannot, leave the commit unset. Do not guess "the latest commit".
4. Run tree-sitter only on paths in that event or commit. Upsert `module_imports_module` and `symbol_defined_in_file`. Mark edges `valid_to` when a later parse of the same file no longer contains them.
5. Let `sync_knowledge` keep compiling pages from memories. Add file pages only for files that have entities. Cite the entity evidence ids.
6. A local model, if `MEMRL_EXTRACT_URL` or the existing Ollama provider is explicitly enabled later, may propose a feature link. It is stored as `interpreted` and `proposed`. Acceptance stays on `accept_proposal`.

Session text stays the count-based summary in `history._summary`. It is not replaced by an LLM session story.

## G. Retrieval strategy

Order of operations inside a future Ask path:

1. Build the query string the way `objective_context` does today.
2. Call `store.context(..., policy="memrl")`. This is the only place Q-values change retrieval order.
3. If the question mentions a path, a commit, or a page that is an entity, union the one-hop and two-hop observed edges. Cap the hop list. Do not rescore those edges with Q.
4. Apply the existing lexical overlap filter so unrelated memories are not cited.
5. For a project-wide question with no entity, return the overview page and its sources. Skip the graph.

Graph neighbors are context, not a new action space. They do not enter `q_learning_update` unless a person marks a memory useful or not useful, which already happens through `store.feedback`.

Global GraphRAG search is unnecessary. A developer project does not need map-reduce over community reports.

## H. Incremental processing

The unit of work is one event, one commit, or one changed file.

- Entity upserts are keyed by `(project_id, kind, locator)`.
- Relations carry `evidence_ref`, so retries are idempotent.
- Tree-sitter runs on the changed path, not the repository.
- Page compilation already updates only pages whose compiled body changed, and it refuses to replace confirmed text.
- NetworkX is built for the entities touched by the question, or for one community the question names. It is not saved.
- Do not run A-MEM's `consolidate_memories` pattern, and do not run GraphRAG's full `extract_graph` over historical text units after every session.

A nightly or manual "refresh structure" can walk commits MemRL has not stored. That job records a cursor commit hash in SQLite. It is still incremental.

## I. Cost and performance

None of the following were measured on a MemRL database in this study, except where a source is named.

| Work | Expectation | Basis |
|---|---|---|
| NetworkX load of one project graph and a 2-hop query | Milliseconds to a few hundred milliseconds at a few thousand nodes | Library design. Not benchmarked here. |
| Tree-sitter on one changed file | Milliseconds | Typical parser cost. Not benchmarked here. |
| GitPython for one new commit | A local git read, dominated by disk | Not benchmarked here. |
| A-MEM `analyze_content` plus `process_memory` | Two LLM calls per note, plus a MiniLM embedding and a Chroma write | Counted from `memory_system.py`. Token cost depends on the model. Not run. |
| GraphRAG extract plus gleanings plus description summary plus community reports | Several LLM calls per text unit, then more per community | Counted from `extract_graph.py`, `GraphExtractor`, and `create_community_reports.py`. Microsoft's own docs describe this as an indexing pipeline. No dollar figure is claimed here. |
| RepoMem semantic summaries | About $0.23 per active file on GPT-4o, and about 45 minutes for SymPy including 37 minutes of crawling | Authors' appendix on arXiv 2510.01003. Not reproduced. |
| MemRL hashing retrieval | Local, no API | Existing `hashing-v1`. |

For an individual developer, the acceptable steady state is zero paid API calls. Optional local interpretation belongs behind the existing URL or a future explicit Ollama switch. A 200-file LLM summary, at the paper's GPT-4o rate, would be on the order of tens of dollars and is not the default.

## J. Licensing and dependencies

| Work | License read | Reuse decision |
|---|---|---|
| A-MEM `ceffb86` | MIT, copyright 2025 AGI Research, file `LICENSE` | Do not depend on the package. Conceptual use of the note fields and neighbor prompt. Copying `process_memory` would also copy the unsafe index update. |
| A-MEM dependencies | `chromadb` Apache-2.0 from its `LICENSE`. `sentence-transformers` is required by A-MEM. LiteLLM's fetched `LICENSE` begins with a split grant and an `enterprise/` exception; the rest was not fully audited. | Another reason not to import A-MEM. |
| GraphRAG 3.3.0 `34b2b67` | MIT, copyright Microsoft, file `LICENSE` | Do not depend on the package. A copied prompt must keep the MIT notice. |
| GraphRAG dependencies | `graspologic-native`, Azure packages, spaCy, PyArrow, pandas 3, numpy 2.4, Python 3.11+ | Incompatible with a small local install. Leiden's native library is an extra license surface that was not separately opened. Avoid it. |
| NetworkX `e59d718` | BSD-3-Clause, copyright 2004–2026 NetworkX Developers, file `LICENSE.txt` | Appropriate direct dependency when the graph layer is built. |
| LlamaIndex property graph, main `5f95c79fc38b` | MIT, copyright Jerry Liu, file `LICENSE` | Do not depend on `llama-index-core`. The triple-extractor prompt pattern is usable as inspiration. |
| Repository Memory paper | No code repository found. The PDF says code will be published later. | Ideas only. |
| GitPython | BSD-style redistribution terms, copyright Michael Trier and contributors | Appropriate when commit reading is implemented. |
| py-tree-sitter | MIT, copyright 2019 Max Brunsfeld and GitHub | Appropriate. Grammar packages need their own license check at the time they are added. |

MemRL's existing `sentence-transformers` dependency in `pyproject.toml` is already optional at runtime: `build_embedder` falls back to hashing. This study does not make it mandatory.

## K. Phased implementation roadmap

Each phase is shippable alone. Later phases are not required for the earlier ones to be useful.

1. **Observed graph.** GitPython commit records and tree-sitter imports for changed files. New tables. Timeline and session detail show real paths and hashes. No model. Depends only on current `history.py` and `store.event`.
2. **Typed questions.** Ask uses the graph for path and dependency questions after the unchanged `memrl` retrieval. One-hop and two-hop only.
3. **File pages.** Compiler adds a page per active file from observed edges. Confirmed-page rules stay. Still no new model.
4. **Optional interpretation.** One local call proposes feature and problem links for a session. Stored as `interpreted` and `proposed`. Uses `MEMRL_EXTRACT_URL` or a deliberate adapter to `OllamaProvider`. Rejected if the model is down.
5. **Communities as navigation.** Louvain over observed module edges, rendered as groups in the existing graph view. No community summaries.
6. **History backfill.** Cursor of processed commits, incremental, user-triggered. Not on the hook's two-second timeout.

Do not start at phase 4. The product questions about structure, change, and dependence are answerable from phases 1–3.

## L. Risks and unresolved questions

- A-MEM neighbor updates look attractive and are unsafe. The inspected code both overwrites context and can attach the update to the wrong note.
- GraphRAG incremental update still assumes a batch table layout and a Leiden rebuild of communities. "Incremental" there is not "one hook event".
- Hook payloads still may not contain a trustworthy commit hash. Git must be read from the repository. If the project root is not a git checkout, file entities still exist and commit edges do not. That must be shown as unknown, not filled in.
- Tree-sitter grammars do not cover every language in a polyglot repo. Unsupported files stay path-level entities.
- Import edges are not call edges. "How a feature works" still needs either confirmed knowledge or a later, labeled interpretation.
- Linking a decision to a feature is an interpretation. Shipping it as an observed fact would make the graph look more certain than the evidence.
- `memory_links` has no `valid_to`. Superseded memories are status changes on `shared_memories`. A future relation table should not fork that rule for memories.
- No benchmark in this study shows that a graph improves MemRL's retrieval over `select_memrl`. The graph is for questions the ranker cannot express, not a claim of higher accuracy.
- LlamaIndex main was read as individual files on 2026-11-10. The sparse checkout of the tree failed, so this is not a full-library audit.
- Repository Memory's implementation was not available to inspect. Any later public release should be re-read before copying algorithms beyond the two ideas above.
- Live Cursor and Antigravity sessions were intentionally not revalidated here.

## Recommendation in one paragraph

Stand on the research by copying the small, inspectable ideas: A-MEM's note metadata and neighbor step, GraphRAG's typed extraction record, NetworkX's in-memory traversal, and the paper's use of real commits and hot files. Persist all of it in the current SQLite database, keep the learned retrieval policy exactly where it is, and refuse in-place memory rewrites, Chroma, Leiden, and a second framework.
