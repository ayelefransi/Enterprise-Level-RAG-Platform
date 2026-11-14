# Database Design

The models live in `backend/app/db/models.py` and the migrations in `backend/migrations/` (Alembic; initial revision `ecaa4c7b05b8`). The schema is portable: ids are UUID strings and payloads use generic `JSON`. PostgreSQL is the production target; SQLite is supported for development and tests.

## Entities

| Group | Tables | Notes |
|---|---|---|
| Tenancy | `organizations`, `users`, `workspaces`, `workspace_members` (role ∈ owner/admin/editor/viewer), `api_tokens` (SHA-256 hashes only) | Users belong to one org; membership is per workspace |
| Knowledge | `collections`, `documents` (visibility `workspace`/`restricted` + `allowed_roles`), `document_collections`, `chunks` (child + parent, `kind` check) | Parent chunks are persisted here (not embedded), which fixes parent expansion after restarts |
| Conversations | `conversations`, `messages` (role check, `run_id`, citations) | Owned by one user in one workspace |
| Agents | `agents` (registry synced at startup), `agent_configurations` (unique per workspace+agent) | |
| Execution history | `workflow_runs`, `agent_executions`, `agent_tasks`, `tool_executions` (→ `agent_execution_id`), `workflow_events` (unique `run_id, seq`), `pipeline_traces` (legacy pipeline) | Everything the Execution Explorer shows is reloaded from here |
| Memory | `memory_records` (kind check; `approved`; `expires_at`) | Index on (org, workspace, user, kind) |
| Evaluation | `evaluation_datasets`, `evaluation_cases` (chunk- and document-level labels), `evaluation_runs` (aggregate), `evaluation_results` (`online` per request / `offline` per case) | Historical comparison |
| Feedback / audit | `user_feedback` (rating ∈ {-1, 1}), `audit_logs` (index on workspace, ts) | Uploads, deletes, ACL changes and agent config changes are audited |

All foreign keys cascade on delete from the tenant downward. SQLite enforces this through `PRAGMA foreign_keys=ON`.

## Tenant isolation

- Every tenant-owned row carries `workspace_id`. Every route resolves a `RequestContext` and filters on its `workspace_id`; there is no unscoped query path.
- Choosing a workspace you are not a member of returns 403.
- Accessing another workspace's resource by id returns 404, so ids cannot be probed.
- The vector index stores `workspace_id` in chunk metadata, and the retrieval service always injects it as a filter. Agents cannot override it: tool argument schemas reject a `workspace_id` filter.
- BM25 keeps one index per workspace, so term statistics never mix across tenants.
- Document ACLs (`restricted` + `allowed_roles`) and collection/document scoping are applied in `services/retrieval.accessible_documents` before any search.
- Memory is filtered on (organization, workspace, user) in every query. Other users get "not found".

## What is not stored

- API keys are held in process memory only; `PUT /api/settings/providers/{p}/key` never persists them.
- Bearer tokens are stored only as SHA-256 hashes.
- Agent inputs and outputs are stored as bounded summaries (strings ≤400 chars, lists ≤12 items), not full prompts. No hidden reasoning is stored.

## Vector storage

- `VECTOR_BACKEND=chroma`: collection `rag_chunks`, or `rag_chunks_hashing` for the offline embedding space.
- `VECTOR_BACKEND=pgvector`: table `chunk_embeddings[_hashing]` with an HNSW cosine index and an expression index on `metadata->>'workspace_id'`, created on first use.
- Each embedding space has its own collection or table because mixing dimensions breaks search. This was found during live verification.
