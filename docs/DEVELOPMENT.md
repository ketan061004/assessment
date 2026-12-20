# Development setup

The original assignment README, data, schemas and templates are preserved.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Only on a fresh clone, when .env does not exist:
Copy-Item .env.example .env
```

Enter your OpenAI key and model in `.env`. Process environment variables take
precedence over `.env`. Configuration reads do not modify the process environment.
Dataset and index paths in configuration resolve against the repository root,
regardless of the current working directory. Explicit loader path arguments use
the caller's working directory. Keys are masked in configuration representations.

Validate the supplied datasets without API access:

```powershell
python -m solution check-data
python -m unittest discover -s tests -v
```

`solution/config.py` defines model, dataset, index, retrieval and request settings.
`solution/schemas.py` provides Pydantic contracts for inputs, predictions,
historical tickets, module notes, evaluation cases and submission metrics.
It also enforces documented clarity and visibility rules. This is structural
validation, not viewer access control; role-based rendering belongs in `security.py`.
Serializers keep omitted non-nullable optional fields (input priority and citation
source type/relevance) out of the output rather than emitting invalid JSON nulls.

`solution/data_loader.py` loads historical tickets and module notes independently
from evaluation cases. Incoming tickets use JSONL; history and evaluation use
JSON arrays. Invalid files fail with file/record or line context without including
ticket contents. Duplicate ticket IDs are rejected. Callers must catch failures
and produce per-ticket fallback predictions when the prediction pipeline is built.

## Knowledge-base index

Build or replace the local index:

```powershell
python -m solution index --tickets data/tickets/past_tickets.json
```

This uses `sentence-transformers/all-MiniLM-L6-v2` on CPU, normalizes document
vectors, and stores them in FAISS `IndexFlatIP`. The first run downloads the
embedding model into the ignored `.cache/huggingface/` directory; later runs reuse
the cache. No OpenAI credentials or API requests are needed for indexing.
`LOCAL_EMBEDDING_MODEL` and `EMBEDDING_BATCH_SIZE` configure the encoder.

Ticket search documents include original subjects, descriptions, attachment text,
error codes, configuration keys and documented nondeveloper business causes.
Developer causes and all resolution text remain in the private store. Business
causes improve retrieval of historical tickets whose original text was vague;
they must not be treated as already-proven facts about a new unclear ticket.
Module notes become short passages, each mapped back to its original `MOD-*` ID.
The original portal module is preserved in the source store, not used as a trusted
label in search text. Practice tickets are never loaded by the index builder.

Files in the ignored `indexes/` directory:

- `tickets.faiss`: normalized dense vectors in document order.
- `metadata.json`: document text, document/source IDs, model, dimensions and file hashes.
- `bm25_corpus.json`: token lists in the same order, preserving identifiers such as
  `FIN-AP-217` and `VAL_LOCK`. `load_index()` reconstructs `BM25Okapi` from this JSON.
- `private_sources.json`: original ticket fields including solutions, root causes,
  resolution steps and resolving roles, plus original module notes. This is an
  internal store and must never be served as a public search result.

`load_index()` returns search artifacts without resolution records. Separation
is not authorization: viewer permissions and safe rendering still need to be
implemented in the security phase. Filesystem access to this repository already
permits reading the original assignment data.

Each build replaces the full index rather than appending. Files are staged first,
then replaced with metadata last. Hash checks detect interrupted publication;
readers should retry or rebuild if files are inconsistent. Do not run concurrent
builds into the same directory. JSON is used instead of pickle for BM25 persistence.

## Hybrid retrieval

Inspect retrieval independently of answer generation:

```powershell
python -m solution search --query "Unable to post bill FIN-AP-217" --top-k 5
python -m scripts.check_retrieval
```

After the embedding model has been cached, use `$env:HF_HUB_OFFLINE='1'` in
PowerShell to run without Hugging Face network checks. No OpenAI calls are made.

`HybridRetriever` combines subject, description and attachment text. It reuses
the indexed MiniLM encoder for normalized semantic search and the indexer's ERP
tokenizer for BM25. Instantiate it once and call `.retrieve(ticket)` repeatedly
to avoid model loading for every ticket. TicketInput objects, field dictionaries
and plain query strings are accepted.

Rankings are deduplicated by original source ID, then combined using reciprocal
rank fusion with one-based ranks and `k=60`. Exact error codes and underscore
configuration identifiers contribute a third ranking. Several matching note
passages can support one source without occupying multiple source slots.
Portal module matches give matching module notes only a small (5%) boost after
they pass relevance checks; an incorrect portal label cannot exclude a ticket.

Results expose `sources`, `weak`, `reasons` and diagnostic `candidates`.
Only `sources` passed the evidence checks. Empty/filler-only or wholly generic
queries abstain immediately. Otherwise a passage needs either an exact identifier
or both semantic cosine >= 0.35 and informative-token coverage >=
`min(RETRIEVAL_LEXICAL_THRESHOLD, 2 / query_token_count)`, with at least two
informative query tokens. The default lexical threshold is 0.2; the length-aware
cap prevents long/multi-issue descriptions from overwhelming short relevant
passages while retaining a minimum shared-term signal. `RETRIEVAL_MIN_SCORE` optionally filters a
0–1 evidence score (70% nonnegative cosine, 30% coverage; exact match floor 0.95).
RRF scores are used for ordering, not as probabilities. These thresholds are
initial heuristics, not calibrated measures of answer correctness. Conservative
lexical gating may reject paraphrases that share no words with indexed symptoms.

`RETRIEVAL_TOP_K` defaults to 5, `RETRIEVAL_CANDIDATE_K` to 20, and
`RETRIEVAL_RRF_K` to 60. `RETRIEVAL_SEMANTIC_THRESHOLD` and
`RETRIEVAL_LEXICAL_THRESHOLD` control acceptance. The current flat index scans
the small corpus; larger datasets may require bounded candidate search.

Retrieval returns searchable symptoms and note passages, never the private
resolution store. A strong match does not prove that the documented fix applies,
that a vague ticket is clear, or that a new-feature/training request is in scope.
Those decisions belong to classification and generation in later phases.

## OpenAI integration and predictions

OpenAI is the selected provider. `OpenAILLM` uses one Responses API call with a
strict JSON schema for classification, clarity and public answer drafting.
The model and credentials come from `.env` or process environment variables.
Requests use `store=False`, configured timeout/retry/output limits, and low
reasoning effort for GPT-5/GPT-6 models. No model substitution is performed.

```powershell
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
# Optional one-ticket live check; makes an API request and may incur charges:
python -m scripts.check_llm
```

Each nonblank input line produces one prediction. Invalid records get a manual
fallback; malformed JSON without a recoverable ID uses `invalid-line-N`.
**Prediction files are INTERNAL records:** they may contain `technical_solution`
and must not be exposed directly to clients, staff or unassigned developers.
Use the role-based `view` command below for viewer output.

Only accepted retrieval sources enter the prompt. Historical nondeveloper
solutions and relevant module passages provide evidence. Developer root causes
and repairs remain out of model context; developer sources provide symptoms and
a routing flag. Application code attaches documented resolution steps only to
the separate technical field when the cited source is technical and evidence is
sufficient. It replaces free-form public explanations on technical tickets with
a fixed escalation message, suppresses citation quotes, and verifies citation
IDs against the sources actually supplied. A schema-valid answer is not proof
that its reasoning or proposed nontechnical solution is correct.

Response ticket IDs, field types, enum values, clarity requirements and citation
allowlists are validated. Unsupported requests become manual predictions.
Missing evidence produces no guessed fix. API failures, refusals, incomplete
responses and invalid outputs produce valid manual fallbacks with zero confidence
and sanitized error categories. Fallback classification is unknown (`other`),
not an assessed ground-truth label; its clarity fields request manual assessment.

Confidence uses the component heuristic described below and is capped at 0.4 for
unclear tickets. It is not a calibrated probability. Visibility,
technical fields, citations, measured latency and token usage are application
controlled rather than accepted from the model.

Cost is calculated from reported token usage, including cached input, cache
writes and output tokens (which include reasoning). Defaults for `gpt-6.3-astra`
use Standard short-context text rates verified on 2026-12-20: $8 input, $0.40
cached input and $40 output per million, with $10/$20 cache-write rates for
30-minute/12-hour retention. Other models require all three explicit token-rate
settings; non-Astra cache-write pricing is rejected as unknown until configured.
The context size limit keeps requests below Astra's long-context tier.
This is an estimate, not an invoice reconciliation. When no usage receipt is
available, telemetry records zero observed tokens/cost and explicitly marks the
cost as unknown or no-call in `debug`; a timed-out server request may still be billed.
Automatic retries default to zero to avoid hidden repeated-call costs.

## Confidence and performance tracking

`confidence.calculate_confidence` returns a score, component values, effective
weights and explanations. Initial weights are 40% retrieval relevance (mean
evidence score over distinct cited sources), 25% exact query error-code coverage,
20% ticket clarity, and 15% source agreement. Source agreement is an initial lexical
Jaccard proxy over documented causes or module passages, not semantic proof of
corroboration. Different developer/nondeveloper causes sharing an identifier
receive no agreement credit. Complementary multi-issue sources may have low
overlap even when both apply; evaluation should calibrate this heuristic.

When there is no error code, its component is absent and the other weights are
renormalized rather than assigning zero. A single distinct source similarly has
no agreement component; repeated passages do not count as independent sources.
Unmatched error codes cap confidence at 0.55. Unclear tickets cap it at 0.4.
Missing evidence, out-of-scope solutions and processing fallbacks have confidence
zero. Internal `debug.confidence` records the component breakdown; viewer output
does not include it.

`telemetry.py` owns validated token receipts, price-based cost accounting,
monotonic timing and performance summaries. `llm.py` re-exports its receipt and
cost functions for compatibility. Pipeline latency is stamped after generation,
validation and public-content checks. The first ticket includes index/encoder
loading; later tickets reuse them. Cached/cache-write tokens cannot exceed total
input tokens, and output includes any reported reasoning tokens.

Run the live performance check (may incur API charges):

```powershell
python -m scripts.benchmark
```

Only practice **inputs** are processed; gold answers are never passed to retrieval
or generation. Defaults write confidential predictions to
`.cache/phase8/benchmark.predictions.jsonl` and a measured summary to
`.cache/phase8/performance.json`. Nothing is written to `submission/`.

The sequential benchmark checks `latency_ms <= 15000` for at least 95% of the full
dataset, requiring 19 of 20 tickets. p95 uses the nearest-rank definition. It also
reports fallback counts and a separate `successful_performance_verified` flag;
fast fallbacks cannot establish successful system performance. Provider rate,
authentication, connection or setup blocks stop the run and mark it incomplete.
Remaining tickets are not invented or counted as processed. Environment, model,
cold-start policy, observed token counts, known costs and unknown-cost counts are
recorded. An unknown total cost is JSON null rather than a claim of free usage.

References: [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
and [configured model pricing](https://developers.openai.com/api/docs/models/gpt-6.3-astra).

## Viewer access control

```powershell
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role support
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

`security.can_access_technical_solution` grants repair access only to a developer
with nonblank string user and assignment IDs that match exactly. Case changes,
missing IDs and whitespace-only IDs do not grant access. Ticket descriptions,
stored role claims, model output and prediction extras cannot set viewer context.
The assignment CLI treats its `--role`, `--user` and `--assigned-to` values as
trusted operator inputs, as specified by the assignment. A hosted application
must obtain those values from authenticated identity and trusted assignment data;
this CLI does not authenticate an operator who already has the confidential file.

Each view is constructed from explicit permitted fields. Clients receive a safe
solution and escalation notice; support, functional staff and unassigned
developers receive a safe solution and nontechnical summary. The assigned
developer additionally receives only the root-cause hypothesis, fix steps and
affected components from the technical field. Technical-ticket public text is
fixed, so accidental leaks in stored public summaries cannot reach any viewer.
This conservative behavior omits free-form mixed-issue public actions on technical
tickets. Manual-ticket summaries are fixed as well. Debug records, raw input,
model explanations, citation quotes, telemetry and arbitrary nested extras are
not included in viewer responses.

A conservative marker/known-private-phrase check also rejects repair text in
generated public fields. Direct views reject obvious technical repair markers.
The marker check is defense in depth, not a general semantic secret detector;
the main protection is keeping developer repairs out of LLM context and building
technical-ticket public output from fixed application text.

Viewing works offline without loading `.env` or requiring an API key. Invalid
predictions, duplicate ticket IDs, duplicate JSON fields, unreadable files and
ambiguous records fail closed with sanitized errors that do not echo file data.
The complete predictions file remains confidential. Default `predictions.jsonl`
and `*.predictions.jsonl` outputs are ignored by Git; keep custom output paths
private too. Git ignore rules are not filesystem access controls.

## Evaluation diagnostics and optimization experiments

Save actual metrics and optional internal evidence for error review:

```powershell
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json --diagnostics .cache/phase10/diagnostics.json --predictions-out .cache/phase10/evaluation.predictions.jsonl
python -m scripts.retrieval_experiment
```

Diagnostics include expected/predicted module, routing, clarity and scope labels,
source IDs, misses and latency flags. Review flags for unexpected citations and
unsupported solutions require human interpretation; they are not proofs of bad
answers. API fallbacks are identified separately from answer-level errors.

The retrieval experiment makes no LLM calls. It compares caching disabled versus
enabled over two passes of the same 20 inputs using the same loaded model/index.
It records first-pass and repeated-pass timings separately, checks unchanged
source IDs, and measures retrieval reference hit rate using gold only after
retrieval. It excludes model loading and does not establish end-to-end latency
or generated-citation accuracy. Current practice-set coverage is diagnostic,
not a held-out generalization result.

`RETRIEVAL_QUERY_CACHE_SIZE` defaults to 128; set 0 to disable it. The bounded
in-memory LRU stores query embeddings only, scoped to one retriever/index/model.
It does not cache answers or gold labels. Per-source document-row mappings are
also prepared once to avoid scanning every document separately for each source.
No ticket IDs or practice answers determine production routing or retrieval.

The Phase 10 generic retrieval changes add safe business causes for nondeveloper
historical tickets and use a length-aware lexical gate. Developer diagnoses and
repairs remain excluded. Compare saved before/after artifacts in `.cache/phase10/`
to distinguish retrieval improvements from API-blocked end-to-end metrics.

## Complete command workflow

```powershell
python -m solution index --tickets data/tickets/past_tickets.json
python -m scripts.prepare_inputs --out my_tickets.jsonl
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json --candidate-name "Your Name"
python -m solution view --predictions predictions.jsonl --ticket-id T-20001 --role client
```

`TicketAssistant.process` validates its input, extracts error-code signals, reuses
hybrid retrieval and the generator, validates the final prediction and checks a
client-safe view before returning the confidential record. Unexpected per-ticket
processing failures produce sanitized manual fallbacks. Timing includes final
validation and security checks. A rate-limit, authentication, connection or
configuration failure opens a circuit for that assistant instance: remaining
tickets still receive valid predictions with `provider_circuit_open`, zero
confidence and explicit no-call accounting. Start a fresh command after resolving
the provider issue. Individual malformed responses do not open this circuit.

The input preparation script copies only `input` objects to JSONL. Blank lines
are ignored by `predict`; each nonblank record produces one output, including
invalid records. IDs are retained when recoverable. Files with malformed JSON
without an ID use `invalid-line-N`. Final predictions remain confidential even
when every record is a fallback. The four required commands are available along
with the developer `check-data` and `search` commands.

`evaluate` runs the pipeline on every evaluation input before comparing with gold
labels. It calculates the five metrics exactly as `validation/VALIDATION.md`
defines them, including unclear-positive F1, developer-positive F1, citation hit
rate over nonempty gold source lists, and four-decimal rounding. It rejects
mismatched or duplicate prediction IDs. It prints fallback and unknown-cost
counts separately so an apparently high score on one metric cannot conceal API
failures. The required cost metric averages recorded numeric telemetry costs;
unknown costs are flagged separately and must not be described as free usage.
Fallback-only metrics describe degraded system behavior, not successful LLM
performance. By default the candidate name is `Candidate`; set `--candidate-name`
when producing your final metrics.

The `submission/` directory is reserved for the two final files. Metrics must be
generated by `evaluate`; its report must be written by the candidate. No report
is generated or edited by these commands.
