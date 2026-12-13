# grounded-rag

> Local, citation-grounded question answering over any document corpus: pgvector retrieval,
> a tuned "I don't know" gate, source attribution, and an evaluation harness that measures
> whether the answers are actually right. No API keys, no per-token cost.

![demo](docs/demo.gif)

## What it is

Ask a question, get an answer that **quotes its sources** and says *"I don't know"* when the
retrieved context doesn't support an answer. Runs entirely locally on a single GPU, using
Ollama for both embeddings and generation.

## Why it exists

Most RAG demos wire up libraries and never check whether retrieval works. This one is built
around an evaluation harness with gold questions, and the harness earned its keep on day one:
the first eval run revealed that the anti-hallucination gate had never fired (details below).
Every answer is grounded in numbered passages, so you can see exactly where it came from.

## Architecture

```
Documents → Chunk (overlap + metadata) → Embed (Ollama) → Postgres + pgvector

Query (follow-up? + history → standalone rewrite)
  → Name repair (typos, nicknames → canonical names)
  → Router ── multi-step (two-hop / whole-dex count)? → agent calls typed tools ──────┐
           ├── computed (matchup / speed / damage / team)? → tools → pseudo-passages ─┤
           └── otherwise → Embed → Hybrid retrieve (RRF) → cross-encoder rerank → gate ┤
                                                                                       │
                              Gemma (Ollama) + passages → answer + [citations]
                                                               │
                                  eval/ harness → hit-rate@k, faithfulness, refusal

MCP clients → /mcp → the same typed tools (19), with server-side name validation
```

See [docs/architecture.md](docs/architecture.md) for the detailed flow.

## Stack & rationale

| Layer | Choice | Why |
|------|--------|-----|
| Vector store | **Postgres + pgvector** | Production-grade, SQL-backed; not a throwaway in-memory store |
| Embeddings | **`nomic-embed-text` (Ollama)** | Local, free, runs on one GPU |
| Reranker | **ms-marco MiniLM cross-encoder** | Reads (question, passage) together; also scores the refusal gate |
| LLM | **Gemma (Ollama)** | Local generation, no API cost |
| Backend | **FastAPI** | Async, typed, streams responses (SSE) |
| Frontend | **React + TypeScript (Vite)** | Streaming chat UI with cited sources |
| Tools | **Type chart + stats, computed** | Deterministic answers rendered as citable pseudo-passages |
| Infra | **Docker Compose** (→ k8s manifests) | One command to run the whole system |

## Key engineering decisions

**Documents are citable units.** Corpus adapters yield small, self-contained documents (one
Pokemon's usage profile, one team paste), so a citation like `gen9ou_chaos#Kingambit` points
at something a reader can actually check, rather than "page 37 of a blob".

**Chunking is a 900-character window with 150 overlap, and continuation chunks keep their
provenance.** Most per-species documents fit in a single chunk, so retrieved passages carry
complete fact blocks. The promised "until the eval shows chunking is the weak link" moment
arrived with the long Smogon analyses: a mid-document window carried no hint of what document
it came from, which starved the reranker and broke format attribution in answers. Every
continuation chunk is now stamped with its document title at ingest.

**The "I don't know" threshold is tuned, not guessed, and re-tuned as the corpus grows.**
The gate refuses when top-1 cosine similarity falls below `MIN_SIMILARITY`. It was first set
to 0.30, and the eval immediately reported 0% refusal precision: cosine similarities from
`nomic-embed-text` run hot, and even "What is the capital of France?" retrieves at 0.40.
Measured bands on the first corpus (on-topic 0.64 to 0.78, off-topic 0.40 to 0.54) put the
threshold at 0.60. Then the corpus grew 10x with the PokeAPI adapter and the eval caught the
gate breaking again: "What is the boiling point of water?" started retrieving Hydro Steam, a
Water-type move about boiling water, at 0.649. The threshold moved to 0.66 and the margin
between bands narrowed from ~0.10 to ~0.02. Then it closed entirely: "Is a Sitrus Berry better
than an Oran Berry?" tops out at 0.639 while the boiling-point question reaches 0.649, so no
similarity threshold can separate them. The gate is now scored by the cross-encoder reranker,
whose bands do separate (answerable questions bottom out at 0.099, off-topic tops at 0.059)
and, unlike cosine bands, do not depend on how crowded the embedding space is. Model choice
was measured too, with a surprise: tiny ms-marco MiniLM beats bge-reranker-v2-m3 here, because
bge's off-topic floor (~0.50) sits inside its own answerable band while MiniLM pins off-topic
pairs to 0.000. Keyword-rank and similarity thresholds survive as the fallback gate when the
reranker is disabled. Without an eval, none of this drift would have been visible.

**Aggregation questions get synthetic rankings documents.** "What is the most used Pokemon?"
is a corpus-wide comparison, and no single species chunk contains the answer, so top-k
retrieval returns famous-sounding species and the model answers with the max over whatever it
happened to see. An early build confidently said Heracross at 6.1% when the true answer is
Snorlax on 96.6% of teams. The fix has two halves: the corpus adapter emits one usage-rankings
document per format, making the ranking itself a citable chunk, and the prompt forbids
computing superlatives by comparing retrieved passages. Notably, hybrid retrieval and
reranking would not have helped here; this failure class needs a corpus-shape fix, and it is
now covered by its own gold questions.

**The grounding prompt is strict.** The generator sees only the numbered passages, must cite
as `[n]`, and is instructed to refuse rather than invent. Thinking mode is disabled
(`think: false`): factual extraction does not benefit from it and it is roughly 10x slower
for this shape of answer.

**Conversational memory is a query rewrite, not server state.** Every stage of the pipeline
(router rules, entity matching, embedding, the reranker gate) is keyed on the literal question
text, so a follow-up like "what about its speed?" used to retrieve garbage or refuse. The fix
is one step at the front: when a request carries chat history, Gemma condenses the follow-up
into a standalone question ("Is it weak to Fighting?" → "Is Kingambit weak to Fighting?"),
and everything downstream, including tool routing and the eval, still sees a single
self-contained question, unchanged in meaning and tuning. Two deliberate constraints: the
server holds no sessions (the transcript rides along in the request, so any frontend that
owns its own conversation state, like an embedded companion or agent, can use `/ask` as a
pure knowledge tool), and history never enters the answer prompt, so a prior answer can never
become uncited evidence. Clients that narrate for themselves get `/retrieve`: the same routed
passages, tool outputs, gate verdict, and follow-up condensation as `/ask`, returned as plain
JSON with no generation step, so computed answers (calcs, matchups, speed checks) come back
in milliseconds and the external voice does its own narrating instead of paraphrasing Gemma's. The UI surfaces the rewrite as "searched as: ...", which makes
condensation failures visible instead of silent, and the eval scores follow-ups as their own
metric so single-turn numbers stay comparable. The follow-up gold questions immediately
caught something real: "what about its stock price?" condenses to "what about Kingambit's
stock price?", and a question that names a corpus entity scores that entity's own page right
at the reranker's answerable floor. No retrieval signal can call it unanswerable, because
the entity genuinely is in the corpus. Refusal turns out to be layered: the gate catches
off-topic questions, and the strict grounding prompt catches on-entity questions the sources
cannot answer. The refusal metric now accepts either layer and reports which one fired.

**Hybrid retrieval was added when the measurements demanded it, not before.** Pure vector
search carried a 100% hit-rate until the corpus grew and comparison questions arrived:
"Is a Sitrus Berry better than an Oran Berry?" names two exact entities, but the chatty
phrasing dilutes the embedding below the refusal threshold, while an off-topic question with
adjacent vocabulary scores higher. The keyword leg (Postgres full-text, titles weighted
heaviest, OR semantics so multi-entity comparisons match) catches exactly what the vector leg
dilutes; reciprocal rank fusion merges the two, and the cross-encoder reorders the fused pool.
Comparisons between things in context are also explicitly permitted by the prompt, which
previously blocked them along with corpus-wide superlatives.

**Computed questions route to deterministic tools, and the LLM stays the narrator.**
"Is Earthquake effective against Skarmory?" is not a retrieval question: the answer is type
math. A rule-based router recognizes matchup, speed-comparison, speed-tier ("what outspeeds
Garchomp?": faster mons from the usage top 30, plus the Choice Scarf ×1.5 math), and
stat-superlative questions
(only when it positively identifies real Pokemon, move, or type names; anything uncertain
falls through to retrieval) and calls tools that compute the answer from the PokeAPI data:
the full type chart, base stats, per-Pokemon abilities. Tool output is rendered as a citable
pseudo-passage, so the citation prompt, the refusal gate, and the eval treat it exactly like
retrieved text. Damage questions ("Does Garchomp's Earthquake OHKO Heatran?") go one level
deeper: they run through the [poke-engine](https://github.com/pmariglia/poke-engine) battle
engine (the same Rust engine behind the crystal-battle agent), with real base stats and
stated assumptions (level 100, neutral spreads, no items or abilities), returning true damage
rolls and n-HKO verdicts. Battle state is parsed from the question (boosts, setup moves,
items, natures, EV spreads, burn, weather, terrain, Tera, and doubles spread reduction),
with modifiers bound to the Pokemon they describe ("a bold max HP Milotic" invests the
defender; "Choice Band Scizor" equips the attacker), and "what would it take to OHKO?" questions
run a tiered escalation search: levers are applied cumulatively, largest structural choices
first (nature, then EVs with IVs always assumed perfect, then item, then weather, Tera, and
boosts), recomputing engine rolls at each rung until the KO is guaranteed, with immunities
correctly reported as unfixable by investment. The same search runs in reverse for defenders:
"what would Garganacl need to survive Choice Band Garchomp's Earthquake?" escalates defensive
nature, HP and defense EVs, Assault Vest, a screen, weather, and the best defensive Tera
(picked from the type chart, including outright immunities) until the hit is survived.
Sources follow the answer, not just the question: when the generated answer names an entity
(the priority move turns out to be Sucker Punch), that entity's own documents — its data entry
and its Bulbapedia article — are appended to the cited sources in a second SSE event. The
damage tools also cross-reference their own answers against the rest of the corpus: a
calc into Bronzong reports the raw numbers and then warns that Bronzong runs Levitate on 95%
of its observed gen9ou sets, which makes it immune — the engine assumes no ability, and the
tool says so instead of letting a technically-correct number mislead. When the immunity is
certain (Levitate is Rotom-Wash's only possible ability, or observed usage is 100%), the
answer flips to definitive: "no, it does nothing — unless the immunity is removed (Gravity,
Smack Down, an Iron Ball, or a Mold Breaker attacker), in which case: guaranteed OHKO."  The tools also carry the conditional mechanics a raw type chart misses: a
Ground-vs-Flying immunity is reported together with its Gravity/Smack Down/Iron Ball and
Roost variants (with recomputed multipliers), and ability-based immunities like Levitate are
flagged from data. Deliberately not LLM function-calling: the router is a dozen lines of
rules that cannot hallucinate a tool call, and tool questions get gold answers with
deterministic ground truth.

**Every corpus growth breaks something measurable, and the eval finds it.** Adding the
Bulbapedia corpus immediately produced two regressions. Generic mechanics pages seduced the
reranker (a page defining "priority" outranked Kingambit's own stats for "what priority move
does Kingambit carry"), fixed by an ordering-only boost for passages whose title carries one
of the question's rare terms. And popular Pokemon names turned out to exceed the keyword leg's
document-frequency ceiling, because every teammate list mentions them; the ceiling was also
computed against the wrong denominator (the max lexeme frequency rather than the document
count). The boost deliberately does not feed the refusal gate: a first attempt that did let
"Point Card" open the gate for a question about boiling points, and refusal precision fell to
33% until ordering and gating were separated.

**Phrasing robustness is measured, and the first measurement scored 78%.** The gold set only
ever tested one phrasing per fact, and past retrieval bugs had all hidden behind exactly that:
each was found by ad-hoc poking, not by the eval. So every gold question now has frozen Gemma
rewordings (entity names guarded verbatim) scored as their own row, and the first sweep's 51
misses were all real. The router knew "OHKO" but not "one-shot", "OHKO'd", or "knocked out in
one hit"; it knew "faster" but not "compare the speed"; "fastest" but not "quickest";
"effective against" but not "susceptible to". The fix widens the verb vocabularies, which is
safe here because every router branch still requires positively identified entities before it
fires, and moves the calc branches ahead of matchup so both can be broad without hijacking
each other. The sweep also caught a retrieval class the unigram IDF cannot serve: every word
of "Which Pokemon is known as the Sleeping Pokemon?" is too common to survive the document
frequency ceiling, but the phrase is unique, so the keyword leg now falls back to
adjacent-bigram phrase queries (with accent variants, because the corpus spells "Pokémon" and
questions type "pokemon"). Three sweeps later the row reads 100%, and each fix is pinned by
the paraphrase that found it.

**Postgres full-text search has no IDF, so term selection supplies it.** First contact with
the keyword leg was a flood: for "What is Garganacl's most used move?", OR-querying every
question word made 900 move documents title-match the word "move", and ts_rank scores a title
hit on generic "move" identically to one on rare "garganacl". The fix computes lexeme document
frequencies once (ts_stat) and searches only the question's rarest terms, which is exactly the
IDF weighting the built-in ranking lacks. The eval caught this as a real retrieval regression
the moment the corpus grew past what the vector leg could carry alone.

**A tuning constant that quietly lied, and the fix that had to be measured too.** The vector
leg asks for `POOL = 60` candidates, but pgvector's `hnsw.ef_search` defaults to 40 and caps
the candidate list, so a `LIMIT` above it silently returns fewer rows. The leg had been
returning 40 for its entire life, and every downstream knob (RRF fusion, the reranker, title
anchoring, the gate bands) was tuned against that number rather than the one in the source.
The obvious correction, searching a wider frontier than requested so the returned candidates
are chosen rather than exhaustive, made things worse: at `ef=80` and `ef=120` the extra
candidates give the cross-encoder more chances to promote a loosely-related passage into a
fixed-size top-8, and the "Sleeping Pokemon" paraphrase lost its answer to two Biology blurbs.
A sweep over all 325 answerable queries put `ef=40` and `ef=60` at 100% and both wider
settings at 99.7%, so the leg now asks for exactly `k`. Recall fed into a fixed window is not
free, and the binding constraint here was never the candidate pool; it was the reranker's
judgment at the top of it. Cost on the 24.5k-chunk corpus is 0.8ms against 0.6ms.

**Density beat completeness, and the fix was chunk shape rather than corpus shape.** The
PokeAPI adapter emits form variants (Gigantamax, Totem, Pikachu's cap and cosplay sets) as
stubs: same genus, typing, dex number, stats and abilities as the base species, but no
per-game flavor text. At 264 characters against 1202 for a real page, the stub is denser on
exactly the identity facts a genus question asks for, so the cross-encoder scored
`pokedex#Snorlax-Gmax` 0.99876 against `pokedex#Snorlax` 0.99046 and the canonical page fell
out of the top-8. A new metric (`eval/canonical_preference.py`, deriving its pairs from the
corpus so it stays honest as the adapter changes) put canonical preference at 7%, 4 of 54.
The obvious repair, deleting the 84 duplicate stubs, scored well and made the product worse:
canonical preference became vacuous with no competitors left, while retrieval fell to 99%
and the Sleeping-Pokemon answer stopped naming Snorlax at all. The stub had been carrying the
answer; removing it promoted nothing, because the base page loses to a dozen Bulbapedia
Biology blurbs whether or not the stub exists. Duplication was never the disease. The real
cause is that chunking is a blind character window, so a 900-character slice buried the genus
among stats, abilities and dimensions. Adapters can now mark a hard boundary
(`SECTION_BREAK`) where a chunk must not straddle, and the pokedex identity block gets a
chunk of its own: 275 characters, almost exactly the 277-character median of the Bulbapedia
sections it competes against. Canonical preference went to 76%, base pages in the top-8 from
33 to 49 of 54, and the count of questions where only a stub survives to 0. Documents with no
boundary marked chunk byte-for-byte as before. Bulbapedia never had this problem because it
already splits one citable document per `== heading ==`; the pokedex pages were the outlier.

**A gold question can pass for the wrong reason.** `expect_source` matches as a substring so
that `bulbapedia#Kingambit` covers `bulbapedia#Kingambit (Pokémon) § Biology`, but a bare
prefix also swallows form variants: `pokedex#Snorlax` was silently satisfied by
`pokedex#Snorlax-Gmax`, and three of the four Sleeping-Pokemon phrasings scored a hit on the
Gigantamax page while the base species page never entered the top-k. The answers stayed
correct, which is exactly why it went unnoticed. The cause is corpus shape rather than
ranking: the PokeAPI adapter emits variants as stubs carrying the same genus, typing, dex
number and stats with none of the per-game flavor text, so 189 variant docs average 264
characters against 1202 for the 1162 base docs. That makes the stub denser on precisely the
identity facts a genus question asks for, and the cross-encoder scores it 0.99876 against
0.99046 for the real page. Matching now has to land on a segment boundary, which leaves the
309 clean hits and 13 clean-and-suffixed hits untouched and forces a gold entry to say out
loud when a variant form is an acceptable source.

**Misspelled names are repaired before anything reads the question, and the repair was
checked against the gold set before it was scored.** "Kingambitt" or "Citrus Berry" matches
no title and no keyword, and a nickname like "Pult" names nothing. A stronger embedder plus a
stronger reranker bought two more answers out of 24 on [eval/unnamed.yaml](eval/unnamed.yaml)
at 1.5 s per question; rewriting the name costs 4 ms and bought four. A span is corrected only
when one of its words occurs in no chunk, exactly one known name is within a small edit
distance, and no other name ties. The first version turned "most" into the move Mist, "with"
into Wish and "counters" into Counter (stopwords have no stem, so they looked absent from the
corpus), which a sweep over all 384 gold questions caught before any score was taken. The
typo "Dragapul" was at first left alone because chunking had cut "Dragapult" mid-word at three
chunk edges, so the typo really was in the corpus.

**The typed-tool front door wins exactly where the router cannot go, and loses a little
everywhere else.** The same tools are exposed over MCP ([api/mcp_server.py](api/mcp_server.py),
23 tools at `/mcp`), and `python -m eval.run_agent` lets Gemma call them freely. On the
multi-step set the single-pass router scored 0/23 and the agent 23/23. On the main gold set,
which the router was tuned against until it scored 100%, the agent found the gold source on
93 of 99 questions and 217 of 237 paraphrases: it answers from memory now and then, reaches
for a neighboring tool (a damage roll where an escalation search was wanted), and its first
run failed every "Special Attack" filter because Gemma's tool-call syntax cannot carry an
argument key with a space in it. So `/ask` uses both: questions shaped like a two-hop or a
whole-dex count go to the agent, which only gathers tool results; the usual narrator writes
the cited answer from them, and everything else stays on the router.

**The shape rules were tested on paraphrases nobody had read.** Rules written while looking
at 23 questions will pass those 23. So 67 paraphrases of the multi-step set were generated to
disk unread before any rule existed. Hand-written patterns caught 42 of them with no false
alarms; a one-word Gemma classification caught 65 with 9 false alarms on 367 router-handled
questions; both together, with the classifier's instructions tightened on those 9, caught 66
with none (the detection figure is out of sample, the false-alarm figure is not). Through
`/ask`, the originals score 23/23 and the paraphrases 65/66 once each paraphrase has an
expectation read from what it asks: two rewordings flipped the comparison, so the right answer
was "yes" where the original's was "no".

**A cleaner that deleted templates was deleting words.** The Bulbapedia adapter dropped every
wiki template it did not recognize, including the ones that stand for a word in the sentence:
the Choice Scarf page read "boosts the Pokémon's  by 50%" and never said Speed. About 1,900
of 10,800 documents had such a hole. It surfaced during a gold audit, when a passage that
should have stated an answer did not. Rendering the link templates fixed it, and the
re-ingest pushed one already-marginal paraphrase out of the top 8, which exposed the keyword
leg ranking a hit on "get" (729 chunks) the same as a hit on the phrase "Sleeping Pokémon"
(26). The leg now searches rare phrases alongside rare words and orders by rarity.

**The refusal gate turned out to be a pre-filter, and a harder test set is what showed it.**
The gold set's five unanswerable questions (the capital of France, a World Series winner) all
scored near zero on the reranker, so the gate looked decisive. [eval/no_answer.yaml](eval/no_answer.yaml)
adds 23 written to be harder: other games, Pokemon topics the corpus lacks, and competitive
data it does not hold. All 23 were refused, but the gate refused only 9. "What was the most
used Pokemon in Gen 5 OU?" scores 1.000 against the Gen 2 and Gen 9 rankings, because a
cross-encoder judges topical fit, not whether the passage holds this particular answer. The
no-answer scores span 0 to 1.000 and the answerable ones 0.593 to 1.0, so no threshold
separates them; the same rule that disqualified two other rerankers disqualifies this one on
realistic questions. The other 14 were refused by the generator's strict grounding prompt.
The gate stays as a cheap filter that skips generation for off-topic questions; the grounded
generator is the real safeguard.

## Evaluation

Run it yourself: `python -m eval.run_eval`. Over 110 gold questions (99 single-turn answerable,
covering usage stats, corpus-wide aggregations, stat superlatives, species data, moves,
abilities, items, learnsets, encyclopedic prose, competitive strategy, in-context comparisons,
usage-versus-movepool intent,
and computed answers:
type matchups with conditional immunities, speed checks, typed stat queries, battle-state-aware
engine damage calculations, and tiered OHKO and survival escalation searches; 6 conversational
follow-ups whose referent lives in a prior turn, including one that must route into a tool
after condensation; 5 deliberately unanswerable, one of them a follow-up; plus 237 frozen
paraphrases of the whole set), the current build scores:

| Metric | Score |
|--------|-------|
| Retrieval hit-rate@k | 100% (99/99) |
| Follow-up hit-rate (condense → retrieve) | 100% (6/6) |
| Paraphrase hit-rate | 100% (237/237) |
| Answer faithfulness | 100% (92/92) |
| Citation validity | 100% (92/92) |
| Refusal precision (no-answer) | 100% (5/5: 4 gate, 1 generator) |
| Ungrounded entity mentions | 0 (over 92 generated answers) |

Method: hit-rate@k checks that the expected source appears among the retrieved top-k;
faithfulness checks that the generated answer contains expected key terms; refusal precision
checks that the gate fires on unanswerable questions; follow-up hit-rate runs the
conversational path (condense the follow-up against its transcript, then route) and is scored
as its own row so the single-turn numbers stay comparable. Ungrounded entity mentions counts
known Pokemon and move names a generated answer uses that appear in no retrieved passage:
knowledge leakage that keyword checks cannot see, because an answer can contain every
expected term and still be decorated with world knowledge. Paraphrase hit-rate scores frozen
Gemma rewordings of each gold question ([eval/paraphrases.yaml](eval/paraphrases.yaml),
entity names guarded verbatim) against the same expected source, because retrieval bugs have
repeatedly hidden behind the one phrasing the gold set happened to use; paraphrases of
unanswerable questions must still be refused. Citation validity checks that every `[n]`
marker in a generated answer points at a passage that was supplied, and that every
non-refusal answer cites at least one; it does not check that the cited passage supports
the claim. Retrieval and refusal on
single-turn questions are deterministic, and generation and condensation decode at
temperature 0 with a fixed seed, so the generation-side rows no longer vary with sampling.
Gold questions live in [eval/questions.yaml](eval/questions.yaml). The harness exits nonzero
on a miss in any row; a local pre-push hook runs it before every publish. A companion command,
`python -m eval.band_report`, prints each gate signal's answerable and no-answer bands with
margins against the configured thresholds; the bands moved with every corpus growth, and this
makes the drift visible before the eval breaks.

The retrieval row above scores the final top 8, after keyword fusion, the reranker and title
anchoring, so it cannot see how good the embedder is on its own. `python -m eval.vector_recall`
asks the vector leg alone where the gold source ranks, over the 59 retrieval questions that
reach it and their 150 paraphrases. It drove three changes:

| `nomic-embed-text` | In 60 candidates | In top 8 | MRR |
|--------------------|------------------|----------|-----|
| raw text, `ef_search` 60 | 88.0% | 70.8% | 0.525 |
| + `search_document:` / `search_query:` task prefixes, sentence-form pokedex line | 94.7% | 82.8% | 0.619 |
| + `ef_search` 200 (matches exact search) | 100.0% | 82.8% | 0.627 |
| Harrier 0.6B instead (1024-dim, instruction on queries), same pipeline | 98.1% | 82.8% | 0.596 |

The prefixes alone lost the "Sleeping Pokemon" paraphrases: the pokedex identity line was a
fragment ("Snorlax (Normal-type Pokemon). Sleeping Pokémon.") that embedded too tersely, and
rewriting it as a sentence fixed that. At `ef_search` 60 the HNSW index's misses depended on
the order the graph was built in, so two indexes with identical rows disagreed in the full
eval; 200 removed that on this set. The full eval stayed at 100%
throughout. Harrier 0.6B, which led a 20,000-video retrieval test elsewhere, is statistically
tied with nomic here: each finds 12 top-8 golds the other misses, and the MRR gap (+0.027 to
nomic) sits well inside its 95% interval (±0.067, paraphrases grouped with their question).
The corpus phrasing and gold labels were tuned against nomic over months, so a tie is if
anything generous to nomic. This table is the baseline for other candidates.

Later it turned out the live leg had not been using the index at all, most of the time. The
vectors are stored out of line (TOAST), so the planner costs a scan of the small main table
and picks an exact full scan (~42 ms); and because psycopg prepares the query after five runs,
a cached generic plan sometimes went the other way, so the leg flipped between exact search and
the index depending on which plan got cached. Forcing the index exposed that `ef_search` 200 is
not exact after all: "Does Sitrus Berry outperform Oran Berry?" got none of exact search's
top 8 (the graph walk stalls in another region). Over all 374 eval questions, forced HNSW at
`ef_search` 1000 (pgvector's maximum, with `iterative_scan` so the monotype filter can't
starve the leg) matched exact search's top 8 on every question at 9.5 ms against 42 ms, and the
gold ranks were identical on all 209 recall items. Settings changed mid-transaction don't
invalidate a cached plan, which also made the first comparison script contradict itself.

The reranker was the other half of the latency. A larger batch size, the obvious first guess,
made it slower. Profiling showed fp32 matrix multiplies at MiniLM's small layer shapes run at
about 2 TFLOPS on the R9700 (large ones reach 15), so scoring ~95 candidates took ~250 ms. In
fp16 it takes ~25 ms, and over 40 real candidate sets the scores moved at most 0.0024 with no
change to any top 8; the gate bands moved by 0.001 and the full eval stayed at 100%. With the
forced HNSW index, retrieval went from a 307 ms median per question to 55 ms.

The gold set above has one known blind spot: every question is answered by one routing pass.
[eval/multistep.yaml](eval/multistep.yaml) holds 11 two-hop questions ("does Kingambit's most
common teammate outspeed Garchomp?" needs the teammate, then the speed check) and 12
count/filter questions ("how many Ghost types have base Speed over 100?"), with answers
computed from the same PokeAPI and usage data the tools read. `python -m eval.run_multistep`
scores them separately from the gate, along with 66 frozen paraphrases. The single routing
pass scored 0/11 and 0/12: it answered the first hop or refused, and it counted only the
handful of passages it retrieved. With multi-step questions sent to the tool-calling agent,
`/ask` scores 11/11 and 12/12 on the originals and 29/30 and 36/36 on the paraphrases.
`MULTISTEP_AGENT=false` shows the single pass alone.

| Multi-step set | Single-pass router | `/ask` with the agent |
|----------------|--------------------|-----------------------|
| Two-hop | 0/11 | 11/11 (paraphrases 29/30) |
| Count / filter | 0/12 | 12/12 (paraphrases 36/36) |

The questions above were all written by us or by a model, so they show how the system
does on what we thought to ask. `python -m eval.fetch_real` samples questions people
really asked (845 titles from PokemonDB's question board and the Pokemon tags of Stack
Exchange's gaming site, each read the way its owner permits), `eval/qtypes.py` sorts
them by kind with one constrained model call each, and `python -m eval.run_real` takes
them down the `/ask` path. They have no gold, so the table says what happened to them,
not what was right:

| Kind of question | Real questions | Share | Share of the gold | Answered |
|---|---|---|---|---|
| Playing the games: where, how to catch or evolve, shiny odds | 205 | 24% | 0% | 67 |
| How a move, ability or item works | 150 | 18% | 9% | 100 |
| Other games and products | 120 | 14% | 3% | 13 |
| Lore and trivia | 93 | 11% | 1% | 23 |
| A stored fact about one Pokemon, move or item | 67 | 8% | 14% | 36 |
| Lists and counts over every Pokemon | 44 | 5% | 16% | 17 |
| What to run on a Pokemon | 41 | 5% | 6% | 18 |
| Usage | 39 | 5% | 13% | 10 |
| Teams and counters | 27 | 3% | 13% | 2 |
| Strategy | 26 | 3% | 1% | 2 |
| Learnsets | 17 | 2% | 2% | 11 |
| Type matchups and calculations | 2 | 0.2% | 23% | 1 |

Thirteen more could not be answered from their title alone, and one timed out. "Answered"
is an answer that commits to something: 303 of 844, against 511 refusals and 30 answers
that refuse in other words. What the gold could not have shown:

- **The mix.** Nearly a quarter of the gold is calculator questions and two of these
  844 are; the deterministic tools took three. These two boards lean toward people
  playing the games, and the forums where competitive players ask turn scripts away, so
  the true mix lies somewhere between. Even so, 160 of these are about battling and 47 of
  those about doubles, which the corpus holds nothing on. A question that wants usage,
  sets or teams for a format the corpus lacks is now refused before retrieval, with the
  formats it does cover named: 34 of the 844, two of which had been answered from Gen 9
  OU data.
- **What refusing costs.** A third of all questions (283) were retried through the
  tool-calling agent after the narrator refused, and those retries took half of all the
  time spent. They produced 54 answers.
- **How answers fail.** Read by hand, a wrong answer here is seldom unsupported. It rests
  on a passage about a neighboring thing and answers a question nobody asked: "Can we
  get normal Gible in Black 2?" was answered "Yes, ... the player can obtain a Shiny
  Gible". The gate scores whether a passage is about the question, and the checks score
  whether the answer follows from its passage. Nothing yet scores whether the answer is
  to the question.

The sample is other people's writing and is not in the repo; `fetch_real` rebuilds one.

## Corpora

The engine is corpus-agnostic via a small [`CorpusLoader`](api/corpora/base.py) interface,
and the index is multi-corpus: every chunk carries a corpus tag, ingest rebuilds one corpus
at a time, and retrieval (and the `/ask` API) can optionally scope to a single corpus.
A rebuild embeds everything first and swaps the corpus in one transaction, so a failed
ingest leaves the old one serving. Each chunk stores a hash of its embedding model and
text, and a re-ingest only embeds chunks whose hash changed (crystal_battle: 12.9 s cold,
0.6 s unchanged). A running API notices the swap and rebuilds its term-rarity table.
Shipped adapters:

- **`markdown_dir`**: point it at any folder of `.md` / `.txt` files.
- **`crystal_battle`**: a competitive-Pokemon meta analyst over real Smogon usage statistics
  (per-species moves, items, abilities, teammates, and checks for Gen 9 OU and Gen 2 OU) plus
  example team builds, extracted from the [crystal-battle](https://github.com/Hugh-ONeill/crystal-battle)
  project. Ask *"What item does Kingambit most commonly run?"* and get a cited answer from
  actual ladder data.
- **`bulbapedia`**: encyclopedic prose from [Bulbapedia](https://bulbapedia.bulbagarden.net/),
  read from a local cache written by a polite crawler (`python api/corpora/bulbapedia_crawl.py`,
  batched MediaWiki API queries, maxlag cooperation, descriptive User-Agent, resumable cache).
  Section-level filtering keeps the knowledge (lead, Biology, Effect, mechanics pages) and
  drops anime episodes, TCG, galleries, and sprites. Bulbapedia content is CC BY-NC-SA 2.5:
  the cache never ships, every document carries its source URL, and this stays a local
  personal-use corpus.
- **`smogon`**: expert competitive strategy from Smogon's Strategy Dex via the
  [@pkmn data mirror](https://data.pkmn.cc) (Smogon discourages scraping their site; the
  mirror exists for the ecosystem): peer-reviewed per-Pokemon analyses and named recommended
  sets with exact spreads, for Gen 9 OU and Gen 2 OU. The sets also power the calc tools'
  standard-set mode: "does standard Kingambit's Sucker Punch OHKO standard Dragapult?" runs
  the engine with both Pokemon's real Smogon builds (nature, EVs, item, ability) instead of
  neutral assumptions. Local personal use, attributed, never redistributed.
- **`pokeapi`**: general Pokemon knowledge from the [PokeAPI](https://github.com/PokeAPI/pokeapi)
  CSV dataset: one citable document per species (types, base stats, abilities, Pokedex
  entries), per move, per ability, per item, and per learnset. ~4,500 documents; a sparse
  checkout of just `data/v2/csv` is enough (see `.env.example`). Two dataset gaps are handled
  in the adapter: items missing effect prose fall back to their flavor text, and gen 9 items
  (Booster Energy, Covert Cloak, ...) have no text in the dataset at all, so the top few are
  hand-transcribed and marked as such in their metadata.

## MCP server

The same data and calculators are available to any MCP client as typed tools, served at
`/mcp` by the API process (Streamable HTTP) or over stdio:

```bash
claude mcp add --transport http poke-expert http://127.0.0.1:8000/mcp   # or any MCP client
.venv/bin/python api/mcp_server.py                                      # stdio
```

The stdio server reads the repo's `.env` wherever its client starts it from.

| Kind | Tools |
|------|-------|
| Lookups | `get_pokemon` (with what its typing is weak to and resists), `find_pokemon` (whole-dex filter with an exact count), `get_move`, `get_item`, `get_ability` (with every Pokemon that has it), `can_learn`, `who_learns` (exact count, optional type filter), `get_usage`, `usage_rankings` |
| Calculators | `type_matchup`, `speed_check`, `speed_tiers`, `damage_calc`, `ohko_search`, `survive_search`, `counters`, `monotype_stat_ranking` |
| Teams | `recommend_teammates`, `build_team`, `analyze_team`, `team_speed_chart`, `analyze_pokepaste` |
| Search | `search_corpus` (passages plus the refusal gate's verdict; no passages when unanswerable) |

Names are validated on the server: a typo or nickname resolves, anything else is an error
that lists close matches, never an empty result. Empty optional arguments count as unset, and
argument keys have no spaces. The server binds to localhost and has no authentication.

## Tuned reranker

The stock cross-encoder was trained on web search queries, and on this corpus it needs a
patch: a bonus for passages whose title carries one of the question's rare terms, without
which six gold questions lose their source. `reranker/` builds a copy fine-tuned on the
corpus itself. Switched on, it orders the final passages, and the stock model with its
bonus fills two reserved slots and keeps scoring the refusal gate.

| Questions answered by retrieval | Stock model: source first, MRR | Tuned model leading |
|---|---|---|
| Gold, 56 | 47, 0.905 | 51, 0.946 |
| Paraphrases, 143 | 112, 0.863 | 121, 0.905 |
| Unnamed entities, 26 | 18, 0.788 | 23, 0.923 |
| Blind set, held-out half, 155 | 128, 0.897 | 148, 0.976 |

The gold source stays in the final eight for every gold question and paraphrase; one
unnamed description loses it and two held-out blind questions gain it. Answers do not
change: the blind set is answered correctly 312 times out of 320 either way, because the
narrator already found the answer when its passage was anywhere in the eight. What
changes is which passage comes first, which matters to clients of `/retrieve` and to what
a citation points at. The blind questions were written the way the training questions
were (by another model, from other documents), so the first three rows are the cleaner
evidence. It adds about 30 ms to retrieval.

```bash
python -m reranker.gen_questions      # the narrator model writes a question per sampled passage; about an hour
python -m reranker.mine_negatives     # hard negatives from the live retrieval pool
pip install -e './api[rerank]'        # datasets and accelerate, for the trainer only
CUDA_VISIBLE_DEVICES=0 python -m reranker.fit
```

No training passage comes from a document an eval question is scored against. To switch
the result on, set `RERANK_ORDER_MODEL` to the saved model and `RERANK_ORDER_DTYPE=float16`
in `.env`, then run `python -m eval.gate_fit`: the gate reads the stock model's score of
whatever comes first, so a new ordering needs the threshold looked at again, and that
command shows what each threshold would refuse over every answerable and no-answer
question. The model is a local file. The numbers in the Evaluation section were measured
with the stock model alone.

## Run it

```bash
cp .env.example .env            # set OLLAMA_HOST, model names, corpus paths
docker compose up -d                       # postgres+pgvector, api, web
docker compose exec api python -m ingest crystal_battle pokeapi   # build the index
# open http://localhost:5173
```

No Docker? Any Postgres with the pgvector extension works:

The damage-calc tool needs [poke-engine](https://github.com/pmariglia/poke-engine) built
from source with gen 9 features (`maturin build --release --no-default-features --features
terastallization` in `poke-engine-py`, then pip install the wheel); without it, damage
questions fall through to retrieval.

```bash
python -m venv .venv && .venv/bin/pip install -e './api[dev]'
# or the exact pinned set the eval numbers came from (see the header of api/requirements.lock)
# point DATABASE_URL in .env at your Postgres, then:
.venv/bin/python api/ingest.py crystal_battle pokeapi
.venv/bin/uvicorn --app-dir api main:app --port 8000
.venv/bin/pytest tests          # routing, name repair and MCP tools; a few seconds
pyright                         # type check (pyrightconfig.json); 0 errors
.venv/bin/python -m eval.run_eval          # the gate: 110 gold questions + paraphrases
.venv/bin/python -m eval.run_multistep     # two-hop and count questions through /ask's path
.venv/bin/python -m eval.run_unnamed       # typos, descriptions, nicknames
.venv/bin/python -m eval.run_no_answer     # 23 questions that must be refused
.venv/bin/python api/refresh_stats.py       # stage the newest Smogon month and report what moved; --apply swaps it in
.venv/bin/python -m eval.run_agent --set gold   # a model calling the MCP tools freely
```

## Roadmap

- [x] MVP: ingest → vector search → cited answer → chat UI
- [x] Streaming responses (SSE)
- [x] "I don't know" threshold, tuned via the eval
- [x] Eval harness with published numbers
- [x] Hybrid retrieval (vector + weighted full-text, reciprocal rank fusion)
- [x] Cross-encoder reranking, now also scoring the refusal gate
- [x] Question router + deterministic tools (type matchups with conditional immunities, speed checks, stat queries)
- [x] poke-engine damage calculator tool (neutral spreads, true engine rolls, n-HKO verdicts)
- [x] Battle-state-aware calc inputs: boosts, setup moves, items, natures, EVs, burn, weather, Tera
- [x] Tiered OHKO escalation search ("what would it take to OHKO?")
- [x] Defensive escalation search ("what would it take to survive?")
- [x] Cross-referenced ability immunities in damage answers, with observed usage rates
- [x] Terrain, doubles spread reduction, and per-Pokemon modifier binding in calc questions
- [ ] Monotype moveset tables and replay ingestion for the crystal-battle corpus
- [ ] Validate the k8s manifests end to end
- [x] Conversational memory: stateless history-in-request, follow-up condensation, its own eval metric
- [x] `/retrieve`: routed passages + tool outputs without generation, for external narrators
- [x] Ungrounded-entity eval metric (knowledge leakage the keyword proxy can't see)
- [x] Band-drift report: gate-signal bands and threshold margins as one command
- [x] Pre-push eval hook (harness exits nonzero on any miss)
- [x] Paraphrase-robustness gold: frozen rewordings of every gold question, scored as their own row
- [x] Speed-tiers tool: "what outspeeds X?" from the usage top 30, with the Choice Scarf math
- [x] Entity-name repair before routing: typos by edit distance, nicknames by table
- [x] MCP server: 23 typed tools at `/mcp` and over stdio, names validated server-side
- [x] Multi-step questions in `/ask`: a tool-calling agent gathers, the narrator answers
- [x] Router-versus-agent comparison on the gold set and on unread multi-step paraphrases
- [x] Per-sentence check that a cited passage supports its sentence (`api/verify.py`, shown after the answer)
- [x] A log of real questions (`api/asklog.py`) and a sample of ones real people asked, by kind
- [ ] A check that an answer is to the question asked, not to a neighboring one
