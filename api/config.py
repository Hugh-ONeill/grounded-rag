"""Central config, loaded from environment / .env (see .env.example)."""
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    corpus: str = "markdown_dir"
    corpus_path: str = "./docs"
    crystal_battle_path: str = ""
    pokeapi_path: str = ""
    bulbapedia_cache: str = "~/.cache/grounded-rag/bulbapedia"
    smogon_cache: str = "~/.cache/grounded-rag/smogon"
    # Showdown team validator used by the team generator (node script); the team
    # tools degrade to unvalidated output when it or node is missing
    team_validator: str = "~/Developer/grimoire/team-tools/validate_teams.js"

    ollama_host: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    # Task prefixes the embedder was trained with, prepended on each side (see
    # embeddings.py). Changing the document prefix needs a re-ingest. nomic's own
    # prefixes, measured with eval/vector_recall.py: recall@60 88.0% -> 97.6%,
    # recall@8 70.8% -> 82.8%, MRR 0.525 -> 0.630 (with the sentence-form pokedex
    # identity line); full eval unchanged at 100%.
    embed_doc_prefix: str = "search_document: "
    embed_query_prefix: str = "search_query: "
    llm_model: str = "gemma4:26b-a4b-it-q4_K_M"
    # Context window sent with every LLM call (Ollama's num_ctx). Unset, Ollama picks
    # 4k, 32k or 256k from the machine's VRAM, so the same code silently truncates its
    # prompt on a smaller card: the gatherer's 19 tool schemas alone are about 4,500
    # tokens, more than the 4k tier holds before the question arrives. 32768 is what the
    # eval machine was already getting. Every call sends the same value on purpose:
    # Ollama reloads the model when a request asks for a different window.
    llm_num_ctx: int = 32768

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    chunk_size: int = 900
    chunk_overlap: int = 150
    # 8, not 5: with multiple corpora, near-duplicate docs (a species' learnset,
    # pokedex entry, usage stats) crowd the top ranks; k=5 starved the generator
    top_k: int = 8
    # Tuned via eval/, re-tuned when the corpus grew 10x: on-topic top-1 sims run
    # 0.67-0.84, off-topic up to 0.65 (topically-adjacent chunks creep up as the
    # corpus grows; the margin narrowed from ~0.10 to ~0.02). A score-based gate
    # (reranker) is the durable fix -- see roadmap.
    # NOTE: tuned before the embedder had task prefixes. Prefixed similarities run
    # higher (no-answer top-1 reached 0.698), so this fallback is stale; re-fit it
    # with eval/band_report.py before running with use_reranker=False.
    min_similarity: float = 0.66
    # Second gate signal: weighted keyword rank of the best passage. Entity-named
    # questions ("Is a Sitrus Berry better...") measure >=0.32 via title matches;
    # vocabulary coincidences ("boiling point of water" -> Water Gem) cap at ~0.18.
    min_keyword_rank: float = 0.25

    # Cross-encoder reranker: rescoring (question, passage) pairs after hybrid
    # retrieval. Also the gate's primary signal when enabled: its scores measure
    # "does this passage answer this question", so they stay comparable as the
    # corpus grows, unlike raw cosine bands (see README).
    use_reranker: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Input format the reranker was trained on: "plain" (question, passage) for
    # classic cross-encoders, "qwen3" for Qwen3-Reranker's chat-style yes/no prompt
    # (seq-cls conversions such as tomaarsen/Qwen3-Reranker-0.6B-seq-cls).
    rerank_template: str = "plain"
    # Weights dtype for the reranker. float16: fp32 GEMMs at MiniLM's small shapes run at
    # ~2 TFLOPS on the R9700 (big ones reach 15), so fp32 reranking cost ~250 ms per
    # question. fp16 takes ~25 ms; over 40 real gold-question candidate sets its scores
    # moved at most 0.0024 (logit 0.016) with no top-8 or top-1 change, far inside the
    # gate margins (bands unchanged). bf16 is as fast but moved scores 0.032 and changed
    # 5 top-8 sets. Measured 2026-12-07. Qwen3-Reranker is ~14x faster in fp16 too.
    rerank_dtype: str = "float16"
    # Optional second cross-encoder that only ORDERS passages; the gate keeps reading
    # rerank_model's score. For rerankers whose scores can't separate answerable from
    # no-answer questions (Qwen3-Reranker: a no-answer follow-up scored 0.963, inside
    # its 0.917-1.0 answerable band) but rank better. "" = off.
    # With one set, it leads the final list and the stock model with its title bonus fills
    # the reserved slots (retrieve_hybrid). Measured 2026-12-09 with MiniLM fine-tuned on
    # 5,422 questions written from this corpus' passages plus mined hard negatives (none
    # from a gold or blind document), final-list hits / gold first / MRR on the
    # retrieval-routed questions, stock rule then tuned: gold 56 47 0.905 -> 56 51 0.946;
    # paraphrases 143 112 0.863 -> 143 121 0.905; unnamed 26 18 0.788 -> 25 23 0.923;
    # blind dev 149 128 0.910 -> 149 143 0.971; blind holdout 151 126 0.896 -> 153 146
    # 0.976. The tuned model is a local file, so this stays "" in the repo.
    rerank_order_model: str = ""
    rerank_order_template: str = "plain"
    rerank_order_dtype: str = "float32"
    # Measured over the gold set: answerable questions bottom out at 0.099
    # (telegraphic stat text scores low even when it directly answers), off-topic
    # tops at 0.059. MiniLM chosen over bge-reranker-v2-m3, whose off-topic floor
    # (0.500) sat inside its answerable band.
    # What this gate is and is not (measured 2026-12-07 on eval/no_answer.yaml, 23
    # no-answer questions wider than the gold's five): it refuses the off-topic ones
    # (9 of 23) and saves their generation. It cannot refuse a question that sits next
    # to real data: "What was the most used Pokemon in Gen 5 OU?" scores 1.000 against
    # the Gen 2 and Gen 9 rankings, so the no-answer band (0 to 1.000) covers the whole
    # answerable band (0.593 to 1.0) and no threshold separates them. Those 14 were all
    # refused by the generator's grounding prompt. Keep this as a cheap pre-filter.
    # Re-fit 2026-12-10 with eval/gate_fit.py over every question there is (538 answerable
    # and 34 no-answer reach the gate), after the final ordering changed twice. With a
    # tuned ordering model leading (rerank_order_model), the lowest answerable question
    # scores 0.091 on this signal and the next 0.260; at 0.05 none of the 538 is refused
    # and 20 of the 34 no-answer questions are, at the old 0.08 it is 0 and 21 with only
    # 0.011 of room under an answerable question. Under the stock ordering alone, one
    # answerable paraphrase sits at 0.038 and is refused at either value. A question the
    # gate lets through wrongly costs one generation, which the narrator refuses; one it
    # refuses wrongly is a wrong answer, so the threshold leans low.
    min_rerank_score: float = 0.05
    # Added to a passage's rerank LOGIT when its title contains one of the question's
    # rare (IDF-selected) lexemes: entity-titled docs must outrank generic definitional
    # prose about the question's other nouns. In logits since 2026-12-09 (it was 0.35 on
    # the 0-1 score, which near 1.0 put every titled passage above every other one).
    title_anchor_logits: float = 4.0
    # Of the top_k passages, this many are kept for the cross-encoder's own best picks
    # that the title bonus pushed out (see retrieve._pick, which has the measurements).
    rerank_reserved_slots: int = 2

    # Multi-step questions (two-hop, whole-dex counts) go to the tool-calling agent
    # (agent.py) instead of the single routing pass. Shape is decided by router.needs_agent
    # (regexes, free) and then, when this is on, by a one-word LLM classification
    # (~180 ms): the regexes caught 42 of 67 unseen rewordings, the classifier 65.
    multistep_agent: bool = True
    # Damage, OHKO and survive questions: the router picks the calculator, the LLM fills
    # its arguments (agent.fill), instead of the regex parse that guesses the attacker by
    # distance to the move name. Off, the regex parse runs (as in the routing tests).
    llm_tool_args: bool = True
    # How the model hands over those arguments. False: a native tool call, and only if
    # that yields nothing a JSON object decoded under the tool's own schema (Ollama's
    # `format`). True: the schema path only. Same answers either way; the schema path
    # never fails to fill but takes 1.5 s against 0.6 s (see agent.fill).
    fill_schema: bool = False
    multistep_classifier: bool = True
    # The most tokens the narrator may write in one answer. An answer has no natural
    # ceiling: asked for every type shared by more than one Pokemon, it listed names for
    # 9,536 characters, 144 of them "Braixen," in a row. Over 844 real questions the
    # longest answer that was not such a loop was 2,287 characters (about 600 tokens)
    # and nine in ten were under 1,150, so this cuts nothing that was an answer.
    answer_max_tokens: int = 1500
    # Refuse, before any retrieval or model call, a question that asks for competitive
    # data (usage, sets, teams, counters) in a format the corpus does not hold
    # (router.out_of_scope). False: such a question takes the usual path and is
    # refused, when it is, by the gate or the narrator.
    scope_check: bool = True

    # After an answer has streamed, check every cited sentence against the passages it
    # cites (verify.check_answer: the anchor check, then the narrator's own model as a
    # judge) and send what fails as a `checks` event. The answer is never rewritten or
    # held back: the event arrives after the last token, about 0.2 s per cited sentence.
    post_answer_check: bool = True

    # Where /ask and /retrieve record each question they are sent, with its route, the
    # gate's verdict and whether the answer refused (asklog.py). One JSON line each;
    # local only. "" turns it off.
    ask_log: str = "~/.local/state/grounded-rag/ask.jsonl"

    # HNSW search breadth for the vector leg (pgvector hnsw.ef_search; raised to the
    # LIMIT when that is larger). 1000 is pgvector's maximum and the smallest value
    # whose top 8 matched exact search on every eval question; see the comment in
    # retrieve._vector_query.
    hnsw_ef_search: int = 1000

    # nomic-embed-text is 768-dim. Change if you swap embedding models.
    embed_dim: int = 768
    # Matryoshka (MRL) embedders such as qwen3-embedding are trained so a vector's
    # leading dims are a usable smaller embedding. True keeps the first embed_dim
    # dims of each vector and re-normalizes. Off by default, so a non-MRL model whose
    # size doesn't match embed_dim fails loudly at insert instead of being cut.
    embed_truncate: bool = False

    class Config:
        # The repo's own .env wherever the process was started from, then one in the
        # working directory, which wins. An MCP client starts the stdio server from its
        # own directory: with only the second, every tool there failed for want of the
        # data paths.
        env_file = (str(Path(__file__).resolve().parent.parent / ".env"), ".env")


settings = Settings()
