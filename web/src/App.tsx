import { useState } from "react";
import { ask, Checks, Source, Turn } from "./api";

// Minimal but functional chat UI: a running transcript with per-answer cited
// sources. Follow-ups are resolved server-side from the transcript we send along
// (the server keeps no session state); when the server rewrites a follow-up, the
// standalone question is shown under the user's message.
interface Msg {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  standalone?: string; // the rewrite of the PRECEDING user question, when one happened
  checks?: Checks; // arrives after the answer: cited sentences its sources do not support
}

export default function App() {
  const [q, setQ] = useState("");
  const [messages, setMessages] = useState<Msg[]>([]);
  const [busy, setBusy] = useState(false);

  const patchLast = (patch: (m: Msg) => Msg) =>
    setMessages((ms) => [...ms.slice(0, -1), patch(ms[ms.length - 1])]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const question = q.trim();
    if (!question || busy) return;
    const history: Turn[] = messages.map(({ role, content }) => ({ role, content }));
    setBusy(true);
    setQ("");
    setMessages((ms) => [
      ...ms,
      { role: "user", content: question },
      { role: "assistant", content: "" },
    ]);
    try {
      await ask(
        question,
        history,
        (s) => patchLast((m) => ({ ...m, sources: s })),
        (t) => patchLast((m) => ({ ...m, content: m.content + t })),
        (standalone) => patchLast((m) => ({ ...m, standalone })),
        (checks) => patchLast((m) => ({ ...m, checks }))
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <main style={{ maxWidth: 720, margin: "2rem auto", fontFamily: "system-ui" }}>
      <h1 style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
        grounded-rag
        {messages.length > 0 && (
          <button
            type="button"
            onClick={() => setMessages([])}
            disabled={busy}
            style={{ fontSize: "0.5em", fontWeight: "normal" }}
          >
            new conversation
          </button>
        )}
      </h1>

      {messages.map((m, i) =>
        m.role === "user" ? (
          <section key={i} style={{ marginTop: 24 }}>
            <strong>{m.content}</strong>
            {messages[i + 1]?.standalone && (
              <div style={{ color: "#888", fontSize: "0.85em", marginTop: 4 }}>
                ↳ searched as: {messages[i + 1].standalone}
              </div>
            )}
          </section>
        ) : (
          <section key={i} style={{ marginTop: 12 }}>
            <div style={{ whiteSpace: "pre-wrap", lineHeight: 1.5 }}>
              {m.content || (busy && i === messages.length - 1 ? "…" : "")}
            </div>
            {/* The post-answer check's findings. The container is a polite live region
                and is rendered from the start, empty, so that a screen reader announces
                the note when it arrives after the answer; a region created together
                with its text is often not announced. Polite, not assertive: nothing
                here stops the reader from carrying on. */}
            <div role="status">
              {(m.checks?.flagged.length ?? 0) > 0 && (
                <div
                  style={{
                    marginTop: 8,
                    padding: "6px 10px",
                    borderLeft: "3px solid #8a5a00",
                    background: "#fff6dd",
                    color: "#4a3200",
                    fontSize: "0.9em",
                  }}
                >
                  <p style={{ margin: 0 }}>
                    Not confirmed by the sources cited ({m.checks!.flagged.length} of{" "}
                    {m.checks!.checked} cited sentences):
                  </p>
                  <ul style={{ margin: "4px 0 0", paddingLeft: 20 }}>
                    {m.checks!.flagged.map((f, j) => (
                      <li key={j}>
                        {f.sentence}
                        {f.missing.length > 0 && <> (not in the cited passage: {f.missing.join(", ")})</>}
                        {(f.misspelled ?? []).map(([written, meant], k) => (
                          <span key={k}> (the passage has {meant}, not {written})</span>
                        ))}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
            {(m.sources?.length ?? 0) > 0 && (
              <details style={{ marginTop: 8, fontSize: "0.9em" }}>
                <summary>Sources ({m.sources!.length})</summary>
                <ol>
                  {m.sources!.map((s, j) => (
                    <li key={j} title={s.content}>
                      <code>{s.source}</code> ({(s.similarity * 100).toFixed(0)}% match)
                    </li>
                  ))}
                </ol>
              </details>
            )}
          </section>
        )
      )}

      <form onSubmit={submit} style={{ display: "flex", gap: 8, marginTop: 24 }}>
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder={messages.length ? "Ask a follow-up…" : "Ask a question…"}
          style={{ flex: 1, padding: 8 }}
        />
        <button disabled={busy}>{busy ? "…" : "Ask"}</button>
      </form>
    </main>
  );
}
