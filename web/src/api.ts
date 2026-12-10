// Thin client for the streaming /ask endpoint. Parses the SSE stream:
//   event: question -> follow-up rewritten as a standalone question (shown so the
//                      user can see what was actually retrieved)
//   event: sources  -> the retrieved citations (render as chips)
//   event: token    -> answer text, appended as it arrives
//   event: checks   -> after the answer: the cited sentences that the passages they
//                      cite do not support (the answer text itself is never changed)
//   event: done     -> stream complete
export interface Source {
  source: string;
  title: string;
  content: string;
  similarity: number;
}

// One cited sentence the post-answer check could not support: names or numbers that
// are in none of its cited passages (missing), or the judge's verdict (supported is
// false; null means the judge could not be asked).
export interface FlaggedSentence {
  sentence: string;
  cites: number[];
  missing: string[];
  misspelled?: [string, string][]; // [as written, as the cited passage has it]
  supported: boolean | null;
}

export interface Checks {
  checked: number;
  flagged: FlaggedSentence[];
}

// A prior conversation turn. The server is stateless: the transcript rides along
// in each request and is only used to condense follow-ups before retrieval.
export interface Turn {
  role: "user" | "assistant";
  content: string;
}

const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export async function ask(
  question: string,
  history: Turn[],
  onSources: (s: Source[]) => void,
  onToken: (t: string) => void,
  onQuestion?: (standalone: string) => void,
  onChecks?: (c: Checks) => void
): Promise<void> {
  const res = await fetch(`${API}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
  });
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const events = buf.split("\n\n");
    buf = events.pop() ?? "";
    for (const ev of events) {
      const type = ev.match(/event: (\w+)/)?.[1];
      const data = ev.match(/data: ([\s\S]*)/)?.[1];
      if (!type || data === undefined) continue;
      if (type === "sources") onSources(JSON.parse(data));
      else if (type === "token") onToken(JSON.parse(data));
      else if (type === "question") onQuestion?.(JSON.parse(data).standalone);
      else if (type === "checks") onChecks?.(JSON.parse(data));
    }
  }
}
