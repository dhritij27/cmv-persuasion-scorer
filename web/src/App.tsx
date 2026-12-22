import { useState } from "react";
import type { Analysis, Highlights, Lesson } from "./types";
import { EXAMPLES, EXAMPLE_OP } from "./examples";

async function scoreReply(op: string, reply: string): Promise<Analysis> {
  const res = await fetch("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ op, reply }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${res.status})`);
  }
  return res.json();
}

function ordinal(n: number): string {
  const r = Math.round(n);
  const s = ["th", "st", "nd", "rd"];
  const v = r % 100;
  return r + (s[(v - 20) % 10] || s[v] || s[0]);
}

function Gauge({ percentile, benchmark }: { percentile: number; benchmark: number }) {
  return (
    <div className="gauge" role="img" aria-label={`Your reply: ${ordinal(percentile)} percentile. Median reply that changed a mind: ${ordinal(benchmark)} percentile.`}>
      <div className="gauge-track">
        <div className="gauge-fill" style={{ width: `${percentile}%` }} />
        <div className="gauge-benchmark" style={{ left: `${benchmark}%` }} />
        <div className="gauge-you" style={{ left: `${percentile}%` }} />
      </div>
      <div className="gauge-labels">
        <span>0</span>
        <span>100</span>
      </div>
      <p className="gauge-legend">
        <span className="gauge-legend-tick" aria-hidden="true" /> The typical reply that changed someone's
        mind scores higher than {Math.round(benchmark)}% of replies.
      </p>
    </div>
  );
}

const MARK_CLASS: Record<keyof Highlights, string> = {
  reused: "mark-reused",
  certainty: "mark-certainty",
  hedges: "mark-hedge",
};

function escapeRegExp(s: string) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function LessonCard({ lesson }: { lesson: Lesson }) {
  return (
    <li className={`lesson lesson-${lesson.kind}`}>
      <span className="lesson-mark" aria-hidden="true">{lesson.kind === "improve" ? "→" : "✓"}</span>
      <div>
        <h4>{lesson.title}</h4>
        <p className="lesson-detail">{lesson.detail}</p>
        {lesson.advice && <p className="lesson-advice">{lesson.advice}</p>}
      </div>
    </li>
  );
}

function Highlighted({ text, highlights }: { text: string; highlights: Highlights }) {
  // Certainty and hedges take priority over OP reuse when a phrase is in both.
  const kindOf = new Map<string, keyof Highlights>();
  for (const kind of ["reused", "hedges", "certainty"] as (keyof Highlights)[])
    for (const phrase of highlights[kind]) kindOf.set(phrase.toLowerCase(), kind);
  const phrases = [...kindOf.keys()].sort((a, b) => b.length - a.length);
  if (phrases.length === 0) return <p className="highlighted">{text}</p>;

  const pattern = new RegExp(`(?<![\\w'])(${phrases.map(escapeRegExp).join("|")})(?![\\w'])`, "gi");
  const parts = text.split(pattern);
  return (
    <p className="highlighted">
      {parts.map((part, i) => {
        const kind = i % 2 === 1 ? kindOf.get(part.toLowerCase()) : undefined;
        return kind ? <mark key={i} className={MARK_CLASS[kind]}>{part}</mark> : <span key={i}>{part}</span>;
      })}
    </p>
  );
}

export default function App() {
  const [op, setOp] = useState(EXAMPLE_OP);
  const [reply, setReply] = useState("");
  const [result, setResult] = useState<Analysis | null>(null);
  const [scoredReply, setScoredReply] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(e?: React.FormEvent) {
    e?.preventDefault();
    setLoading(true);
    setError("");
    try {
      setResult(await scoreReply(op, reply));
      setScoredReply(reply);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page">
      <header className="masthead">
        <h1>Argument Coach</h1>
        <p className="lede">
          Paste a view you disagree with and your reply. Get feedback on how likely it is to change
          a mind, learned from 218,000 real debates on r/changemyview.
        </p>
      </header>

      <main className="layout">
        <form className="panel compose" onSubmit={submit}>
          <label htmlFor="op">The view you're responding to</label>
          <textarea id="op" rows={4} value={op} onChange={(e) => setOp(e.target.value)} placeholder="CMV: ..." />

          <div className="label-row">
            <label htmlFor="reply">Your reply</label>
            <div className="examples" role="group" aria-label="Load an example reply">
              <span>Try:</span>
              {EXAMPLES.map((ex) => (
                <button type="button" key={ex.label} className="chip" onClick={() => { setOp(EXAMPLE_OP); setReply(ex.reply); }}>
                  {ex.label}
                </button>
              ))}
            </div>
          </div>
          <textarea id="reply" rows={12} value={reply} onChange={(e) => setReply(e.target.value)} placeholder="Write your argument here..." />

          <button className="primary" type="submit" disabled={loading || reply.trim().split(/\s+/).length < 3}>
            {loading ? "Reading…" : "Get feedback"}
          </button>
          {error && <p className="error" role="alert">{error}</p>}
        </form>

        <section className="panel results" aria-live="polite">
          {!result ? (
            <div className="empty">
              <h2>How it works</h2>
              <p>
                The model learned which replies earned a <strong>Δ (delta)</strong>, the award an
                original poster gives when a reply changes their view. Your feedback compares your
                reply with the ones that actually changed minds.
              </p>
              <p className="muted">Pick an example above to see it in action.</p>
            </div>
          ) : (
            <>
              <p className="eyebrow">Your reply</p>
              <h2 className="headline">
                Stronger than <span className="big">{Math.round(result.percentile)}%</span> of real replies
              </h2>
              <Gauge percentile={result.percentile} benchmark={result.winner_median_percentile} />

              {result.improve.length > 0 && (
                <>
                  <h3>Try this</h3>
                  <ul className="lessons">{result.improve.map((l) => <LessonCard key={l.id} lesson={l} />)}</ul>
                </>
              )}
              {result.strengths.length > 0 && (
                <>
                  <h3>Working well</h3>
                  <ul className="lessons">{result.strengths.map((l) => <LessonCard key={l.id} lesson={l} />)}</ul>
                </>
              )}
              {!result.has_op && <p className="muted">Add the view you're responding to for feedback on how well you engage with it.</p>}

              <h3>In your reply</h3>
              <Highlighted text={scoredReply} highlights={result.highlights} />
              <p className="legend">
                {result.has_op && <mark className="mark-reused">reused from the OP</mark>}
                <mark className="mark-hedge">qualifier</mark>
                <mark className="mark-certainty">absolute language</mark>
              </p>
            </>
          )}
        </section>
      </main>

      <footer className="footnote">
        Built from the <a href="https://github.com/dhritij27/cmv-persuasion-scorer">CMV persuasion scorer</a>.
        It's tuned for replies in a debate: on short standalone text it's no better than chance, because
        what <em>sounds</em> persuasive differs from what actually changes minds. Scores are associations, not guarantees.
      </footer>
    </div>
  );
}
