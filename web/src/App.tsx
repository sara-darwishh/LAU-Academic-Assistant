import { useEffect, useRef, useState, type FormEvent } from "react";
import { ask, plan, rules as loadRules } from "./api";
import { AnswerView } from "./AnswerView";
import { PlanView } from "./PlanView";
import { RulePage } from "./RulePage";
import { Simulator } from "./Simulator";
import { TOPICS } from "./topics";
import type { Answer, Plan, Source } from "./types";

interface Entry {
  id: number;
  question: string;
  answer?: Answer;
  plan?: Plan;
  problem?: string;
}

const RESULTS: { [status: string]: string } = {
  answered: "Answered", refused: "No answer found", clarify: "Needed a detail", blocked: "Not confirmed", error: "Not available",
  planned: "Answered", needs_info: "Needed a detail",
};

function resultOf(entry: Entry) {
  return RESULTS[entry.answer?.status ?? entry.plan?.status ?? ""] ?? (entry.problem ? "Not available" : "Working on it");
}

function Waiting() {
  return (
    <div className="sheet waiting">
      <p className="answer-text">Finding your answer</p>
      <div className="progress" aria-hidden="true" />
      <p className="small">This usually takes 5 to 20 seconds.</p>
    </div>
  );
}

export function App() {
  const [view, setView] = useState("home"); // home, gpa, or the id of a topic
  const [text, setText] = useState("");
  const [entries, setEntries] = useState<Entry[]>([]); // only in this tab: closing or reloading the page forgets them
  const [current, setCurrent] = useState<number | null>(null);
  const [rules, setRules] = useState<Source[]>([]);
  const [open, setOpen] = useState<Source | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const box = useRef<HTMLTextAreaElement>(null);
  const main = useRef<HTMLElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const history = useRef<HTMLDialogElement>(null);
  const topic = TOPICS.find((t) => t.id === view);
  const entry = entries.find((e) => e.id === current);
  const busy = entries.some((e) => !e.answer && !e.plan && !e.problem);
  const inside = topic ? rules.filter((r) => topic.topics.includes(r.topic) && r.rule_id !== topic.without) : [];

  useEffect(() => {
    loadRules().then(setRules, () => setRules([]));
  }, []);
  useEffect(() => {
    if (open) dialog.current?.showModal?.();
  }, [open]);
  useEffect(() => {
    if (showHistory) history.current?.showModal?.();
  }, [showHistory]);

  function go(next: string) {
    setView(next);
    setCurrent(null);
    // On a phone the menu stands above the page, so bring the page into view.
    if ((main.current?.getBoundingClientRect().top ?? 0) < 0) main.current?.scrollIntoView({ block: "start" });
  }

  async function send(message: string, how: "ask" | "plan" = "ask") {
    if (busy || !message.trim()) return;
    const id = Date.now();
    setEntries((all) => [{ id, question: message }, ...all]);
    setCurrent(id);
    setText("");
    window.scrollTo?.({ top: 0 });
    let change: Partial<Entry>;
    try {
      change = how === "ask" ? { answer: await ask(message) } : { plan: await plan(message) };
    } catch (error) {
      change = { problem: (error as Error).message };
    }
    setEntries((all) => all.map((e) => (e.id === id ? { ...e, ...change } : e)));
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    send(text);
  }

  /** Put the question back in the box, so that the student can add to it. */
  function edit(question: string) {
    go("home");
    setText(`${question.trim()} `);
    setTimeout(() => box.current?.focus());
  }

  const item = (id: string, name: string) => (
    <li key={id}>
      <button type="button" aria-current={view === id && !entry ? "page" : undefined} onClick={() => go(id)}>{name}</button>
    </li>
  );
  const section = (id: string, name: string, about: string) => (
    <li key={id}>
      <button type="button" onClick={() => go(id)}>
        <strong>{name}</strong>
        <span>{about}</span>
      </button>
    </li>
  );
  const questions = (list: string[]) => (
    <ul className="questions">
      {list.map((q) => (
        <li key={q}><button type="button" disabled={busy} onClick={() => send(q)}>{q}</button></li>
      ))}
    </ul>
  );

  return (
    <>
      <header className="top">
        <div className="wide">
          <button type="button" className="name" onClick={() => go("home")}>LAU Academic Assistant</button>
          <p>Unofficial student project, not run by LAU</p>
          <button type="button" className="history-button" onClick={() => setShowHistory(true)}>
            History{entries.length > 0 && ` (${entries.length})`}
          </button>
        </div>
      </header>

      <div className="wide frame">
        <nav aria-label="Main">
          <ul>{item("home", "Home")}</ul>
          <h2>Academic rules</h2>
          <ul>{TOPICS.map((t) => item(t.id, t.name))}</ul>
          <h2>Tools</h2>
          <ul>{item("gpa", "GPA after a repeat")}</ul>
        </nav>

        <main ref={main}>
          <div aria-live="polite">
            {entry && (
              <article className="entry">
                <h1 className="question">{entry.question}</h1>
                {entry.answer ? (
                  <AnswerView key={entry.id} answer={entry.answer} onEdit={() => edit(entry.question)}
                    onClarify={busy ? undefined : (detail) => send(`${entry.question} ${detail}`)} />
                ) : entry.plan ? (
                  <PlanView plan={entry.plan} />
                ) : entry.problem ? (
                  <p className="sheet problem">{entry.problem}</p>
                ) : (
                  <Waiting />
                )}
                {!busy && <button type="button" className="quiet again" onClick={() => go("home")}>Ask a new question</button>}
              </article>
            )}
          </div>

          {!entry && view === "home" && (
            <>
              <form onSubmit={submit}>
                <h1>Ask about LAU's academic rules</h1>
                <p className="lead">Write your question. You get the rule, the exact words that prove it, and a link to LAU's page.</p>
                <div className="ask-row">
                  <textarea ref={box} aria-label="Your question" rows={2} maxLength={500} value={text}
                    placeholder="For example: I got a D in a course. Can I repeat it?"
                    onChange={(e) => setText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
                    }} />
                  <button className="ask" disabled={busy || !text.trim()}>{busy ? "Wait" : "Ask"}</button>
                </div>
                <p className="small">Questions go to an outside AI service, so leave out your name and ID.</p>
              </form>
              <section className="sections" aria-labelledby="sections-title">
                <h2 id="sections-title">Or choose a section</h2>
                <ul>
                  {TOPICS.map((t) => section(t.id, t.name, t.about))}
                  {section("gpa", "GPA after a repeat", "A calculator: see what each new grade would do to your GPA.")}
                </ul>
                <p>Looking for something else, such as tuition or housing? Ask anyway, and you get the link to LAU's official page.</p>
              </section>
            </>
          )}

          {!entry && view === "gpa" && <Simulator onAsk={(message) => send(message, "plan")} />}

          {!entry && topic && (
            <div className="topic">
              <header>
                <h1>{topic.name}</h1>
                <p className="lead">{topic.about}</p>
              </header>
              <section>
                <h2>Common questions</h2>
                {questions(topic.questions)}
              </section>
              {inside.length > 0 && (
                <section>
                  <h2>Read the {inside.length === 1 ? "rule" : `${inside.length} rules`}</h2>
                  <ul className="questions">
                    {inside.map((rule) => (
                      <li key={rule.chunk_id}><button type="button" onClick={() => setOpen(rule)}>{rule.title}</button></li>
                    ))}
                  </ul>
                </section>
              )}
              <p>Your question isn't here? <button type="button" className="link" onClick={() => go("home")}>Ask it on the home page</button></p>
            </div>
          )}
        </main>
      </div>

      <footer>
        <div className="wide">
          <p>Check important decisions with your academic advisor or the LAU office.</p>
          <p>A student project. Not connected to or approved by the Lebanese American University.</p>
        </div>
      </footer>

      {open && (
        <dialog ref={dialog} aria-label={open.title} onClose={() => setOpen(null)}
          onClick={(e) => e.target === dialog.current && dialog.current?.close()}>
          <div>
            <RulePage source={open} quotes={[]} />
            <button type="button" className="quiet" onClick={() => dialog.current?.close()}>Close</button>
          </div>
        </dialog>
      )}

      {showHistory && (
        <dialog ref={history} className="drawer" aria-labelledby="history-title" onClose={() => setShowHistory(false)}
          onClick={(e) => e.target === history.current && history.current?.close()}>
          <div>
            <h2 id="history-title">History</h2>
            {entries.length === 0 ? <p>Your questions will be listed here.</p> : (
              <ul className="questions">
                {entries.map((e) => (
                  <li key={e.id}>
                    <button type="button" onClick={() => { setCurrent(e.id); setShowHistory(false); }}>
                      {e.question}
                      <span className="small">{resultOf(e)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
            <p className="small">Kept only while this page is open.</p>
            <div className="row">
              <button type="button" className="quiet" onClick={() => setShowHistory(false)}>Close</button>
              {entries.length > 0 && !busy && (
                <button type="button" className="link" onClick={() => { setEntries([]); setCurrent(null); setShowHistory(false); }}>
                  Clear history
                </button>
              )}
            </div>
          </div>
        </dialog>
      )}
    </>
  );
}
