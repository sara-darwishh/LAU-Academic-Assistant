import { useEffect, useRef, useState, type FormEvent } from "react";
import { ask, plan, rules as loadRules } from "./api";
import { AnswerView } from "./AnswerView";
import { FOLDERS } from "./folders";
import { PlanView } from "./PlanView";
import { RulePage } from "./RulePage";
import { Scene } from "./Scene";
import { Simulator } from "./Simulator";
import type { Answer, Plan, Source } from "./types";

interface Entry {
  id: number;
  question: string;
  folder: string;
  answer?: Answer;
  plan?: Plan;
  problem?: string;
}

function Waiting({ total }: { total: number }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, []);
  return (
    <div className="sheet waiting">
      <p className="answer-text">Searching {total || "the"} rules, writing an answer, then checking it.</p>
      <p className="small" aria-hidden="true">{seconds} s. Usually under 10 seconds. The first question takes longer.</p>
    </div>
  );
}

export function App() {
  const [index, setIndex] = useState(0);
  const [picks, setPicks] = useState<{ [gap: string]: number }>({});
  const [own, setOwn] = useState(false);
  const [text, setText] = useState("");
  const [entries, setEntries] = useState<Entry[]>([]);
  const [rules, setRules] = useState<Source[]>([]);
  const [open, setOpen] = useState<Source | null>(null);
  const results = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const folder = FOLDERS[index];
  const busy = entries.some((e) => !e.answer && !e.plan && !e.problem);
  const inside = rules.filter((r) => folder.topics.includes(r.topic) && r.rule_id !== folder.without);
  const pick = (gap: number) => picks[`${folder.id}-${gap}`] ?? 0;
  const sentence = folder.sentence.map((p, i) => (typeof p === "string" ? p : p[pick(i)])).join(" ");
  const question = own ? text : sentence;

  useEffect(() => {
    loadRules().then(setRules, () => setRules([]));
  }, []);
  useEffect(() => {
    if (open) dialog.current?.showModal?.();
  }, [open]);

  // The answer must never arrive below the screen without the student noticing.
  function show() {
    setTimeout(() => {
      const top = results.current?.getBoundingClientRect().top ?? 0;
      if (top < 0 || top > window.innerHeight / 2) results.current?.scrollIntoView({ block: "start", behavior: "smooth" });
    });
  }

  async function send(message: string, how: "ask" | "plan" = "ask") {
    if (busy || !message.trim()) return;
    const id = Date.now();
    setEntries((all) => [{ id, question: message, folder: folder.id }, ...all]);
    show();
    let change: Partial<Entry>;
    try {
      change = how === "ask" ? { answer: await ask(message) } : { plan: await plan(message) };
    } catch (error) {
      change = { problem: (error as Error).message };
    }
    setEntries((all) => all.map((e) => (e.id === id ? { ...e, ...change } : e)));
    show();
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    send(question);
  }

  return (
    <>
      <Scene chosen={index} onChoose={setIndex} />
      <main className={`place ${folder.id}`} id="place" role="tabpanel" aria-labelledby={`tab-${folder.id}`}>
        <form onSubmit={submit} className="wrap">
          {own ? (
            <textarea aria-label="Your question" rows={2} maxLength={500} value={text} autoFocus placeholder="Ask in your own words"
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
              }} />
          ) : (
            <p className="builder" key={folder.id}>
              {folder.sentence.map((part, i) =>
                typeof part === "string" ? (
                  <span key={i}>{part} </span>
                ) : (
                  <span key={i} className="gap">
                    <span aria-hidden="true">{part[pick(i)]}</span>
                    <select aria-label={`Choice ${i + 1}: ${part[pick(i)]}`} value={pick(i)}
                      onChange={(e) => setPicks({ ...picks, [`${folder.id}-${i}`]: Number(e.target.value) })}>
                      {part.map((option, n) => (
                        <option key={option} value={n}>{option}</option>
                      ))}
                    </select>
                  </span>
                ),
              )}
            </p>
          )}
          <div className="row">
            <button className="ask" disabled={busy || !question.trim()}>{busy ? "Checking" : "Ask"}</button>
            <button type="button" className="link" onClick={() => setOwn(!own)}>
              {own ? "Finish a sentence instead" : "Write my own question"}
            </button>
          </div>
          <p className="small">
            {!own && "Tap the coloured words to change them. "}
            Questions go to an outside AI service, so leave out your name and ID.
          </p>
          {inside.length > 0 && (
            <details className="inside" key={`rules-${folder.id}`}>
              <summary>Read the {inside.length} {inside.length === 1 ? "rule" : "rules"} in this building</summary>
              <ul>
                {inside.map((rule) => (
                  <li key={rule.chunk_id}>
                    <button type="button" onClick={() => setOpen(rule)}>{rule.title}</button>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </form>
      </main>

      <div className="wrap">
        <div className="results" ref={results} aria-live="polite">
          {entries.map((entry) => (
            <div key={entry.id} className={`entry ${entry.folder}`}>
              <p className="question">{entry.question}</p>
              {entry.answer ? (
                <AnswerView answer={entry.answer} onClarify={busy ? undefined : (detail) => send(`${entry.question} ${detail}`)} />
              ) : entry.plan ? (
                <PlanView plan={entry.plan} />
              ) : entry.problem ? (
                <p className="sheet problem">{entry.problem}</p>
              ) : (
                <Waiting total={rules.length} />
              )}
            </div>
          ))}
        </div>
        {folder.id === "repeat" && <Simulator onAsk={(message) => send(message, "plan")} />}
        <footer className="small">Check important decisions with your academic advisor or the LAU office.</footer>
      </div>

      {open && (
        <dialog ref={dialog} className={folder.id} aria-label={open.title} onClose={() => setOpen(null)}
          onClick={(e) => e.target === dialog.current && dialog.current?.close()}>
          <div>
            <RulePage source={open} quotes={[]} />
            <button type="button" className="quiet" onClick={() => dialog.current?.close()}>Close</button>
          </div>
        </dialog>
      )}
    </>
  );
}
