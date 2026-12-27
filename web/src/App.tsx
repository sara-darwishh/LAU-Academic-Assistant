import { useRef, useState, type FormEvent } from "react";
import { ask, plan } from "./api";
import { AnswerView } from "./AnswerView";
import { PlanView } from "./PlanView";
import { Simulator } from "./Simulator";
import type { Answer, Plan } from "./types";

type Mode = "ask" | "plan";
type Result = { mode: "ask"; data: Answer } | { mode: "plan"; data: Plan };

const EXAMPLES: { [mode in Mode]: string[] } = {
  ask: ["Can I repeat a course if I got a B?", "Does a WF count as a repeat?", "Can I register for 21 credits?"],
  plan: [
    "My GPA is 2.4 over 45 credits. Can I repeat a 3-credit course I got a D in, and what if I get a B?",
    "I got an F in a 4-credit course. How much would my GPA go up?",
  ],
};

export function App() {
  const [mode, setMode] = useState<Mode>("ask");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const top = useRef<HTMLElement>(null);

  async function send(how: Mode, message: string) {
    if (busy || !message.trim()) return;
    setMode(how);
    setText(message);
    setBusy(true);
    setProblem("");
    setResult(null);
    try {
      setResult(
        how === "ask" ? { mode: how, data: await ask(message) } : { mode: how, data: await plan(message) },
      );
    } catch (error) {
      setProblem((error as Error).message);
    }
    setBusy(false);
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    send(mode, text);
  }

  return (
    <>
      <header ref={top}>
        <div className="wrap">
          <h1>Can I repeat this course?</h1>
          <p>
            Answers from LAU's 2026–2027 undergraduate rules on repeating courses, with the exact words marked.
            Unofficial student project, not run by LAU.
          </p>
          <form onSubmit={submit}>
            <fieldset>
              <legend className="hidden">What do you need?</legend>
              {(["ask", "plan"] as Mode[]).map((m) => (
                <label key={m} className={mode === m ? "on" : ""}>
                  <input type="radio" name="mode" checked={mode === m} onChange={() => setMode(m)} />
                  {m === "ask" ? "Ask about a rule" : "Plan a repeat with your GPA"}
                </label>
              ))}
            </fieldset>
            <label className="hidden" htmlFor="question">
              Your question
            </label>
            <textarea
              id="question"
              rows={3}
              maxLength={500}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder={mode === "ask" ? "Which grade counts after I repeat a course?" : EXAMPLES.plan[0]}
            />
            <div className="row">
              <button disabled={busy || !text.trim()}>{busy ? "Checking the rules" : mode === "ask" ? "Ask" : "Plan"}</button>
              <p className="small">
                Questions go to an outside AI service. Leave out your name, ID and other personal details.
              </p>
            </div>
          </form>
          <ul className="examples" aria-label="Examples">
            {EXAMPLES[mode].map((example) => (
              <li key={example}>
                <button type="button" onClick={() => send(mode, example)} disabled={busy}>
                  {example}
                </button>
              </li>
            ))}
          </ul>
        </div>
      </header>
      <main className="wrap">
        <div aria-live="polite">
          {problem && <p className="problem">{problem}</p>}
          {result?.mode === "ask" && <AnswerView answer={result.data} />}
          {result?.mode === "plan" && <PlanView plan={result.data} />}
        </div>
        <Simulator
          onAsk={(message) => {
            top.current?.scrollIntoView();
            send("plan", message);
          }}
        />
        <footer className="small">Check important decisions with your academic advisor.</footer>
      </main>
    </>
  );
}
