import { useEffect, useState } from "react";
import { simulate } from "./api";
import { Ladder } from "./Ladder";
import type { Calculation } from "./types";

const GRADES = ["A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "F"];

export function Simulator({ onAsk }: { onAsk: (message: string) => void }) {
  const [form, setForm] = useState({ gpa: "2.40", credits: "45", course: "3", grade: "D" });
  const [result, setResult] = useState<Calculation | null>(null);
  const [problem, setProblem] = useState("");
  const [chosen, setChosen] = useState("A");
  const outcome = result?.outcomes.find((o) => o.grade === chosen);
  const set = (name: keyof typeof form) => (event: { target: { value: string } }) =>
    setForm({ ...form, [name]: event.target.value });

  useEffect(() => {
    let current = true; // ignore a slow reply if the numbers changed since
    const timer = setTimeout(async () => {
      try {
        if (!form.gpa || !form.credits || !form.course) throw new Error("Fill in every number.");
        const reply = await simulate({
          gpa: Number(form.gpa),
          credits: Number(form.credits),
          course_credits: Number(form.course),
          old_grade: form.grade,
        });
        if (current) (setResult(reply), setProblem(""));
      } catch (error) {
        if (current) (setResult(null), setProblem((error as Error).message));
      }
    }, 250);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [form]);

  const sentence =
    `My GPA is ${form.gpa} over ${form.credits} credits. I got a ${form.grade} in a ` +
    `${form.course}-credit course. Can I repeat it, and what could my GPA become?`;

  return (
    <section className="simulator" aria-labelledby="simulator-title">
      <div>
        <h1 id="simulator-title">GPA after a repeat</h1>
        <p className="lead">Before you repeat a course, see what each new grade would do to your GPA.</p>
        <p className="sentence">
          My GPA is{" "}
          <input aria-label="Current GPA" type="number" min="0" max="4" step="0.01" value={form.gpa} onChange={set("gpa")} />{" "}
          over{" "}
          <input aria-label="Total credits" type="number" min="1" max="250" value={form.credits} onChange={set("credits")} />{" "}
          credits. I got{" "}
          <select aria-label="Old grade" value={form.grade} onChange={set("grade")}>
            {GRADES.map((g) => (
              <option key={g}>{g}</option>
            ))}
          </select>{" "}
          in a course worth{" "}
          <input aria-label="Course credits" type="number" min="1" max="12" value={form.course} onChange={set("course")} />{" "}
          credits.
        </p>
        {result?.allowed && outcome && (
          <p className="outcome">
            With {/^[AF]/.test(chosen) ? "an" : "a"} {chosen}: <strong>{outcome.gpa.toFixed(2)}</strong>{" "}
            <span className={outcome.change < 0 ? "loss" : ""}>
              {outcome.change === 0 ? "no change" : `${outcome.change > 0 ? "+" : "−"}${Math.abs(outcome.change).toFixed(2)}`}
            </span>
          </p>
        )}
        <p className="small">
          Only the latest grade counts, so a lower grade brings your GPA down. This part is plain arithmetic, with no AI.
        </p>
        <button type="button" className="quiet" onClick={() => onAsk(sentence)}>
          Check the repeat rule for me too
        </button>
      </div>
      <div aria-live="polite">
        {problem && <p className="problem">{problem}</p>}
        {result && !result.allowed && <p className="problem">{result.text}</p>}
        {result?.allowed && <Ladder gpa={result.gpa} outcomes={result.outcomes} chosen={chosen} onChoose={setChosen} />}
      </div>
    </section>
  );
}
