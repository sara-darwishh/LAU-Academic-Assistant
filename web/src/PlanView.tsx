import { AnswerView } from "./AnswerView";
import { Ladder } from "./Ladder";
import type { Plan } from "./types";

const TOOLS: { [tool: string]: string } = {
  look_up_rules: "Looked up the rules",
  calculate_repeat: "Calculated the GPA",
  ask_student: "Noticed missing numbers",
};

export function PlanView({ plan }: { plan: Plan }) {
  return (
    <>
      {plan.message && (
        <section className={`result ${plan.status}`}>
          <div className="answer">
            <h2>{plan.status === "needs_info" ? "One more thing" : "No plan"}</h2>
            <p className="answer-text">{plan.message}</p>
          </div>
        </section>
      )}
      {plan.rules.map((rule, i) => (
        <AnswerView key={i} answer={rule} question={rule.question} />
      ))}
      {plan.calculations.map((c, i) => (
        <section key={i} className="result calculation">
          <div className="answer">
            <h2>Your GPA</h2>
            <p className="answer-text">{c.text}</p>
          </div>
          {c.allowed && <Ladder gpa={c.gpa} outcomes={c.outcomes} chosen={c.new_grade} />}
        </section>
      ))}
      {plan.steps.length > 0 && (
        <details className="steps">
          <summary>What the planner did</summary>
          <ol>
            {plan.steps.map((s, i) => (
              <li key={i}>
                {TOOLS[s.tool] ?? "Tried an unknown tool"}
                {s.ok ? "" : ", but a safety check stopped it"} ({s.seconds.toFixed(1)}s)
              </li>
            ))}
          </ol>
        </details>
      )}
    </>
  );
}
