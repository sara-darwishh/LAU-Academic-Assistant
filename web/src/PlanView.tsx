import { AnswerView } from "./AnswerView";
import { Ladder } from "./Ladder";
import type { Plan } from "./types";

export function PlanView({ plan }: { plan: Plan }) {
  return (
    <>
      {plan.message && (
        <section className={`sheet ${plan.status}`}>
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
        <section key={i} className="sheet calculation">
          <div className="answer">
            <h2>Your GPA</h2>
            <p className="answer-text">{c.text}</p>
          </div>
          {c.allowed && <Ladder gpa={c.gpa} outcomes={c.outcomes} chosen={c.new_grade} />}
        </section>
      ))}
    </>
  );
}
