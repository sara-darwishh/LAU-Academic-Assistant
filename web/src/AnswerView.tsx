import { RulePage } from "./RulePage";
import type { Answer } from "./types";

const TITLES: { [status in Answer["status"]]: string } = {
  answered: "Found in the rules",
  refused: "Not in these rules",
  blocked: "Could not be confirmed",
  error: "Not available right now",
};

const CHECKS: { [check: string]: string } = {
  evidence_id: "it cited a rule that was not found",
  quote: "its quote is not in the rule",
  facts: "it used a number or grade that is not in the rule",
  reversed: "it said the opposite of the rule",
  support: "the rule does not fully support it",
  relevance: "it did not answer the question",
  addresses: "it left part of the question open",
  verdict: "the yes or no could not be confirmed",
};

export function AnswerView({ answer, question }: { answer: Answer; question?: string }) {
  const failed = answer.failed_checks.map((c) => CHECKS[c] ?? c);
  return (
    <section className={`result ${answer.status}`}>
      <div className="answer">
        {question && <p className="small">{question}</p>}
        <h2>{TITLES[answer.status]}</h2>
        <p className="answer-text">{answer.answer}</p>
        {answer.reason && <p>{answer.reason}</p>}
        {failed.length > 0 && (
          <p className="small">A draft answer was rejected because {failed.join(", and ")}.</p>
        )}
        {answer.status === "answered" && (
          <p className="small">
            {answer.claims.length === 1 ? "One statement was" : `${answer.claims.length} statements were`} checked
            against the rule. The words that prove {answer.claims.length === 1 ? "it" : "them"} are marked.
          </p>
        )}
      </div>
      {answer.sources.length > 0 && (
        <div className="rules">
          {answer.sources.map((s) => (
            <RulePage key={s.chunk_id} source={s} />
          ))}
        </div>
      )}
    </section>
  );
}
