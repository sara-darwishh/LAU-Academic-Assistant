import { useLayoutEffect, useRef, useState } from "react";
import { HelpView } from "./HelpView";
import { RulePage } from "./RulePage";
import { CHOICES } from "./topics";
import type { Answer } from "./types";

const TITLES: { [status in Answer["status"]]: string } = {
  answered: "Found in the rules",
  refused: "This is not in the rules I have",
  clarify: "I need one more detail",
  blocked: "Could not be confirmed",
  error: "Not available right now",
};

/** "Yes, you can." -> "You can.", because the page already shows a big Yes. */
function withoutVerdict(text: string) {
  const rest = text.replace(/^(yes|no)\s*[,.:;!]\s*/i, "");
  return rest ? rest[0].toUpperCase() + rest.slice(1) : text;
}

export function AnswerView({ answer, question, onClarify, onEdit }: {
  answer: Answer;
  question?: string;
  onClarify?: (sentence: string) => void;
  onEdit?: () => void;
}) {
  const [active, setActive] = useState(0);
  const [line, setLine] = useState("");
  const sheet = useRef<HTMLElement>(null);
  const claim = answer.claims[active];
  const choices = onClarify ? (CHOICES[answer.about] ?? []) : [];

  // Draw a line from the chosen statement to the words that prove it.
  useLayoutEffect(() => {
    const box = sheet.current;
    if (!box || !claim) return;
    const draw = () => {
      const from = box.querySelector(".claim[aria-pressed=true]")?.getBoundingClientRect();
      const to = box.querySelector("mark")?.getBoundingClientRect();
      const origin = box.getBoundingClientRect();
      if (!from || !to || to.left < from.right) return setLine(""); // one column: no room for a line
      const [x1, y1] = [from.right - origin.left, from.top + Math.min(from.height / 2, 24) - origin.top];
      const [x2, y2] = [to.left - origin.left - 3, to.top + 13 - origin.top];
      const bend = (x2 - x1) / 2;
      setLine(`M${x1} ${y1} C${x1 + bend} ${y1} ${x2 - bend} ${y2} ${x2} ${y2}`);
    };
    draw();
    document.fonts?.ready.then(draw);
    window.addEventListener("resize", draw);
    return () => window.removeEventListener("resize", draw);
  }, [active, answer]);

  return (
    <section ref={sheet} className={`sheet ${answer.status}`}>
      {line && (
        <svg className="thread" aria-hidden="true">
          <path key={line} d={line} pathLength={1} />
        </svg>
      )}
      <div className="answer">
        {question && <p className="asked">{question}</p>}
        <h2>{TITLES[answer.status]}</h2>
        {answer.status !== "answered" && !(answer.status === "refused" && answer.help) && <p className="answer-text">
          {choices.length > 0 ? answer.answer.replace(" Please ask again with this detail.", "") : answer.answer}
        </p>}
        {(answer.verdict === "yes" || answer.verdict === "no") && (
          <p className="verdict">{answer.verdict === "yes" ? "Yes" : "No"}</p>
        )}
        {answer.claims.length > 0 && (
          <div className="claims">
            {answer.claims.map((c, i) => (
              <button key={i} type="button" className="claim" aria-pressed={i === active} onClick={() => setActive(i)}
                onMouseEnter={() => setActive(i)} onFocus={() => setActive(i)}>
                {i === 0 && answer.verdict !== "info" ? withoutVerdict(c.text) : c.text}
              </button>
            ))}
          </div>
        )}
        {answer.claims.length > 1 && <p className="small">Point at a statement to see the words that prove it.</p>}
        {choices.length > 0 && (
          <div className="choices">
            {choices.map((c) => (
              <button key={c.label} type="button" onClick={() => onClarify!(c.sentence)}>
                {c.label}
              </button>
            ))}
            {onEdit && <button type="button" className="other" onClick={onEdit}>Something else, let me write it</button>}
          </div>
        )}
        {answer.reason && <p>{answer.reason}</p>}
        {answer.help && <HelpView help={answer.help} />}
        {answer.note && <p className="small">{answer.note}</p>}
      </div>
      {answer.sources.length > 0 && (
        <div className="rules">
          {answer.sources.map((s) => (
            <RulePage key={s.chunk_id} source={s}
              quotes={claim ? (claim.evidence_id === s.chunk_id ? [claim.quote] : []) : s.quotes} />
          ))}
        </div>
      )}
    </section>
  );
}
