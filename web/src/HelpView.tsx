import { RulePage } from "./RulePage";
import type { Help } from "./types";

/** Shown when there is no answer: general rules that we do have, and LAU's own pages. */
export function HelpView({ help }: { help: Help }) {
  return (
    <div className="help">
      <p className="answer-text">{help.message}</p>
      {help.rules.map((rule) => (
        <details key={rule.chunk_id} className="help-rule">
          <summary>{rule.title}</summary>
          <RulePage source={rule} quotes={[]} />
        </details>
      ))}
      <h3>Look here on LAU's website</h3>
      <ul className="links">
        {help.links.map((link) => (
          <li key={link.url}>
            <a href={link.url} target="_blank" rel="noopener noreferrer">{link.title}</a>
            <span>{link.about}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
