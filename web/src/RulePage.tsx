import { highlight } from "./highlight";
import type { Source } from "./types";

/** The official rule, with the exact words that prove the answer marked in yellow. */
export function RulePage({ source }: { source: Source }) {
  const [, ...body] = source.text.split("\n"); // the first line is the heading, shown below
  return (
    <article className="rule">
      <h3>
        Rule {source.rule_id}: {source.title}
      </h3>
      <p className="rule-text">
        {highlight(body.join("\n").trim(), source.quotes).map((piece, i) =>
          piece.marked ? <mark key={i}>{piece.text}</mark> : <span key={i}>{piece.text}</span>,
        )}
      </p>
      <p className="small">
        LAU Academic Catalog {source.academic_year}.{" "}
        <a href={source.url} target="_blank" rel="noopener noreferrer">
          Read the official page
        </a>
      </p>
    </article>
  );
}
