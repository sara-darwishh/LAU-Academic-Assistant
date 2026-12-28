import { highlight } from "./highlight";
import type { Source } from "./types";

/** One rule, with the words that prove the answer marked in yellow. Rules I.1 to I.5 are the
 *  catalog's own text. The others are condensed by this project, and the page says so. */
export function RulePage({ source, quotes = source.quotes }: { source: Source; quotes?: string[] }) {
  const [, ...body] = source.text.split("\n"); // the first line is the heading, shown below
  const condensed = source.wording === "condensed";
  return (
    <article className="rule">
      <h3>{condensed ? source.title : `Rule ${source.rule_id}: ${source.title}`}</h3>
      <p className="rule-text">
        {highlight(body.join("\n").trim(), quotes).map((piece, i) =>
          piece.marked ? (
            // Do not colour the empty line between two paragraphs.
            piece.text.split(/(\n\s*)/).map((part, j) => (part.trim() ? <mark key={`${i}-${j}`}>{part}</mark> : part))
          ) : (
            <span key={i}>{piece.text}</span>
          ),
        )}
      </p>
      <p className="small">
        {condensed && "Shortened by this project from the official page, so it is not LAU's exact wording. "}
        {source.document}, {source.subsection}
        {/\d{4}/.test(source.academic_year) && ` (${source.academic_year})`}.
        {source.last_verified && ` Last checked ${source.last_verified}.`}{" "}
        <a href={source.url} target="_blank" rel="noopener noreferrer">
          Read the official page
        </a>
      </p>
    </article>
  );
}
