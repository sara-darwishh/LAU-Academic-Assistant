export interface Piece {
  text: string;
  marked: boolean;
}

/** Quotes can differ from the rule in spaces, dashes and capitals. Build a pattern that ignores that. */
function toPattern(quote: string): string {
  return quote
    .trim()
    .replace(/^["“”]+|["“”]+$/g, "")
    .split(/\s+/)
    .map((word) =>
      word
        .replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
        .replace(/[-–—−]/g, "[-–—−]")
        .replace(/['’‘]/g, "['’‘]"),
    )
    .join("\\s+");
}

/** Cut a rule into marked and unmarked pieces. Overlapping quotes become one mark. */
export function highlight(text: string, quotes: string[]): Piece[] {
  const ranges: [number, number][] = [];
  for (const quote of quotes) {
    if (!quote.trim()) continue;
    const match = new RegExp(toPattern(quote), "i").exec(text);
    if (match) ranges.push([match.index, match.index + match[0].length]);
  }
  ranges.sort((a, b) => a[0] - b[0]);

  const pieces: Piece[] = [];
  let position = 0;
  for (const [start, end] of ranges) {
    if (end <= position) continue;
    if (start > position) pieces.push({ text: text.slice(position, start), marked: false });
    pieces.push({ text: text.slice(Math.max(start, position), end), marked: true });
    position = end;
  }
  if (position < text.length) pieces.push({ text: text.slice(position), marked: false });
  return pieces;
}
