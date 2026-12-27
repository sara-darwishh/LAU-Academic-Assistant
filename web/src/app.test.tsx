import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "./App";
import { highlight } from "./highlight";

const RULE = "Rule I.1 – Repeats\n\nA WF in a course counts as a repeat.\nOnly the latest grade counts.";
const SOURCE = { chunk_id: "chunk_1", rule_id: "I.1", title: "Repeats", academic_year: "2026-2027",
  url: "https://example.org", quotes: ["A WF in a course counts as a repeat."], text: RULE };
const ANSWER = { status: "answered", answer: "Yes. A WF counts.", reason: "", failed_checks: [],
  claims: [{ text: "A WF counts.", evidence_id: "chunk_1", quote: SOURCE.quotes[0] }], sources: [SOURCE] };
const SIMULATION = { gpa: 2.4, credits: 45, course_credits: 3, old_grade: "D", allowed: true, new_grade: null,
  text: "", outcomes: [{ grade: "A", gpa: 2.6, change: 0.2 }, { grade: "F", gpa: 2.33, change: -0.07 }] };

Element.prototype.scrollIntoView = () => {}; // jsdom does not have it

let replies: { [path: string]: { status?: number; body: unknown } };
beforeEach(() => {
  replies = { "/simulate": { body: SIMULATION }, "/ask": { body: ANSWER } };
  vi.stubGlobal("fetch", vi.fn(async (path: string) =>
    new Response(JSON.stringify(replies[path].body), { status: replies[path].status ?? 200 })));
});
afterEach(cleanup);

function submit(question: string) {
  render(<App />);
  fireEvent.change(screen.getByLabelText("Your question"), { target: { value: question } });
  fireEvent.click(screen.getByRole("button", { name: /^(Ask|Plan)$/ }));
}

test("highlight marks the quote even with other spaces, dashes and capitals", () => {
  const pieces = highlight("Not above B-, or an\nIncomplete. Next.", ["above B−, or  AN Incomplete"]);
  expect(pieces.filter((p) => p.marked).map((p) => p.text)).toEqual(["above B-, or an\nIncomplete"]);
  expect(pieces.map((p) => p.text).join("")).toBe("Not above B-, or an\nIncomplete. Next.");
});

test("highlight handles overlapping, missing and strange quotes without losing text", () => {
  const text = "one two three (four) five";
  for (const quotes of [["one two", "two three"], ["(four)"], ["absent"], [""], ["one two three", "two"]])
    expect(highlight(text, quotes).map((p) => p.text).join("")).toBe(text);
});

test("shows the answer and marks the proof in the rule", async () => {
  submit("Does a WF count?");
  expect(await screen.findByText("Yes. A WF counts.")).toBeTruthy();
  expect(document.querySelector("mark")?.textContent).toBe("A WF in a course counts as a repeat.");
});

test("explains a blocked answer", async () => {
  replies["/ask"].body = { ...ANSWER, status: "blocked", answer: "I could not confirm.", claims: [],
    reason: "Not what you asked.", failed_checks: ["relevance"] };
  submit("Scholarship?");
  expect(await screen.findByText(/it did not answer the question/)).toBeTruthy();
});

test("model text is never run as HTML", async () => {
  replies["/ask"].body = { ...ANSWER, answer: "<img src=x onerror=alert(1)>" };
  submit("Hello?");
  expect(await screen.findByText("<img src=x onerror=alert(1)>")).toBeTruthy();
  expect(document.querySelector("img")).toBeNull();
});

test("shows the server's message when setup is missing", async () => {
  replies["/ask"] = { status: 503, body: { detail: "The assistant is not set up yet." } };
  submit("Hello?");
  expect(await screen.findByText("The assistant is not set up yet.")).toBeTruthy();
});

test("simulator loads by itself and sends its numbers to the planner", async () => {
  replies["/plan"] = { body: { status: "needs_info", message: "I also need your GPA.", rules: [], calculations: [], steps: [] } };
  render(<App />);
  expect(await screen.findByText("2.60")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Ask the planner about this" }));
  await waitFor(() => screen.getByText("I also need your GPA."));
  const calls = vi.mocked(fetch).mock.calls.filter(([path]) => path === "/plan");
  expect(String(calls[0][1]?.body)).toContain("My GPA is 2.40 over 45 credits. I got a D in a 3-credit course.");
});
