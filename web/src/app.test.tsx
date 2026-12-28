import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "./App";
import { highlight } from "./highlight";

const RULE = "Rule I.1 – Repeats\n\nA WF in a course counts as a repeat.\nOnly the latest grade counts.";
const SOURCE = { chunk_id: "chunk_1", rule_id: "I.1", title: "Repeats", topic: "course_repetition", academic_year: "2026-2027",
  document: "LAU Academic Catalog", subsection: "I. Repeating Courses", wording: "official", last_verified: "2026-12-28",
  url: "https://example.org", quotes: ["A WF in a course counts as a repeat."], text: RULE };
const ANSWER = { status: "answered", answer: "Yes. A WF counts.", reason: "", note: "", verdict: "yes", about: "", failed_checks: [],
  claims: [{ text: "A WF counts.", evidence_id: "chunk_1", quote: SOURCE.quotes[0] }], sources: [SOURCE] };
const SIMULATION = { gpa: 2.4, credits: 45, course_credits: 3, old_grade: "D", allowed: true, new_grade: null,
  text: "", outcomes: [{ grade: "A", gpa: 2.6, change: 0.2 }, { grade: "F", gpa: 2.33, change: -0.07 }] };

Element.prototype.scrollIntoView = () => {}; // jsdom does not have it

let replies: { [path: string]: { status?: number; body: unknown } };
beforeEach(() => {
  replies = { "/simulate": { body: SIMULATION }, "/ask": { body: ANSWER }, "/rules": { body: [SOURCE] } };
  vi.stubGlobal("fetch", vi.fn(async (path: string) =>
    new Response(JSON.stringify(replies[path].body), { status: replies[path].status ?? 200 })));
});
afterEach(cleanup);

function submit(question: string) {
  render(<App />);
  fireEvent.click(screen.getByRole("button", { name: "Write my own question" }));
  fireEvent.change(screen.getByLabelText("Your question"), { target: { value: question } });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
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
  expect(await screen.findByText("A WF counts.")).toBeTruthy();
  expect(screen.getByText("Yes")).toBeTruthy();
  expect(document.querySelector("mark")?.textContent).toBe("A WF in a course counts as a repeat.");
});

test("explains a blocked answer", async () => {
  replies["/ask"].body = { ...ANSWER, status: "blocked", verdict: "", answer: "I could not confirm.", claims: [],
    reason: "Not what you asked.", failed_checks: ["relevance"] };
  submit("Scholarship?");
  expect(await screen.findByText(/it did not answer the question/)).toBeTruthy();
});

test("a condensed source says that it is not LAU's exact wording", async () => {
  replies["/ask"].body = { ...ANSWER, note: "Dates can change.",
    sources: [{ ...SOURCE, title: "SAT Scholarship", rule_id: "S.5", wording: "condensed", academic_year: "Not stated on the page" }] };
  submit("SAT?");
  expect(await screen.findByText(/not LAU's exact wording/)).toBeTruthy();
  expect(screen.getByText("Dates can change.")).toBeTruthy();
  expect(screen.queryByText(/Rule S\.5/)).toBeNull(); // our own label, not a rule number from LAU
  expect(screen.queryByText(/Not stated/)).toBeNull();
});

test("asks for the missing detail", async () => {
  replies["/ask"].body = { ...ANSWER, status: "clarify", verdict: "", about: "where", answer: "In Lebanon or outside?", claims: [], sources: [] };
  submit("Can I take a course elsewhere?");
  expect(await screen.findByText("I need one more detail")).toBeTruthy();
  replies["/ask"].body = ANSWER;
  fireEvent.click(screen.getByRole("button", { name: "Outside Lebanon" }));
  expect(await screen.findByText("A WF counts.")).toBeTruthy();
  const calls = vi.mocked(fetch).mock.calls.filter(([path]) => path === "/ask");
  expect(JSON.parse(String(calls[1][1]?.body)).question).toBe(
    "Can I take a course elsewhere? The other university is outside Lebanon.");
});

test("pointing at a statement marks its own proof", async () => {
  const second = { text: "The latest grade counts.", evidence_id: "chunk_1", quote: "Only the latest grade counts." };
  replies["/ask"].body = { ...ANSWER, claims: [...ANSWER.claims, second], sources: [{ ...SOURCE, quotes: [...SOURCE.quotes, second.quote] }] };
  submit("Rules?");
  const statement = await screen.findByRole("button", { name: second.text });
  expect(document.querySelector("mark")?.textContent).toBe(SOURCE.quotes[0]);
  fireEvent.click(statement);
  expect([...document.querySelectorAll("mark")].map((m) => m.textContent)).toEqual([second.quote]);
});

test("a finished sentence becomes the question", async () => {
  render(<App />);
  fireEvent.change(screen.getByLabelText(/^Choice 2/), { target: { value: "7" } });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
  expect(await screen.findByText("A WF counts.")).toBeTruthy();
  const call = vi.mocked(fetch).mock.calls.find(([path]) => path === "/ask")!;
  expect(JSON.parse(String(call[1]?.body)).question).toBe("I got an F in an LAU course. Can I repeat it?");
});

test("each building shows its own rules, and the GPA tools stay with repeats", async () => {
  render(<App />);
  expect(await screen.findByText("Read the 1 rule in this building")).toBeTruthy();
  fireEvent.click(screen.getByRole("tab", { name: "Scholarships" }));
  expect(screen.queryByText(/rules in this building/)).toBeNull();
  expect(screen.queryByText("What would it do to my GPA?")).toBeNull();
  expect(screen.getByLabelText(/Which scholarships can I get/)).toBeTruthy();
});

test("says when the first draft had to be corrected", async () => {
  replies["/ask"].body = { ...ANSWER, corrected: true };
  submit("Rules?");
  expect(await screen.findByText(/corrected once, and passed every check again/)).toBeTruthy();
});

test("model text is never run as HTML", async () => {
  replies["/ask"].body = { ...ANSWER, claims: [{ ...ANSWER.claims[0], text: "<img src=x onerror=alert(1)>" }] };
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
  expect((await screen.findAllByText("2.60")).length).toBe(2); // the row and the big number
  fireEvent.click(screen.getByRole("button", { name: "Ask the planner about this" }));
  await waitFor(() => screen.getByText("I also need your GPA."));
  const calls = vi.mocked(fetch).mock.calls.filter(([path]) => path === "/plan");
  expect(String(calls[0][1]?.body)).toContain("My GPA is 2.40 over 45 credits. I got a D in a 3-credit course.");
});
