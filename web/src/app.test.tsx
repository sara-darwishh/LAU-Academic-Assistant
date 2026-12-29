import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "./App";
import { highlight } from "./highlight";
import { TOPICS } from "./topics";

const RULE = "Rule I.1 – Repeats\n\nA WF in a course counts as a repeat.\nOnly the latest grade counts.";
const SOURCE = { chunk_id: "chunk_1", rule_id: "I.1", title: "Repeats", topic: "course_repetition", academic_year: "2026-2027",
  document: "LAU Academic Catalog", subsection: "I. Repeating Courses", wording: "official", last_verified: "2026-12-28",
  url: "https://example.org", quotes: ["A WF in a course counts as a repeat."], text: RULE };
const ANSWER = { status: "answered", answer: "Yes. A WF counts.", reason: "", note: "", verdict: "yes", about: "", failed_checks: [],
  claims: [{ text: "A WF counts.", evidence_id: "chunk_1", quote: SOURCE.quotes[0] }], sources: [SOURCE] };
const SIMULATION = { gpa: 2.4, credits: 45, course_credits: 3, old_grade: "D", allowed: true, new_grade: null,
  text: "", outcomes: [{ grade: "A", gpa: 2.6, change: 0.2 }, { grade: "F", gpa: 2.33, change: -0.07 }] };

Element.prototype.scrollIntoView = () => {}; // jsdom does not have it
window.scrollTo = () => {};

let replies: { [path: string]: { status?: number; body: unknown } };
beforeEach(() => {
  replies = { "/simulate": { body: SIMULATION }, "/ask": { body: ANSWER }, "/rules": { body: [SOURCE] } };
  vi.stubGlobal("fetch", vi.fn(async (path: string) =>
    new Response(JSON.stringify(replies[path].body), { status: replies[path].status ?? 200 })));
});
afterEach(cleanup);

function submit(question: string) {
  render(<App />);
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

test("the home page says what every section does", () => {
  render(<App />);
  for (const topic of TOPICS) expect(screen.getByText(topic.about)).toBeTruthy();
  expect(within(screen.getByRole("navigation")).getByRole("button", { name: "Home" }).getAttribute("aria-current")).toBe("page");
});

test("while waiting, the student sees no technical details", async () => {
  submit("Does a WF count?");
  expect(screen.getByText("Finding your answer")).toBeTruthy();
  expect(screen.queryByText(/Searching|rules, writing/)).toBeNull();
  await screen.findByText("A WF counts.");
  expect(screen.queryByText("Finding your answer")).toBeNull();
});

test("a blocked answer gives the reason in plain words, without naming the checks", async () => {
  replies["/ask"].body = { ...ANSWER, status: "blocked", verdict: "", answer: "I could not confirm.", claims: [],
    reason: "Not what you asked.", failed_checks: ["relevance"] };
  submit("Scholarship?");
  expect(await screen.findByText("Not what you asked.")).toBeTruthy();
  expect(screen.queryByText(/draft|rejected|relevance/)).toBeNull();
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

test("a common question is asked with one click", async () => {
  render(<App />);
  fireEvent.click(within(screen.getByRole("navigation")).getByRole("button", { name: "Repeat a course" }));
  fireEvent.click(screen.getByRole("button", { name: TOPICS[0].questions[0] }));
  expect(await screen.findByText("A WF counts.")).toBeTruthy();
  const call = vi.mocked(fetch).mock.calls.find(([path]) => path === "/ask")!;
  expect(JSON.parse(String(call[1]?.body)).question).toBe(TOPICS[0].questions[0]);
});

test("each subject shows its own rules, and the GPA tool has its own place", async () => {
  render(<App />);
  const menu = within(screen.getByRole("navigation"));
  fireEvent.click(menu.getByRole("button", { name: "Repeat a course" }));
  expect(await screen.findByText("Read the rule")).toBeTruthy();
  fireEvent.click(menu.getByRole("button", { name: "Scholarships" }));
  expect(screen.queryByText(/^Read the/)).toBeNull();
  expect(screen.queryByLabelText("Current GPA")).toBeNull();
  fireEvent.click(menu.getByRole("button", { name: "GPA after a repeat" }));
  expect(screen.getByLabelText("Current GPA")).toBeTruthy();
});

test("only the latest answer is on the page, and older ones are in the history", async () => {
  submit("First question?");
  await screen.findByText("A WF counts.");
  expect(screen.queryByLabelText("Your question")).toBeNull(); // the question box is only on the home page
  fireEvent.click(screen.getByRole("button", { name: "Ask a new question" }));
  fireEvent.change(screen.getByLabelText("Your question"), { target: { value: "Second question?" } });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
  await waitFor(() => screen.getByRole("heading", { name: "Second question?" }));
  await screen.findByText("A WF counts.");
  expect(screen.queryByText("First question?")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "History (2)" }));
  fireEvent.click(screen.getByText("First question?"));
  expect(screen.getByRole("heading", { name: "First question?" })).toBeTruthy();
  expect(screen.queryByText("Second question?")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "History (2)" }));
  fireEvent.click(screen.getByText("Clear history"));
  expect(screen.getByRole("button", { name: "History" })).toBeTruthy();
  expect(screen.queryByText("First question?")).toBeNull();
});

test("no answer still gives the general rule and LAU's own page", async () => {
  const link = { title: "Tuition and fees", url: "https://www.lau.edu.lb/fees/", about: "Tuition for every program." };
  replies["/ask"].body = { ...ANSWER, status: "refused", verdict: "", answer: "I couldn't find it.", claims: [], sources: [],
    help: { message: "LAU has an official page.", rules: [SOURCE], links: [link] } };
  submit("Tuition?");
  expect((await screen.findByRole("link", { name: "Tuition and fees" })).getAttribute("href")).toBe(link.url);
  expect(screen.getByText("LAU has an official page.")).toBeTruthy();
  expect(screen.getByText("Repeats", { selector: "summary" })).toBeTruthy();
  expect(document.querySelector("mark")).toBeNull(); // nothing was proved, so nothing is marked
});

test("a change of major can go to any school, or be written by the student", async () => {
  replies["/ask"].body = { ...ANSWER, status: "clarify", verdict: "", about: "which_major", answer: "Which major?", claims: [], sources: [] };
  submit("What do I need to change major?");
  expect(await screen.findByRole("button", { name: "To business" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "To nursing or pharmacy" })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: /let me write it/ }));
  expect((screen.getByLabelText("Your question") as HTMLTextAreaElement).value).toBe("What do I need to change major? ");
});

test("an answer shows no technical details", async () => {
  replies["/ask"].body = { ...ANSWER, corrected: true };
  submit("Rules?");
  await screen.findByText("A WF counts.");
  expect(screen.queryByText(/checked\?|draft|AI call|corrected/)).toBeNull();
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
  fireEvent.click(within(screen.getByRole("navigation")).getByRole("button", { name: "GPA after a repeat" }));
  expect((await screen.findAllByText("2.60")).length).toBe(2); // the row and the big number
  fireEvent.click(screen.getByRole("button", { name: "Check the repeat rule for me too" }));
  await waitFor(() => screen.getByText("I also need your GPA."));
  const calls = vi.mocked(fetch).mock.calls.filter(([path]) => path === "/plan");
  expect(String(calls[0][1]?.body)).toContain("My GPA is 2.40 over 45 credits. I got a D in a 3-credit course.");
});
