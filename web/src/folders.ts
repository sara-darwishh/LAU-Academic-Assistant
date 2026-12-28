// The five buildings on the campus. Each one holds the rules of one or more topics from
// config.py, and a sentence that the student finishes by choosing words. No typing needed.
export type Part = string | string[]; // plain words, or the choices for one gap

export interface Folder {
  id: string;
  tab: string;
  topics: string[];
  without?: string; // a rule of these topics that belongs to another building
  sentence: Part[];
}

export const FOLDERS: Folder[] = [
  {
    id: "repeat",
    tab: "Repeat a course",
    topics: ["course_repetition"],
    sentence: [
      "I got",
      ["a B", "an A", "a B+", "a B-", "a C+", "a C", "a D", "an F", "a WF", "an Incomplete"],
      "in an LAU course.",
      ["Can I repeat it?", "Which grade counts if I repeat it?", "How many times can I repeat it?"],
    ],
  },
  {
    id: "major",
    tab: "Change major",
    topics: ["change_of_major"],
    sentence: [
      "I am in my",
      ["second year", "first semester", "first year", "third year"],
      "and my major is",
      ["not in engineering.", "in engineering."],
      ["Can I change my major?", "What do I need to move to another engineering major?", "Can my request be rejected?",
        "Can I leave old grades out of my GPA after I change?"],
    ],
  },
  {
    id: "transfer",
    tab: "Transfer credits",
    topics: ["transfer_credits", "courses_elsewhere"],
    sentence: [
      "I am",
      ["already an LAU student,", "moving to LAU,"],
      "and the other university is",
      ["in Lebanon.", "outside Lebanon."],
      ["Can a course from there count at LAU?", "What grade does a course need to transfer?",
        "Do transferred courses affect my GPA?", "Which documents do I need?"],
    ],
  },
  {
    id: "scholarships",
    tab: "Scholarships",
    topics: ["scholarships", "external_scholarships", "deadlines"],
    without: "A.2",
    sentence: [
      "I am",
      ["already studying at LAU.", "a newly admitted student.", "in my last year of high school."],
      ["Which scholarships can I get?", "Which scholarships come from outside LAU?", "What SAT score do I need for a scholarship?",
        "How do I apply for the Merit Scholarship?"],
    ],
  },
  {
    id: "aid",
    tab: "Financial aid",
    topics: ["financial_aid", "deadlines"],
    without: "A.1",
    sentence: [
      "I am",
      ["already studying at LAU", "a new student"],
      "and I need help paying.",
      ["How do I apply for financial aid?", "Which documents do I need?", "What must I do to keep my financial aid?",
        "Can I get an educational loan?"],
    ],
  },
];

// When the assistant asks for a missing detail, these buttons answer it in one click.
// The sentence is added to the student's own question, which is then asked again.
export const CHOICES: { [about: string]: { label: string; sentence: string }[] } = {
  who: [
    { label: "I'm transferring to LAU", sentence: "I am transferring to LAU from another university." },
    { label: "I'm already at LAU", sentence: "I am already an LAU student and want to take a course elsewhere." },
  ],
  where: [
    { label: "In Lebanon", sentence: "The other university is in Lebanon." },
    { label: "Outside Lebanon", sentence: "The other university is outside Lebanon." },
  ],
  which_aid: ["Merit Scholarship", "SAT Scholarship", "Entrance Scholarship", "Honor Scholarship", "Athletic Scholarship",
    "need-based financial aid"].map((name) => ({
    label: name[0].toUpperCase() + name.slice(1),
    sentence: `I mean the ${name}.`,
  })),
  which_major: [
    { label: "Into engineering", sentence: "I am not in engineering and want to move to an engineering major." },
    { label: "Between engineering majors", sentence: "I am in engineering and want another engineering major." },
  ],
};
