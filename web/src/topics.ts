// The subjects in the side menu. Each one holds the rules of one or more topics from config.py.
export interface Topic {
  id: string;
  name: string;
  about: string;
  topics: string[];
  without?: string; // a rule of these topics that belongs to another subject
  questions: string[];
}

export const TOPICS: Topic[] = [
  {
    id: "repeat",
    name: "Repeat a course",
    about: "Which courses you can repeat, how often, and which grade counts.",
    topics: ["course_repetition"],
    questions: [
      "I got a C in an LAU course. Can I repeat it?",
      "Which grade counts in my GPA if I repeat a course?",
      "How many times can I repeat a course?",
    ],
  },
  {
    id: "major",
    name: "Change your major",
    about: "Asking for a new major, and leaving old grades out of your GPA.",
    topics: ["change_of_major"],
    questions: [
      "Can I change my major during my second year?",
      "What do I need to move from biology into computer engineering?",
      "How many old grades can I remove from my GPA after I change major?",
    ],
  },
  {
    id: "transfer",
    name: "Transfer credits",
    about: "Courses from another university, before or during your time at LAU.",
    topics: ["transfer_credits", "courses_elsewhere"],
    questions: [
      "Do transferred courses count in my LAU GPA?",
      "I am an LAU student. Can I take a course at another university in Lebanon?",
      "I am transferring to LAU. How many credits must I still complete at LAU?",
    ],
  },
  {
    id: "scholarships",
    name: "Scholarships",
    about: "What exists, who can get it, and how to apply.",
    topics: ["scholarships", "external_scholarships", "deadlines"],
    without: "A.2",
    questions: [
      "Which scholarships can an LAU undergraduate get?",
      "What SAT score do I need for the SAT Scholarship?",
      "How do I apply for the Merit Scholarship?",
    ],
  },
  {
    id: "aid",
    name: "Financial aid",
    about: "Need-based aid, the documents it needs, and how to keep it.",
    topics: ["financial_aid", "deadlines"],
    without: "A.1",
    questions: [
      "How can I apply for need-based financial aid?",
      "What family documents do I need for the financial aid application?",
      "What GPA do I need to keep my need-based financial aid?",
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
    { label: "To business", sentence: "I want to change my major to business." },
    { label: "To engineering, from another school", sentence: "I am not in engineering and want to move to an engineering major." },
    { label: "From one engineering major to another", sentence: "I am in engineering and want another engineering major." },
    { label: "To arts or sciences", sentence: "I want to change my major to one in the School of Arts and Sciences." },
    { label: "To architecture or design", sentence: "I want to change my major to one in the School of Architecture and Design." },
    { label: "To nursing or pharmacy", sentence: "I want to change my major to nursing or pharmacy." },
  ],
};
