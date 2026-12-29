// The shapes that api.py sends. If the server changes, TypeScript shows what to fix here.
export type Status = "answered" | "refused" | "clarify" | "blocked" | "error";

export interface Claim {
  text: string;
  evidence_id: string;
  quote: string;
}

export interface Source {
  chunk_id: string;
  rule_id: string;
  title: string;
  topic: string;
  academic_year: string;
  document: string;
  subsection: string;
  wording: string;
  last_verified: string;
  url: string;
  quotes: string[];
  text: string;
}

export interface Help {
  message: string;
  rules: Source[];
  links: { title: string; url: string; about: string }[];
}

export interface Answer {
  status: Status;
  answer: string;
  reason: string;
  note: string;
  verdict: "yes" | "no" | "info" | "";
  about: string;
  corrected?: boolean;
  help?: Help | null;
  failed_checks: string[];
  claims: Claim[];
  sources: Source[];
}

export interface Outcome {
  grade: string;
  gpa: number;
  change: number;
}

export interface Record {
  gpa: number;
  credits: number;
  course_credits: number;
  old_grade: string;
}

export interface Calculation extends Record {
  allowed: boolean;
  new_grade: string | null;
  text: string;
  outcomes: Outcome[];
}

export interface Plan {
  status: "planned" | "needs_info" | "refused" | "error";
  message: string;
  rules: (Answer & { question: string })[];
  calculations: Calculation[];
  steps: { tool: string; ok: boolean; seconds: number }[];
}
