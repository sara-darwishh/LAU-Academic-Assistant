import type { Answer, Calculation, Plan, Record, Source } from "./types";

async function post<T>(path: string, body: unknown): Promise<T> {
  let reply: Response;
  try {
    reply = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The server is not running. Start it with: uvicorn api:app");
  }
  const data = await reply.json().catch(() => null);
  // A 503 with a status is a normal "temporarily unavailable" answer from the assistant.
  if (reply.ok || data?.status) return data as T;
  throw new Error(typeof data?.detail === "string" ? data.detail : "Check the values and try again.");
}

export async function rules(): Promise<Source[]> {
  const reply = await fetch("/rules");
  if (!reply.ok) throw new Error("The rules could not be loaded.");
  return reply.json();
}
export const ask = (question: string) => post<Answer>("/ask", { question });
export const plan = (question: string) => post<Plan>("/plan", { question });
export const simulate = (record: Record) => post<Calculation>("/simulate", record);
