import type { Outcome } from "./types";

/** One row per possible new grade. Bars start at today's GPA, so a loss is as visible as a gain. */
export function Ladder({ gpa, outcomes, chosen }: { gpa: number; outcomes: Outcome[]; chosen?: string | null }) {
  const widest = Math.max(...outcomes.map((o) => Math.abs(o.gpa - gpa)), 0.01);
  const loss = Math.max(0, ...outcomes.map((o) => gpa - o.gpa));
  const gain = Math.max(0, ...outcomes.map((o) => o.gpa - gpa));
  const zero = (loss / (loss + gain || widest)) * 100;
  const scale = 100 / (loss + gain || widest);
  return (
    <table className="ladder">
      <caption>New GPA for each grade, compared with {gpa.toFixed(2)} now</caption>
      <thead>
        <tr>
          <th scope="col">New grade</th>
          <th scope="col">Change</th>
          <th scope="col">New GPA</th>
        </tr>
      </thead>
      <tbody>
        {outcomes.map((o) => {
          const size = Math.abs(o.gpa - gpa) * scale;
          const down = o.gpa < gpa;
          return (
            <tr key={o.grade} className={o.grade === chosen ? "chosen" : undefined}>
              <th scope="row">{o.grade}</th>
              <td className="track">
                <span className="zero" style={{ left: `${zero}%` }} />
                <span
                  className={down ? "bar down" : "bar up"}
                  style={{ left: `${down ? zero - size : zero}%`, width: `${size}%` }}
                />
                <span className="change">{o.change > 0 ? `+${o.change.toFixed(2)}` : o.change.toFixed(2)}</span>
              </td>
              <td className="number">{o.gpa.toFixed(2)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
