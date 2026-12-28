import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { FOLDERS } from "./folders";

const STEP = 240; // every building stands in the middle of its own 240 wide plot

/** Drawn for this page. It is an invented campus, not a picture of LAU's. */
function Building({ id }: { id: string }) {
  switch (id) {
    case "repeat": // a clock tower whose hands go round again
      return (
        <>
          <path className="wall" d="M-44 0V-196L0-232L44-196V0Z" />
          <path className="shade" d="M0 0V-232L44-196V0Z" />
          <circle className="light" cx="0" cy="-158" r="31" />
          <g className="turn" style={{ transformOrigin: "0 -158px" }}>
            <path className="stroke" d="M16-171A21 21 0 1 0 20-150" />
            <path className="ink" d="M8-170L25-167L20-184Z" />
          </g>
          <path className="window" d="M-26-104h16v26h-16zM10-104h16v26H10z" />
          <path className="door" d="M-15 0V-38a15 15 0 0 1 30 0V0Z" />
        </>
      );
    case "major": // two houses that share one roof and change places
      return (
        <>
          <g className="left">
            <path className="wall" d="M-76 0V-112L-38-150L0-112V0Z" />
            <path className="window" d="M-60-98h18v24h-18zM-32-98h18v24h-18z" />
            <path className="door" d="M-50 0V-46h24V0Z" />
          </g>
          <g className="right">
            <path className="wall" d="M0 0V-152L38-190L76-152V0Z" />
            <path className="shade" d="M0 0V-152L38-190L76-152V0Z" />
            <path className="window" d="M16-136h18v24H16zM44-136h18v24H44zM16-94h18v24H16zM44-94h18v24H44z" />
            <path className="door" d="M26 0V-46h24V0Z" />
          </g>
        </>
      );
    case "transfer": // a bridge gate with a bus passing through
      return (
        <>
          <path className="wall" d="M-92 0V-134H92V0H60V-34a60 60 0 0 0-120 0V0Z" />
          <path className="shade" d="M-92-134H92v16H-92z" />
          <path className="wall" d="M-92-134V-164h22v30zM70-134V-164h22v30zM-11-134v-24h22v24z" />
          <path className="window" d="M-84-100h14v22h-14zM70-100h14v22H70z" />
          <g className="bus">
            <rect className="light" x="-38" y="-46" width="76" height="36" rx="6" />
            <path className="ink" d="M-31-39h15v13h-15zM-10-39H5v13h-15zM11-39h20v13H11z" />
            <circle className="ink" cx="-20" cy="-8" r="8" />
            <circle className="ink" cx="20" cy="-8" r="8" />
          </g>
        </>
      );
    case "scholarships": // a hall with columns and a star on top
      return (
        <>
          <path className="wall" d="M-96-104L0-168L96-104Z" />
          <path className="shade" d="M0-168L96-104H0Z" />
          <path className="back" d="M-84-104H84V-12H-84Z" />
          <path className="light" d="M-80-104h20v92h-20zM-40-104h20v92h-20zM20-104h20v92H20zM60-104h20v92H60z" />
          <path className="wall" d="M-96-12H96V0H-96Z" />
          <path className="door" d="M-12-12V-64h24v52Z" />
          <path className="pole" d="M0-166V-186" />
          <path className="star" style={{ transformOrigin: "0 -204px" }}
            d="M0-228L7-212L24-210L11-199L15-182L0-191L-15-182L-11-199L-24-210L-7-212Z" />
        </>
      );
    default: // a help desk under a striped awning
      return (
        <>
          <path className="wall" d="M-78 0V-116H78V0Z" />
          <path className="back" d="M-62-84H62v44H-62z" />
          <path className="light" d="M-70-40H70v12H-70z" />
          <g className="awning">
            <path className="light" d="M-90-116L-74-150H74L90-116Z" />
            <path className="stripe" d="M-90-116L-74-150H-45L-54-116ZM-18-116L-15-150H15L18-116ZM54-116L45-150H74L90-116Z" />
            <path className="stripe" d="M-90-116a18 14 0 0 0 36 0zM-18-116a18 14 0 0 0 36 0zM54-116a18 14 0 0 0 36 0z" />
            <path className="light" d="M-54-116a18 14 0 0 0 36 0zM18-116a18 14 0 0 0 36 0z" />
          </g>
          <circle className="person" cx="0" cy="-66" r="11" />
          <path className="ink" d="M-19-40a19 17 0 0 1 38 0z" />
        </>
      );
  }
}

export function Scene({ chosen, onChoose }: { chosen: number; onChoose: (index: number) => void }) {
  const hour = new Date().getHours();
  const [night, setNight] = useState(hour < 6 || hour >= 18);
  const [walking, setWalking] = useState(false);
  const [left, setLeft] = useState(false);
  const tabs = useRef<HTMLDivElement>(null);
  const place = useRef(chosen);

  useEffect(() => {
    if (place.current === chosen) return;
    setLeft(chosen < place.current);
    setWalking(true);
    place.current = chosen;
    const timer = setTimeout(() => setWalking(false), 900);
    // On a phone the campus is wider than the screen, so bring the building into view.
    const box = tabs.current?.parentElement?.parentElement;
    box?.scrollTo?.({ left: ((chosen + 0.5) / FOLDERS.length) * box.scrollWidth - box.clientWidth / 2, behavior: "smooth" });
    return () => clearTimeout(timer);
  }, [chosen]);

  function move(event: KeyboardEvent) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const next = (chosen + step + FOLDERS.length) % FOLDERS.length;
    onChoose(next);
    (tabs.current?.children[next] as HTMLElement).focus();
  }

  return (
    <div className={night ? "campus night" : "campus"}>
      <header>
        <h1>Where to?</h1>
        <p>Pick a building. Get LAU's rule, and the words that prove it.</p>
        <p className="small">A student project, not run by LAU.</p>
      </header>
      <button type="button" className="sun" aria-label={night ? "Switch to day" : "Switch to night"} onClick={() => setNight(!night)} />
      <div className="street">
        <div className="wide">
          <svg viewBox="0 0 1200 330" aria-hidden="true">
            <path className="far" d="M0 250L120 176L230 226L380 130L520 214L660 150L800 220L940 120L1080 206L1200 160V300H0Z" />
            <path className="sea" d="M0 244H1200V310H0Z" />
            <path className="foam" d="M40 262h70M210 270h50M470 260h80M700 272h60M930 262h70M1110 270h50" />
            <path className="ground" d="M0 296Q300 280 600 290T1200 288V330H0Z" />
            {FOLDERS.map((f, i) => (
              <g key={f.id} className={`building ${f.id} ${i === chosen ? "on" : ""}`} transform={`translate(${STEP * (i + 0.5)} 300)`}
                onClick={() => onChoose(i)}>
                <rect className="plot" x={-STEP / 2} y="-236" width={STEP} height="266" />
                <g className="body"><Building id={f.id} /></g>
              </g>
            ))}
            <g className="student" style={{ transform: `translate(${STEP * (chosen + 0.5) - 78}px, 318px)` }}>
              <g className={walking ? "walk" : ""} transform={left ? "scale(-1 1)" : undefined}>
                <path className="leg a" d="M-3-24L-5 0" />
                <path className="leg b" d="M3-24L5 0" />
                <path className="coat" d="M-10-22L-7-50a7 7 0 0 1 14 0L10-22Z" />
                <rect className="bag" x="-15" y="-48" width="9" height="19" rx="3" />
                <circle className="person" cx="1" cy="-63" r="9" />
                <path className="ink" d="M-9-63a10 10 0 0 1 19-5l-8 1q-3 6-7 9z" />
              </g>
            </g>
          </svg>
          <div className="signs" role="tablist" aria-label="Topics" ref={tabs} onKeyDown={move}>
            {FOLDERS.map((f, i) => (
              <button key={f.id} type="button" role="tab" id={`tab-${f.id}`} className={f.id} aria-controls="place"
                aria-selected={i === chosen} tabIndex={i === chosen ? 0 : -1} onClick={() => onChoose(i)}>
                {f.tab}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
