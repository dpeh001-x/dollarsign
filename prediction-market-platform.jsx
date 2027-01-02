import { useState, useEffect, useCallback } from "react";

// Shows only what the backend returns. When something is missing it says so;
// there is no demo data, because made-up numbers here look like advice.
//
// The backend serves it: run ./start-markets.sh and open http://localhost:8000.
// After changing this file, rebuild it as described in web-build/build.mjs.

const BACKEND_URL = (typeof window !== "undefined" && window.__ORACLE_BACKEND__) || "http://localhost:8000";

const SOURCES = {
  markets: "/api/markets?limit=100",
  forecasts: "/api/forecasts",
  scores: "/api/forecasts/scores",
  paper: "/api/paper",
  reddit: "/api/sentiment?limit=20",
};

async function load(path) {
  const res = await fetch(`${BACKEND_URL}${path}`);
  if (!res.ok) throw new Error(`the backend answered ${res.status}`);
  return res.json();
}

// ─── FORMATTING ───
const NONE = "—";
const has = v => v !== null && v !== undefined;
const cents = v => (has(v) ? `${v.toFixed(1)}¢` : NONE);
const percent = (v, digits = 0) => (has(v) ? `${(v * 100).toFixed(digits)}%` : NONE);
const signed = (v, text) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${text(Math.abs(v))}`;
const dollars = v => `$${v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const short = v => new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(v);
const volume = m => (m.volumeUnit === "dollars" ? `$${short(m.volume)}` : `${short(m.volume)} contracts`);
const day = iso => new Date(iso).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const key = (source, id) => `${source.toLowerCase()} ${id}`;

// ─── STYLES ───
const MONO = "'JetBrains Mono', monospace";
const SANS = "'Outfit', sans-serif";
const C = {
  bg: "#0A0B0E", surface: "#12131A", surface2: "#1A1B24", surface3: "#22232E", border: "#2A2B38", border2: "#3A3B4A",
  text: "#E8E6E1", text2: "#B4B2BA", text3: "#8F8D97", green: "#00E68A", red: "#FF6B78", orange: "#FF9F43", blue: "#4FACFE",
};
const CSS = `
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Outfit:wght@400;500;600;700&display=swap');
  .oracle, .oracle * { box-sizing: border-box; margin: 0; padding: 0; }
  .oracle { font-family: ${SANS}; background: ${C.bg}; color: ${C.text}; min-height: 100vh; font-size: 14px; line-height: 1.5; }
  .oracle button, .oracle select { font-family: inherit; font-size: 13px; color: ${C.text}; background: ${C.surface2}; border: 1px solid ${C.border2}; border-radius: 6px; padding: 7px 14px; }
  .oracle button { cursor: pointer; }
  .oracle button:disabled { opacity: 0.5; cursor: wait; }
  .oracle button:focus-visible, .oracle select:focus-visible, .oracle a:focus-visible { outline: 2px solid ${C.blue}; outline-offset: 2px; }
  .oracle code { font-family: ${MONO}; font-size: 12px; background: ${C.surface3}; border-radius: 4px; padding: 2px 6px; overflow-wrap: anywhere; }
  .oracle a { color: ${C.blue}; }
  .oracle .scroll { overflow-x: auto; }
  .oracle table { border-collapse: collapse; width: 100%; }
  .oracle th { text-align: right; font-size: 12px; font-weight: 500; color: ${C.text3}; padding: 8px 12px; border-bottom: 1px solid ${C.border2}; white-space: nowrap; }
  .oracle td { text-align: right; font-family: ${MONO}; font-size: 13px; padding: 10px 12px; border-bottom: 1px solid ${C.border}; white-space: nowrap; }
  .oracle th:first-child, .oracle td:first-child { text-align: left; }
  .oracle td:first-child { font-family: ${SANS}; font-size: 14px; white-space: normal; min-width: 240px; }
  .oracle h2 { font-size: 15px; font-weight: 600; margin: 24px 0 8px; }
  .oracle h2:first-child { margin-top: 0; }
`;

// ─── COMPONENTS ───
const Small = ({ children }) => <div style={{ fontSize: 12, color: C.text3 }}>{children}</div>;

const Stat = ({ label, value, note, color }) => (
  <div style={{ background: C.surface2, border: `1px solid ${C.border}`, borderRadius: 8, padding: "10px 14px" }}>
    <div style={{ fontSize: 12, color: C.text3 }}>{label}</div>
    <div style={{ fontSize: 18, fontWeight: 600, fontFamily: MONO, color: color || C.text }}>{value}</div>
    {note && <Small>{note}</Small>}
  </div>
);

const Stats = ({ children }) => (
  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 8 }}>{children}</div>
);

const Notice = ({ color = C.text3, children }) => (
  <div style={{ background: C.surface2, border: `1px solid ${C.border}`, borderLeft: `3px solid ${color}`, borderRadius: 8, padding: "12px 16px", color: C.text2 }}>{children}</div>
);

const Table = ({ columns, rows }) => (
  <div className="scroll">
    <table>
      <thead><tr>{columns.map(c => <th key={c} scope="col">{c}</th>)}</tr></thead>
      <tbody>{rows.map(([id, ...cells]) => <tr key={id}>{cells.map((cell, i) => <td key={i}>{cell}</td>)}</tr>)}</tbody>
    </table>
  </div>
);

const resultColor = v => (v > 0 ? C.green : v < 0 ? C.red : C.text);

// Renders its section once the data is there, and otherwise says what is missing.
const Loaded = ({ part, name, children }) => {
  if (!part) return <Notice>Loading {name}…</Notice>;
  if (part.error) return <Notice color={C.red}>Could not load {name}: {part.error}.</Notice>;
  return children(part.data);
};

// ─── MARKETS ───
function Markets({ data, estimates }) {
  const [category, setCategory] = useState("All");
  const [sort, setSort] = useState("volume");
  const ORDER = {
    volume: m => -m.volume,
    resolution: m => (has(m.daysToResolution) ? m.daysToResolution : Infinity),
    spread: m => (has(m.spread) ? m.spread : Infinity),
    move: m => -Math.abs(m.priceMove24h || 0),
  };
  const categories = [...new Set(data.markets.map(m => m.category))].sort();
  const shown = data.markets.filter(m => category === "All" || m.category === category).sort((a, b) => ORDER[sort](a) - ORDER[sort](b) || 0);
  const mine = {};
  for (const e of [...estimates].reverse()) if (!has(e.settled_value)) (mine[key(e.source, e.market)] ||= []).push(e);

  return (
    <>
      {Object.entries(data.errors).map(([source, error]) => (
        <div key={source} style={{ marginBottom: 12 }}><Notice color={C.red}>{source} could not be read: {error}</Notice></div>
      ))}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
        <select aria-label="Category" value={category} onChange={e => setCategory(e.target.value)}>
          <option value="All">All categories</option>
          {categories.map(c => <option key={c}>{c}</option>)}
        </select>
        <select aria-label="Sort by" value={sort} onChange={e => setSort(e.target.value)}>
          <option value="volume">Most traded today</option>
          <option value="resolution">Ending soonest</option>
          <option value="spread">Smallest spread</option>
          <option value="move">Biggest move today</option>
        </select>
      </div>
      {shown.length === 0 ? <Notice>No markets to show.</Notice> : (
        <Table
          columns={["Market", "Price", "Spread", "24h move", "24h volume", "Ends in", "Your estimate"]}
          rows={shown.map(m => [
            key(m.source, m.id),
            <>{m.question}<Small>{[m.source, m.category, m.subtitle].filter(Boolean).join(" · ")}</Small></>,
            cents(m.marketPrice),
            cents(m.spread),
            has(m.priceMove24h) ? <span style={{ color: resultColor(m.priceMove24h) }}>{signed(m.priceMove24h, cents)}</span> : NONE,
            volume(m),
            has(m.daysToResolution) ? plural(m.daysToResolution, "day") : NONE,
            (mine[key(m.source, m.id)] || []).map(e => `${percent(e.probability)} (${e.forecaster})`).join(", ") || NONE,
          ])}
        />
      )}
      <div style={{ marginTop: 12 }}><Small>A price of 40¢ means the market puts the chance at about 40%. {NONE} means there is no such number.</Small></div>
    </>
  );
}

// ─── ESTIMATES ───
const ENOUGH_EVENTS = 100; // as in backend/forecasts.py

function Scores({ who, s }) {
  const v = s.vsMarket;
  return (
    <>
      <h2>{who}</h2>
      {s.markets === 0 ? (
        <Notice>No score yet: {plural(s.waiting, "estimate")} waiting for the market to settle.</Notice>
      ) : (
        <>
          <Stats>
            <Stat label="Brier score" value={s.brier.toFixed(3)} note="0 is perfect, always 50% gives 0.250" />
            <Stat label="Against the market" value={v ? signed(v.skill, x => x.toFixed(3)) : NONE} color={v && resultColor(v.skill)}
              note={v ? `${has(v.standardError) ? `± ${(2 * v.standardError).toFixed(3)}, a` : "A"}bove 0 beats its price` : "no market price to compare with"} />
            <Stat label="Calibration error" value={percent(s.ece, 1)} note="0% means as likely as you said" />
            <Stat label="Settled" value={plural(s.markets, "market")} note={`${plural(s.events, "event")}, ${s.waiting} waiting`} />
          </Stats>
          {s.events < ENOUGH_EVENTS && (
            <div style={{ marginTop: 8 }}><Notice color={C.orange}>Only {plural(s.events, "settled event")}. Below {ENOUGH_EVENTS}, luck decides most of this score.</Notice></div>
          )}
        </>
      )}
    </>
  );
}

function Estimates({ list, scores }) {
  if (list.length === 0) {
    return (
      <Notice>
        No estimates yet. Nothing on this page predicts for you: log your own from the <code>backend</code> folder
        with <code>python forecasts.py log kalshi TICKER 0.35</code>
      </Notice>
    );
  }
  return (
    <>
      {Object.entries(scores).map(([who, s]) => <Scores key={who} who={who} s={s} />)}
      <h2>All estimates</h2>
      <Table
        columns={["Market", "By", "Estimate", "Market then", "Logged", "Outcome"]}
        rows={list.map(e => [
          `${e.forecaster} ${key(e.source, e.market)}`,
          <>{e.question}<Small>{e.source} · {e.market}</Small></>,
          e.forecaster, percent(e.probability), percent(e.crowd, 1), day(e.made_at),
          !has(e.settled_value) ? "waiting" : e.settled_value === 1 ? "happened" : e.settled_value === 0 ? "did not happen" : "void",
        ])}
      />
    </>
  );
}

// ─── PAPER ACCOUNT ───
function Paper({ p }) {
  const trades = (name, rows, last) => rows.length > 0 && (
    <>
      <h2>{name}</h2>
      <Table
        columns={["Market", "Trade", "Side", "Contracts", "Cost", ...(last ? ["Result"] : [])]}
        rows={rows.map(t => [
          t.id, <>{t.question}<Small>{t.source} · {t.market}</Small></>, `#${t.id}`, t.side, t.contracts.toLocaleString("en-US"), dollars(t.cost),
          ...(last ? [<span style={{ color: resultColor(t.profit) }}>{signed(t.profit, dollars)}</span>] : []),
        ])}
      />
    </>
  );
  return (
    <>
      <div style={{ marginBottom: 12 }}>
        {p.stopped
          ? <Notice color={C.red}>Trading is stopped: {p.stopped}. Restart it with <code>python paper.py resume</code></Notice>
          : <Notice color={C.green}>Trading on paper is allowed. No real money is involved.</Notice>}
      </div>
      <Stats>
        <Stat label="At risk" value={dollars(p.atRisk)} note={`of ${dollars(p.limits.account)} at most`} />
        <Stat label="Result of settled trades" value={p.settledTrades ? signed(p.profit, dollars) : NONE} color={p.settledTrades ? resultColor(p.profit) : undefined}
          note={p.settledTrades ? `${plural(p.settledTrades, "trade")}, after costs` : "none settled yet"} />
        <Stat label="Most per trade" value={dollars(p.limits.trade)} note={`${dollars(p.limits.market)} per market, ${dollars(p.limits.event)} per event`} />
        <Stat label="Stops after losing" value={dollars(p.limits.dailyLoss)} note="within a day" />
      </Stats>
      {trades("Waiting for your approval", p.proposed)}
      {p.proposed.length > 0 && <div style={{ marginTop: 8 }}><Small>Approve one at a terminal with <code>python paper.py approve {p.proposed[0].id}</code></Small></div>}
      {trades("Open", p.open)}
      {trades("Settled", p.settled, true)}
      {p.proposed.length + p.open.length + p.settled.length === 0 && (
        <div style={{ marginTop: 12 }}><Notice>No paper trades yet. Suggest one from a logged estimate with <code>python paper.py propose kalshi TICKER --stake 50</code></Notice></div>
      )}
    </>
  );
}

// ─── REDDIT ───
function Reddit({ data }) {
  if (!data.configured) {
    return <Notice>Reddit is not connected. Set <code>REDDIT_CLIENT_ID</code> and <code>REDDIT_CLIENT_SECRET</code> in <code>backend/.env</code> to see posts here.</Notice>;
  }
  if (data.feed.length === 0) return <Notice>Reddit returned no posts.</Notice>;
  return (
    <>
      <Table
        columns={["Post", "Tone", "Score", "Comments", "Posted"]}
        rows={data.feed.map((p, i) => [
          p.url || i,
          <><a href={p.url} target="_blank" rel="noreferrer">{p.text}</a><Small>{p.user}</Small></>,
          <span style={{ color: resultColor(p.sent) }}>{signed(p.sent, x => x.toFixed(2))}</span>,
          p.score.toLocaleString("en-US"), p.comments.toLocaleString("en-US"), day(p.createdUtc * 1000),
        ])}
      />
      <div style={{ marginTop: 12 }}><Small>Tone runs from −1 (negative) to +1 (positive) and is worked out from word lists. It has not been shown to predict anything.</Small></div>
    </>
  );
}

// ─── MAIN APP ───
const TABS = [["markets", "Markets"], ["estimates", "Your estimates"], ["paper", "Paper account"], ["reddit", "Reddit"]];

export default function PredictionPlatform() {
  const [tab, setTab] = useState("markets");
  const [parts, setParts] = useState({});
  const [loading, setLoading] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    await Promise.all(Object.entries(SOURCES).map(async ([name, path]) => {
      let part;
      try { part = { data: await load(path) }; } catch (e) { part = { error: e.message || "no answer" }; }
      setParts(old => ({ ...old, [name]: part }));
    }));
    setLoading(false);
  }, []);
  useEffect(() => { refresh(); }, [refresh]);

  const names = Object.keys(SOURCES);
  const offline = names.every(n => parts[n]?.error);
  const list = parts.forecasts?.data?.forecasts;

  return (
    <div className="oracle">
      <style>{CSS}</style>
      <header style={{ background: C.surface, borderBottom: `1px solid ${C.border}`, padding: "14px 20px", display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
        <div>
          <h1 style={{ fontSize: 18, fontWeight: 700 }}>Oracle</h1>
          <Small>Prediction markets, your estimates and a paper account</Small>
        </div>
        <button onClick={refresh} disabled={loading}>{loading ? "Loading…" : "Refresh"}</button>
      </header>

      {offline ? (
        <main style={{ padding: 20 }}>
          <Notice color={C.red}>
            Nothing to show: the backend at {BACKEND_URL} did not answer. Start it with <code>./start-markets.sh</code>, then refresh.
          </Notice>
        </main>
      ) : (
        <>
          <nav role="tablist" style={{ display: "flex", gap: 4, padding: "10px 20px", borderBottom: `1px solid ${C.border}`, overflowX: "auto" }}>
            {TABS.map(([id, label]) => (
              <button key={id} role="tab" aria-selected={tab === id} onClick={() => setTab(id)}
                style={{ whiteSpace: "nowrap", flexShrink: 0, ...(tab === id ? { background: C.surface3, fontWeight: 600 } : { background: "transparent", borderColor: "transparent", color: C.text2 }) }}>{label}</button>
            ))}
          </nav>
          <main style={{ padding: 20 }}>
            {tab === "markets" && <Loaded part={parts.markets} name="the markets">{d => <Markets data={d} estimates={list || []} />}</Loaded>}
            {tab === "estimates" && (
              <Loaded part={parts.forecasts} name="your estimates">{d => (
                <Loaded part={parts.scores} name="the scores">{s => <Estimates list={d.forecasts} scores={s} />}</Loaded>
              )}</Loaded>
            )}
            {tab === "paper" && <Loaded part={parts.paper} name="the paper account">{p => <Paper p={p} />}</Loaded>}
            {tab === "reddit" && <Loaded part={parts.reddit} name="Reddit">{d => <Reddit data={d} />}</Loaded>}
          </main>
        </>
      )}
      <footer style={{ padding: "12px 20px", borderTop: `1px solid ${C.border}` }}><Small>Prices from Polymarket and Kalshi. Paper trades only. Not financial advice.</Small></footer>
    </div>
  );
}
