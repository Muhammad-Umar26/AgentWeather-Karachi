"use client";
import { CircleCheck, Info, Siren, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import { dayHour, useSnapshot, type Audience, type Hazard, type Snapshot } from "@/lib/data";

export function Card({ title, hint, action, className = "", children }: {
  title?: string; hint?: string; action?: ReactNode; className?: string; children: ReactNode;
}) {
  return (
    <section className={`rise min-w-0 rounded-2xl border border-line bg-card p-4 shadow-(--shadow) sm:p-5 ${className}`}>
      {(title || action) && (
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div>
            {title && <h2 className="text-base font-semibold">{title}</h2>}
            {hint && <p className="mt-0.5 text-sm text-muted">{hint}</p>}
          </div>
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

export function PageTitle({ title, sub }: { title: string; sub: string }) {
  return (
    <header className="mb-1">
      <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">{title}</h1>
      <p className="mt-1 max-w-3xl text-muted">{sub}</p>
    </header>
  );
}

export function Tabs<T extends string>({ value, options, onChange, label }: {
  value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; label: string;
}) {
  return (
    <div role="group" aria-label={label} className="scroll-thin flex max-w-full gap-1 overflow-x-auto rounded-xl bg-card-2 p-1">
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={value === o.value} onClick={() => onChange(o.value)}
          className={`min-h-10 shrink-0 rounded-lg px-3 text-sm font-medium transition-colors duration-200 ${
            value === o.value ? "bg-card text-primary shadow-(--shadow)" : "text-muted hover:text-fg"}`}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="rise rounded-2xl border border-line bg-card p-4 shadow-(--shadow)">
      <p className="text-sm text-muted">{label}</p>
      <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">{value}</p>
      {note && <p className="mt-1 text-xs text-muted">{note}</p>}
    </div>
  );
}

export function Badge({ tone = "primary", children }: { tone?: "primary" | "good" | "warn" | "bad" | "severe" | "muted"; children: ReactNode }) {
  const color = { primary: "text-primary", good: "text-good", warn: "text-warn", bad: "text-bad", severe: "text-severe", muted: "text-muted" }[tone];
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border border-current/25 bg-current/8 px-2.5 py-0.5 text-xs font-semibold ${color}`}>
      {children}
    </span>
  );
}

export type Column<T> = { head: string; cell: (row: T) => ReactNode; right?: boolean };
export function Table<T>({ rows, columns, empty }: { rows: T[]; columns: Column<T>[]; empty: string }) {
  if (!rows.length) return <Empty>{empty}</Empty>;
  return (
    <div className="scroll-thin max-h-96 overflow-auto">
      <table className="w-full min-w-max text-sm">
        <thead className="sticky top-0 bg-card">
          <tr className="border-b border-line text-left text-muted">
            {columns.map((c) => <th key={c.head} className={`px-3 py-2 font-medium ${c.right ? "text-right" : ""}`}>{c.head}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-b border-line/60 last:border-0 hover:bg-card-2">
              {columns.map((c) => <td key={c.head} className={`px-3 py-2 ${c.right ? "text-right font-mono tabular-nums" : ""}`}>{c.cell(row)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="rounded-xl bg-card-2 px-4 py-6 text-center text-sm text-muted">{children}</p>;
}

const SEVERITY = {
  advisory: { Icon: Info, tone: "warn" as const, border: "border-l-warn" },
  warning: { Icon: TriangleAlert, tone: "bad" as const, border: "border-l-bad" },
  severe: { Icon: Siren, tone: "severe" as const, border: "border-l-severe" },
};

export function HazardList({ hazards, audience }: { hazards: Hazard[]; audience: Audience }) {
  if (!hazards.length) {
    return (
      <div className="flex items-center gap-3 rounded-2xl border border-line bg-card p-4 shadow-(--shadow)">
        <CircleCheck className="size-6 shrink-0 text-good" aria-hidden />
        <p><span className="font-semibold">No hazards expected</span> <span className="text-muted">in the next 24 hours.</span></p>
      </div>
    );
  }
  return (
    <ul className="grid gap-3 md:grid-cols-2">
      {hazards.map((h) => {
        const { Icon, tone, border } = SEVERITY[h.level];
        return (
          <li key={h.hazard} className={`rise rounded-2xl border border-l-4 border-line bg-card p-4 shadow-(--shadow) ${border}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="flex items-center gap-2 font-semibold capitalize"><Icon className="size-5" aria-hidden />{h.hazard === "uv" ? "UV" : h.hazard.replaceAll("_", " ")}</h3>
              <Badge tone={tone}>{h.level.toUpperCase()}</Badge>
            </div>
            <p className="mt-2">{h.messages[audience]}</p>
            <p className="mt-2 font-mono text-xs text-muted">Peak {h.value} {h.unit} · {h.when} · rule: {h.rule_text}</p>
          </li>
        );
      })}
    </ul>
  );
}

/** Loading, error and stale states around every page. */
export function WithData({ children }: { children: (data: Snapshot) => ReactNode }) {
  const { data, error, reload } = useSnapshot();
  if (!data) {
    if (error) {
      return (
        <Card title="The data could not be loaded" hint={error}>
          <button type="button" onClick={reload} className="min-h-11 rounded-xl border border-line px-4 font-medium text-primary hover:bg-card-2">Try again</button>
        </Card>
      );
    }
    return (
      <div className="grid gap-4" aria-busy="true" aria-label="Loading">
        {[240, 130, 360].map((h) => <div key={h} className="animate-pulse rounded-2xl border border-line bg-card" style={{ height: h }} />)}
      </div>
    );
  }
  const age = (Date.now() - new Date(data.observed_at).getTime()) / 3_600_000;
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-4 sm:gap-5">
      {age > 3 && (
        <p role="status" className="flex items-center gap-2 rounded-xl border border-line bg-card px-4 py-3 text-sm text-warn">
          <TriangleAlert className="size-4 shrink-0" aria-hidden />
          Latest reading is from {dayHour(data.observed_at)}. The hourly update is running late.
        </p>
      )}
      {children(data)}
    </div>
  );
}
