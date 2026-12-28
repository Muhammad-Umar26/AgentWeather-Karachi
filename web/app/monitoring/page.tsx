"use client";
import { Badge, Card, Empty, PageTitle, Stat, Table, WithData } from "@/components/ui";
import { dateTime, TARGET_LABEL, type Call } from "@/lib/data";

const name = (m: string) => TARGET_LABEL[m] ?? m;

function Recent({ calls }: { calls: Call[] }) {
  if (!calls.length) return <Empty>No language-model calls logged yet.</Empty>;
  return (
    <div className="grid gap-2">
      {calls.map((c, i) => (
        <details key={i} className="rounded-xl border border-line bg-card-2 px-4 py-3">
          <summary className="flex flex-wrap items-center gap-2 text-sm">
            <span className="font-semibold">{c.agent.replaceAll("_", " ")}</span>
            <span className="font-mono text-xs text-muted">{c.model} · {dateTime(c.timestamp)} · {(c.latency_ms / 1000).toFixed(1)} s</span>
            <Badge tone={c.status === "ok" ? "good" : "severe"}>{c.status}</Badge>
          </summary>
          <p className="mt-3 text-xs font-semibold text-muted">Prompt</p>
          <pre className="scroll-thin max-h-48 overflow-auto whitespace-pre-wrap font-mono text-xs">{c.prompt}</pre>
          <p className="mt-3 text-xs font-semibold text-muted">Response</p>
          <pre className="scroll-thin max-h-48 overflow-auto whitespace-pre-wrap font-mono text-xs">{c.response_text}</pre>
        </details>
      ))}
    </div>
  );
}

export default function Monitoring() {
  return (
    <WithData>
      {({ monitoring: m }) => (
        <>
          <PageTitle title="Monitoring" sub="Is the system still healthy? Live forecast error, data and model drift, and every language-model call." />
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat label="Drift checks" value={String(m.drift_total)} note={`${m.drift_events} flagged`} />
            <Stat label="LLM calls" value={String(m.llm.calls)} />
            <Stat label="LLM success rate" value={m.llm.success_rate === null ? "–" : `${Math.round(m.llm.success_rate * 100)}%`} />
            <Stat label="Median latency" value={m.llm.median_latency_ms === null ? "–" : `${(m.llm.median_latency_ms / 1000).toFixed(1)} s`} />
          </div>
          <Card title="Live forecast error" hint="Mean absolute error of forecasts whose hour has passed (last days). Model drift is flagged above 1.5 × the validation error, once 24 hours can be compared.">
            <Table rows={m.live_error} empty="A forecast can be scored once its hour has passed." columns={[
              { head: "Forecast", cell: (r) => name(r.metric) }, { head: "Live error", right: true, cell: (r) => r.live_mae.toFixed(3) },
              { head: "Validation error", right: true, cell: (r) => r.validation_mae?.toFixed(3) ?? "–" },
              { head: "Hours compared", right: true, cell: (r) => r.hours },
              { head: "Status", cell: (r) => (r.hours < 24 ? <Badge tone="muted">Collecting</Badge> : <Badge>Tracking</Badge>) },
            ]} />
          </Card>
          <Card title="Drift checks" hint="Rule-based. Data drift compares the last week with the same season; model drift compares live error with validation error.">
            <Table rows={m.drift} empty="No drift checks logged yet." columns={[
              { head: "When", cell: (r) => dateTime(r.timestamp) }, { head: "Type", cell: (r) => r.drift_type },
              { head: "Metric", cell: (r) => name(r.metric) }, { head: "Score", right: true, cell: (r) => r.score.toFixed(2) },
              { head: "Threshold", right: true, cell: (r) => r.threshold.toFixed(2) },
              { head: "Result", cell: (r) => <Badge tone={r.drifted ? "warn" : "good"}>{r.drifted ? "Drift" : "OK"}</Badge> },
              { head: "Action", cell: (r) => r.action_taken },
            ]} />
          </Card>
          <Card title="Failed language-model calls" hint="Each failure is logged, then the next model or a fixed template takes over.">
            <Table rows={m.llm.failed} empty="No failed calls recorded." columns={[
              { head: "When", cell: (r) => dateTime(r.timestamp) }, { head: "Agent", cell: (r) => r.agent },
              { head: "Model", cell: (r) => r.model || r.provider }, { head: "Status", cell: (r) => r.status },
              { head: "Error", cell: (r) => <span className="block max-w-md truncate" title={r.error}>{r.error}</span> },
            ]} />
          </Card>
          <Card title="Latest calls" hint="Exactly what was asked and answered">
            <Recent calls={m.llm.recent} />
          </Card>
        </>
      )}
    </WithData>
  );
}
