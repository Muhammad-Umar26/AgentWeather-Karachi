"use client";
import { useState } from "react";
import { RankBars, SimpleBars } from "@/components/charts";
import { Card, Empty, PageTitle, Stat, Tabs, WithData } from "@/components/ui";
import { fmt, METRICS, monthYear, type Metric, type Snapshot } from "@/lib/data";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const OPTIONS = (Object.keys(METRICS) as Metric[]).map((m) => ({ value: m, label: METRICS[m].short }));

function Heatmap({ eda }: { eda: NonNullable<Snapshot["eda"]> }) {
  const { labels, matrix } = eda.correlation;
  return (
    <div className="scroll-thin overflow-x-auto">
      <table className="w-full min-w-lg border-separate border-spacing-0.5 text-center text-xs">
        <thead>
          <tr><th />{labels.map((l) => <th key={l} className="px-1 py-1 font-medium text-muted">{METRICS[l].short}</th>)}</tr>
        </thead>
        <tbody>
          {labels.map((row, i) => (
            <tr key={row}>
              <th className="px-2 py-1 text-right font-medium text-muted">{METRICS[row].short}</th>
              {matrix[i].map((v, j) => (
                // diverging: blue positive, amber negative, neutral at zero; the number is always shown
                <td key={j} className="rounded-md py-2 font-mono tabular-nums"
                  style={{ background: `color-mix(in srgb, ${v >= 0 ? "var(--series)" : "var(--series-2)"} ${Math.round(Math.abs(v) * 55)}%, var(--card-2))` }}>
                  {v.toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Explorer({ eda }: { eda: NonNullable<Snapshot["eda"]> }) {
  const [metric, setMetric] = useState<Metric>("aqi");
  const { label, unit, digits } = METRICS[metric];
  const stats = eda.summary.find((s) => s.metric === metric);
  const name = `${label}${unit ? ` (${unit})` : ""}`;
  const monthTitle = metric === "precip_mm" ? "Average monthly rainfall (mm)" : `Average by month · ${name}`;
  const spread = metric === "precip_mm" ? "Hours with rain, by amount" : metric === "uv_index" ? "Daylight hours, by value" : "Hours by value";
  return (
    <>
      <Tabs label="Metric" value={metric} options={OPTIONS} onChange={setMetric} />
      {stats && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat label="Mean" value={fmt(stats.mean, 1)} note={unit} />
          <Stat label="Median" value={fmt(stats.p50, digits)} note={unit} />
          <Stat label="Minimum" value={fmt(stats.min, digits)} note={unit} />
          <Stat label="Maximum" value={fmt(stats.max, digits)} note={unit} />
        </div>
      )}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title={monthTitle}>
          <SimpleBars name={label} data={eda.monthly.map((m) => ({ label: MONTHS[m.month - 1], value: m[metric] }))} />
        </Card>
        <Card title={`Daily pattern · ${name}`} hint="Average for each hour of the day (PKT)">
          <SimpleBars name={label} data={eda.hourly.map((h) => ({ label: String(h.hour).padStart(2, "0"), value: h[metric] }))} />
        </Card>
      </div>
      <Card title={spread} hint={name}>
        <SimpleBars name="Hours" digits={0} data={(eda.histograms[metric] ?? []).map((b) => ({ label: b.x >= 10 ? String(Math.round(b.x)) : b.x.toFixed(1), value: b.count }))} />
      </Card>
    </>
  );
}

export default function Insights() {
  return (
    <WithData>
      {(data) => {
        const eda = data.eda;
        if (!eda) return <Card><Empty>No history yet.</Empty></Card>;
        return (
          <>
            <PageTitle title="Data insights"
              sub={`${eda.rows.toLocaleString("en-US")} hourly records for ${data.city}, ${monthYear(eda.from)} to ${monthYear(eda.to)}.`} />
            <Explorer eda={eda} />
            <div className="grid gap-4 lg:grid-cols-2">
              <Card title="Air-quality categories" hint="Share of all hours (%)">
                <RankBars name="% of hours" digits={1} data={eda.aqi_categories.map((c) => ({ label: c.name.replace(" for Sensitive Groups", " (sensitive)"), value: c.share * 100 }))} />
              </Card>
              <Card title="How the metrics move together" hint="Correlation: 1 together, −1 opposite, 0 unrelated">
                <Heatmap eda={eda} />
              </Card>
            </div>
          </>
        );
      }}
    </WithData>
  );
}
