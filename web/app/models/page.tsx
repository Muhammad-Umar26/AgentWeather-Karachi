"use client";
import { useState } from "react";
import { RankBars } from "@/components/charts";
import { Badge, Card, Empty, PageTitle, Table, Tabs, WithData } from "@/components/ui";
import { TARGET_LABEL, type Score, type Snapshot } from "@/lib/data";

const MODEL_LABEL: Record<string, string> = {
  naive: "Baseline (24 h ago)", ridge: "Ridge", ridge_delta: "Ridge (change)", random_forest: "Random Forest",
  random_forest_delta: "Random Forest (change)", sarimax: "SARIMAX", lstm: "LSTM",
};
const label = (m: string) => MODEL_LABEL[m] ?? m;

function Champions({ data }: { data: Snapshot }) {
  const { champions, automated, comparison } = data.models;
  const scores = automated.length ? automated : comparison;
  if (!champions.length) return <Card><Empty>No registered models yet.</Empty></Card>;
  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
      {champions.map((c) => {
        const naive = scores.find((s) => s.target === c.target && s.model === "naive")?.rmse;
        const gain = naive ? (1 - c.rmse / naive) * 100 : 0;
        return (
          <Card key={c.target} className="!p-4">
            <p className="text-sm text-muted">{TARGET_LABEL[c.target]}</p>
            <p className="mt-1 text-lg font-semibold">{label(c.model)}</p>
            <div className="mt-2 flex flex-wrap gap-2">
              {c.model === "naive" ? <Badge tone="warn">Baseline still best</Badge>
                : gain > 0 ? <Badge tone="good">{gain.toFixed(0)}% below baseline error</Badge> : <Badge tone="muted">Level with baseline</Badge>}
              <Badge tone="muted">v{c.version}</Badge>
            </div>
            <p className="mt-3 font-mono text-xs text-muted">RMSE {c.rmse.toFixed(3)} · MAE {c.mae.toFixed(3)} · R² {c.r2.toFixed(2)}</p>
          </Card>
        );
      })}
    </div>
  );
}

function Comparison({ data }: { data: Snapshot }) {
  const { automated, comparison, champions } = data.models;
  const runs = [
    ...(automated.length ? [{ value: "automated" as const, label: "Latest automated run" }] : []),
    { value: "colab" as const, label: "First full run (Colab)" },
  ];
  const [run, setRun] = useState<"automated" | "colab">(automated.length ? "automated" : "colab");
  const [target, setTarget] = useState("temperature_c");
  const scores: Score[] = run === "automated" ? automated : comparison;
  const rows = scores.filter((s) => s.target === target).sort((a, b) => a.rmse - b.rmse);
  const champion = champions.find((c) => c.target === target)?.model;
  return (
    <Card title="Model comparison" hint="Error (RMSE) on data the models did not train on. Shorter is better; the model in use is highlighted."
      action={<Tabs label="Training run" value={run} options={runs} onChange={setRun} />}>
      <label className="mb-3 flex flex-wrap items-center gap-2 text-sm text-muted">
        Forecast target
        <select value={target} onChange={(e) => setTarget(e.target.value)} className="min-h-11 rounded-xl border border-line bg-card px-3 text-fg">
          {Object.entries(TARGET_LABEL).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
        </select>
      </label>
      <RankBars name="RMSE" digits={3} highlight={champion && label(champion)} data={rows.map((r) => ({ label: label(r.model), value: r.rmse }))} />
      <Table rows={rows} empty="No scores for this target." columns={[
        { head: "Model", cell: (r) => label(r.model) }, { head: "Family", cell: (r) => r.family.replaceAll("_", " ") },
        { head: "RMSE", right: true, cell: (r) => r.rmse.toFixed(3) }, { head: "MAE", right: true, cell: (r) => r.mae.toFixed(3) },
        { head: "R²", right: true, cell: (r) => r.r2.toFixed(3) },
      ]} />
    </Card>
  );
}

function Shap({ data }: { data: Snapshot }) {
  const keys = Object.keys(data.models.shap);
  const [key, setKey] = useState(keys[0] ?? "");
  if (!keys.length) return null;
  const nice = (k: string) => {
    const target = Object.keys(TARGET_LABEL).find((t) => k.startsWith(`${t}_`));
    return target ? `${TARGET_LABEL[target]} · ${label(k.slice(target.length + 1))}` : k;
  };
  return (
    <Card title="What the models look at (SHAP)"
      hint="Average influence of each input on the prediction. SHAP is computed for the Ridge and Random Forest models; “change” models explain the 24-hour change.">
      <select aria-label="Model to explain" value={key} onChange={(e) => setKey(e.target.value)} className="mb-3 min-h-11 max-w-full rounded-xl border border-line bg-card px-3">
        {keys.map((k) => <option key={k} value={k}>{nice(k)}</option>)}
      </select>
      <RankBars name="Mean |SHAP|" digits={4} data={data.models.shap[key].map((f) => ({ label: f.feature, value: f.value }))} />
    </Card>
  );
}

export default function Models() {
  return (
    <WithData>
      {(data) => (
        <>
          <PageTitle title="Models"
            sub="Every metric has its own champion. A new model replaces it only if it scores better on the same recent data." />
          <Champions data={data} />
          <Comparison data={data} />
          <Shap data={data} />
          {data.models.wind_direction && (
            <p className="text-sm text-muted">
              Wind direction is rebuilt from the two wind components: mean error {data.models.wind_direction.model}° against {data.models.wind_direction.naive}° for the baseline (first full run).
            </p>
          )}
        </>
      )}
    </WithData>
  );
}
