"use client";
import { CloudRain, CloudSun, Droplets, Moon, Navigation2, Newspaper, Sun, SunMedium, Umbrella, Wind } from "lucide-react";
import { useState } from "react";
import { ForecastChart, Sparkline, type Point } from "@/components/charts";
import { Card, HazardList, Tabs, WithData, Badge } from "@/components/ui";
import {
  aqiBand, compass, dateTime, dayHour, fmt, hour, localHour, METRICS, type Metric, type Reading, type Snapshot,
} from "@/lib/data";

type Sky = "rain" | "night" | "sunny" | "mild";
function sky(r: Pick<Reading, "precip_mm" | "rain_prob" | "uv_index">, h: number): Sky {
  if ((r.rain_prob ?? 0) >= 0.5 || (r.precip_mm ?? 0) >= 0.5) return "rain";
  if (h < 6 || h >= 18) return "night";
  return (r.uv_index ?? 0) >= 3 ? "sunny" : "mild";
}
const SKY = {
  rain: { Icon: CloudRain, text: "Rain likely", bg: "from-slate-700 to-sky-800" },
  night: { Icon: Moon, text: "Night", bg: "from-slate-900 to-sky-900" },
  sunny: { Icon: Sun, text: "Sunny hours", bg: "from-sky-700 to-sky-900" },
  mild: { Icon: CloudSun, text: "Mild daylight", bg: "from-sky-700 to-slate-800" },
};

function WindArrow({ deg, className = "size-4" }: { deg: number | null; className?: string }) {
  // wind direction is where it blows FROM, so the arrow points the opposite way
  return <Navigation2 className={className} style={{ transform: `rotate(${(deg ?? 0) + 180}deg)` }} aria-hidden />;
}

function Hero({ data }: { data: Snapshot }) {
  const now = data.current;
  const look = SKY[sky(now, localHour(data.observed_at))];
  const temps = data.forecast.map((f) => f.temperature_c ?? 0);
  const band = aqiBand(now.aqi ?? 0);
  const rain = Math.max(...data.forecast.map((f) => f.rain_prob ?? 0));
  const facts = [
    { Icon: Droplets, label: "Humidity", value: `${fmt(now.humidity_pct)} %` },
    { Icon: Wind, label: "Wind", value: `${fmt(now.wind_speed_kmh)} km/h ${compass(now.wind_dir_deg)}` },
    { Icon: SunMedium, label: "UV index", value: fmt(now.uv_index, 1) },
    { Icon: Umbrella, label: "Rain chance, 24 h", value: `${Math.round(rain * 100)} %` },
  ];
  return (
    <section className={`rise overflow-hidden rounded-3xl bg-linear-to-br ${look.bg} p-5 text-white shadow-(--shadow) sm:p-8`}>
      <div className="flex flex-wrap items-start justify-between gap-6">
        <div>
          <h1 className="text-lg font-medium text-sky-100">{data.city} now</h1>
          <p className="text-sm text-sky-200">Updated {dayHour(data.observed_at)} (PKT)</p>
          <div className="mt-4 flex items-center gap-4">
            <look.Icon className="size-16 sm:size-20" strokeWidth={1.5} aria-hidden />
            <p className="font-mono text-6xl font-semibold tabular-nums sm:text-7xl">{fmt(now.temperature_c)}°</p>
          </div>
          <p className="mt-2 text-sky-100">{look.text} · next 24 h {fmt(Math.min(...temps))}° to {fmt(Math.max(...temps))}°C</p>
        </div>
        <div className="w-full rounded-2xl bg-white/10 p-4 sm:w-72">
          <p className="text-sm text-sky-100">Air quality (US AQI)</p>
          <p className="mt-1 flex items-baseline gap-3">
            <span className="font-mono text-5xl font-semibold tabular-nums">{fmt(now.aqi)}</span>
            <span className="font-semibold">{band.name}</span>
          </p>
          {/* EPA scale with a marker; the category name above carries the meaning without colour */}
          <div className="relative mt-3 h-2 rounded-full bg-[linear-gradient(90deg,#22c55e_0_10%,#eab308_10%_20%,#f97316_20%_30%,#ef4444_30%_40%,#a855f7_40%_60%,#7f1d1d_60%)]">
            <span className="absolute -top-1 size-4 -translate-x-1/2 rounded-full border-2 border-white bg-slate-900"
              style={{ left: `${Math.min(100, ((now.aqi ?? 0) / 500) * 100)}%` }} />
          </div>
          <div className="mt-1 flex justify-between font-mono text-[11px] text-sky-200"><span>0</span><span>250</span><span>500</span></div>
        </div>
      </div>
      <dl className="mt-6 grid grid-cols-2 gap-3 md:grid-cols-4">
        {facts.map(({ Icon, label, value }) => (
          <div key={label} className="flex items-center gap-3 rounded-2xl bg-white/10 px-3 py-3">
            <Icon className="size-5 shrink-0 text-sky-200" aria-hidden />
            <div><dt className="text-xs text-sky-200">{label}</dt><dd className="font-semibold">{value}</dd></div>
          </div>
        ))}
      </dl>
    </section>
  );
}

function HourStrip({ data }: { data: Snapshot }) {
  return (
    <Card title="Next 24 hours" hint="Temperature, chance of rain and wind for each hour">
      <ol className="scroll-thin flex gap-2 overflow-x-auto pb-2" tabIndex={0} aria-label="Hourly forecast">
        {data.forecast.map((f) => {
          const { Icon } = SKY[sky(f, localHour(f.t))];
          return (
            <li key={f.t} className="flex w-20 shrink-0 flex-col items-center gap-1.5 rounded-2xl bg-card-2 py-3">
              <span className="font-mono text-xs text-muted">{hour(f.t)}</span>
              <Icon className="size-6 text-primary" aria-hidden />
              <span className="font-mono text-lg font-semibold tabular-nums">{fmt(f.temperature_c)}°</span>
              <span className="flex items-center gap-1 text-xs text-muted"><Umbrella className="size-3" aria-hidden />{Math.round((f.rain_prob ?? 0) * 100)}%</span>
              <span className="flex items-center gap-1 text-xs text-muted"><WindArrow deg={f.wind_dir_deg} className="size-3" />{fmt(f.wind_speed_kmh)}</span>
            </li>
          );
        })}
      </ol>
    </Card>
  );
}

type Choice = Metric | "rain_prob";
const CHOICES: { value: Choice; label: string }[] = [
  { value: "temperature_c", label: "Temp" }, { value: "aqi", label: "AQI" }, { value: "rain_prob", label: "Rain chance" },
  { value: "precip_mm", label: "Rain mm" }, { value: "humidity_pct", label: "Humidity" }, { value: "uv_index", label: "UV" },
  { value: "wind_speed_kmh", label: "Wind" },
];

function Trend({ data }: { data: Snapshot }) {
  const [metric, setMetric] = useState<Choice>("temperature_c");
  const chance = metric === "rain_prob";
  const info = chance ? { label: "Chance of rain", unit: "%", digits: 0 } : METRICS[metric];
  const past: Point[] = chance ? [] : data.history.slice(-24).map((r) => ({ label: dayHour(r.t), observed: r[metric] }));
  const ahead: Point[] = data.forecast.map((r) => ({
    label: dayHour(r.t), forecast: chance ? (r.rain_prob ?? 0) * 100 : r[metric],
  }));
  const naive = metric === "aqi" && data.models_in_use.aqi === "naive";
  return (
    <Card title={`${info.label}${info.unit ? ` (${info.unit})` : ""}`}
      hint={chance ? "Forecast for the next 24 hours" : "Last 24 hours and the next 24 hours"}
      action={<Tabs label="Metric" value={metric} options={CHOICES} onChange={setMetric} />}>
      <ForecastChart data={[...past, ...ahead]} unit={info.unit} digits={info.digits} bars={chance}
        thresholds={metric === "aqi" ? [{ y: 101, label: "Unhealthy for sensitive groups" }, { y: 151, label: "Unhealthy" }] : []} />
      {!chance && (
        <p className="mt-3 flex flex-wrap gap-4 text-xs text-muted">
          <span className="flex items-center gap-2"><span className="h-0.5 w-6 bg-(--observed)" />Observed</span>
          <span className="flex items-center gap-2"><span className="w-6 border-t-2 border-dashed border-(--series)" />Forecast</span>
        </p>
      )}
      {naive && <p className="mt-2 text-xs text-muted">No trained model has beaten the baseline for air quality yet, so this forecast repeats the value from 24 hours earlier.</p>}
    </Card>
  );
}

function Metrics({ data }: { data: Snapshot }) {
  const cards: Metric[] = ["temperature_c", "aqi", "humidity_pct", "wind_speed_kmh", "uv_index", "precip_mm"];
  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-3">
      {cards.map((m) => {
        const { label, unit, digits } = METRICS[m];
        const values = data.forecast.map((f) => f[m] ?? 0);
        const total = values.reduce((a, b) => a + b, 0);
        return (
          <Card key={m} className="!p-4">
            <p className="text-sm text-muted">{label}</p>
            <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">
              {fmt(data.current[m], digits)} <span className="text-sm font-normal text-muted">{unit}</span>
            </p>
            <Sparkline values={values} />
            <p className="mt-2 text-xs text-muted">
              {m === "precip_mm"
                ? `Next 24 h total ${total.toFixed(1)} mm`
                : `Next 24 h: ${Math.min(...values).toFixed(digits)} to ${Math.max(...values).toFixed(digits)}`}
            </p>
          </Card>
        );
      })}
    </div>
  );
}

const bold = (text: string) => text.split("**").map((part, i) => (i % 2 ? <strong key={i}>{part}</strong> : part));

function Report({ data }: { data: Snapshot }) {
  if (!data.report) return null;
  const { headline, body, at, by } = data.report;
  return (
    <Card title="Weather report" action={<Badge><Newspaper className="size-3" aria-hidden />Written by an AI agent</Badge>}>
      <article className="max-w-3xl">
        <h3 className="text-xl font-bold leading-snug sm:text-2xl">{headline}</h3>
        {body.split(/\n\s*\n/).map((p, i) => <p key={i} className="mt-3 leading-relaxed">{bold(p)}</p>)}
        <p className="mt-4 text-xs text-muted">{dateTime(at)} · {by}</p>
      </article>
    </Card>
  );
}

const STEPS = [
  ["Collect", "Hourly readings from three free weather and air-quality sources"],
  ["Store", "Cleaned features synced daily to a Hopsworks Feature Store"],
  ["Predict", "Best of statistical, classical and deep-learning models for each metric"],
  ["Reason", "LangGraph agents raise alerts, write the report and watch for drift"],
  ["Retrain", "Daily, and automatically when drift is detected"],
];

export default function Home() {
  return (
    <WithData>
      {(data) => (
        <>
          <Hero data={data} />
          <HazardList hazards={data.hazards} audience="public" />
          <HourStrip data={data} />
          <Trend data={data} />
          <Metrics data={data} />
          <Report data={data} />
          <Card title="How this works">
            <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {STEPS.map(([name, text], i) => (
                <li key={name} className="rounded-2xl bg-card-2 p-3">
                  <p className="font-mono text-xs text-primary">0{i + 1}</p>
                  <p className="font-semibold">{name}</p>
                  <p className="mt-1 text-sm text-muted">{text}</p>
                </li>
              ))}
            </ol>
          </Card>
        </>
      )}
    </WithData>
  );
}
