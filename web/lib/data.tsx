"use client";
/* The published snapshot: types, loading and formatting. */
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";

export type Metric = "temperature_c" | "humidity_pct" | "precip_mm" | "uv_index" | "wind_speed_kmh" | "aqi";
export type Reading = { t: string; rain_prob?: number | null; wind_dir_deg: number | null } & Record<Metric, number | null>;
export type Audience = "public" | "sensitive" | "outdoor";
export type Hazard = {
  hazard: string; severity: number; level: "advisory" | "warning" | "severe"; value: number; unit: string;
  when: string; rule_text: string; messages: Record<Audience, string>; generated_by: string;
};
export type Score = { target: string; model: string; family: string; rmse: number; mae: number; r2: number; version?: number };
export type Call = {
  timestamp: string; agent: string; provider: string; model: string; status: string; latency_ms: number;
  error?: string; prompt?: string; response_text?: string;
};
export type Snapshot = {
  city: string; generated_at: string; observed_at: string; issued_at: string;
  current: Omit<Reading, "t">; history: Reading[]; forecast: Reading[];
  models_in_use: Record<string, string>;
  hazards: Hazard[];
  report: { headline: string; body: string; at: string; trigger: string; by: string } | null;
  events: { at: string; kind: "report" | "alert" | "drift" | "training"; agent: string; text: string }[];
  models: {
    champions: Score[]; automated: Score[]; comparison: Score[];
    wind_direction: { model: number; naive: number } | null;
    shap: Record<string, { feature: string; value: number }[]>;
  };
  eda: {
    from: string; to: string; rows: number;
    summary: ({ metric: Metric } & Record<"count" | "mean" | "std" | "min" | "p25" | "p50" | "p75" | "max", number>)[];
    monthly: ({ month: number } & Record<Metric, number>)[];
    hourly: ({ hour: number } & Record<Metric, number>)[];
    histograms: Partial<Record<Metric, { x: number; count: number }[]>>;
    correlation: { labels: Metric[]; matrix: number[][] };
    aqi_categories: { name: string; share: number }[];
  } | null;
  monitoring: {
    drift: { timestamp: string; drift_type: string; metric: string; score: number; threshold: number; drifted: boolean; action_taken: string; detail: string }[];
    drift_total: number; drift_events: number;
    live_error: { metric: string; live_mae: number; hours: number; validation_mae: number | null }[];
    llm: { calls: number; success_rate: number | null; median_latency_ms: number | null; failed: Call[]; recent: Call[] };
  };
};

const PUBLISHED = "https://raw.githubusercontent.com/Muhammad-Umar26/AgentWeather-Karachi/data/dashboard.json";
const URL_ = process.env.NEXT_PUBLIC_DATA_URL ?? (process.env.NODE_ENV === "production" ? PUBLISHED : "/dashboard.json");

type State = { data: Snapshot | null; error: string | null; reload: () => void };
const Context = createContext<State>({ data: null, error: null, reload: () => {} });
export const useSnapshot = () => useContext(Context);

export function DataProvider({ children }: { children: ReactNode }) {
  const [data, setData] = useState<Snapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const reload = useCallback(() => {
    fetch(URL_, { cache: "no-cache" })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((json: Snapshot) => { setData(json); setError(null); })
      .catch((e: Error) => setError(e.message));
  }, []);
  useEffect(() => {
    reload();
    const timer = setInterval(reload, 5 * 60 * 1000);
    return () => clearInterval(timer);
  }, [reload]);
  return <Context.Provider value={{ data, error, reload }}>{children}</Context.Provider>;
}

/* ---------- formatting (all times in Karachi) ---------- */
const formatter = (options: Intl.DateTimeFormatOptions) =>
  new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Karachi", ...options });
const HOUR = formatter({ hour: "2-digit", minute: "2-digit" });
const DAY_HOUR = formatter({ weekday: "short", hour: "2-digit", minute: "2-digit" });
const DATE_TIME = formatter({ day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
const MONTH_YEAR = formatter({ month: "short", year: "numeric" });
export const hour = (t: string) => HOUR.format(new Date(t));
export const dayHour = (t: string) => DAY_HOUR.format(new Date(t));
export const dateTime = (t: string) => DATE_TIME.format(new Date(t));
export const monthYear = (t: string) => MONTH_YEAR.format(new Date(t));
export const localHour = (t: string) => Number(HOUR.format(new Date(t)).slice(0, 2));
export const fmt = (v: number | null | undefined, digits = 0) => (v === null || v === undefined ? "–" : v.toFixed(digits));

export const METRICS: Record<Metric, { label: string; short: string; unit: string; digits: number }> = {
  temperature_c: { label: "Temperature", short: "Temp", unit: "°C", digits: 1 },
  aqi: { label: "Air quality (US AQI)", short: "AQI", unit: "", digits: 0 },
  precip_mm: { label: "Precipitation", short: "Rain", unit: "mm", digits: 1 },
  humidity_pct: { label: "Humidity", short: "Humidity", unit: "%", digits: 0 },
  uv_index: { label: "UV index", short: "UV", unit: "", digits: 1 },
  wind_speed_kmh: { label: "Wind speed", short: "Wind", unit: "km/h", digits: 0 },
};
export const TARGET_LABEL: Record<string, string> = {
  temperature_c: "Temperature", humidity_pct: "Humidity", precip_mm: "Rain amount", rain_prob: "Rain probability",
  uv_index: "UV index", wind_speed_kmh: "Wind speed", wind_u: "Wind (east–west)", wind_v: "Wind (north–south)", aqi: "Air quality",
};

const POINTS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
export const compass = (deg: number | null) => (deg === null ? "" : POINTS[Math.floor((deg + 22.5) / 45) % 8]);

export function aqiBand(v: number) {
  const bands = [
    { max: 50, name: "Good", tone: "good" }, { max: 100, name: "Moderate", tone: "warn" },
    { max: 150, name: "Unhealthy for sensitive groups", tone: "bad" }, { max: 200, name: "Unhealthy", tone: "severe" },
    { max: 300, name: "Very unhealthy", tone: "severe" }, { max: 500, name: "Hazardous", tone: "severe" },
  ] as const;
  return bands.find((b) => v <= b.max) ?? bands[bands.length - 1];
}
