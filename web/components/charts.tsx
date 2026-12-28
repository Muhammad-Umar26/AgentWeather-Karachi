"use client";
/* One axis per chart; observed = solid grey, forecast = dashed blue (told apart without colour too). */
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip,
  XAxis, YAxis,
} from "recharts";

const axis = { tick: { fill: "var(--muted)", fontSize: 12 }, tickLine: false, axisLine: false } as const;
const tooltip = {
  contentStyle: { background: "var(--card)", border: "1px solid var(--line)", borderRadius: 12, color: "var(--fg)", fontSize: 13 },
  labelStyle: { color: "var(--muted)" },
  itemStyle: { color: "var(--fg)" },
  cursor: { stroke: "var(--muted)", strokeDasharray: "3 3", fill: "var(--card-2)" },
} as const;
const grid = <CartesianGrid stroke="var(--line)" vertical={false} />;

export type Point = { label: string; observed?: number | null; forecast?: number | null };

export function ForecastChart({ data, unit, digits, bars = false, thresholds = [] }: {
  data: Point[]; unit: string; digits: number; bars?: boolean; thresholds?: { y: number; label: string }[];
}) {
  const value = (v: unknown) => `${Number(v).toFixed(digits)} ${unit}`.trim();
  const peak = Math.max(...data.map((d) => d.forecast ?? d.observed ?? 0));
  return (
    <div className="h-64 w-full sm:h-80">
      <ResponsiveContainer>
        <ComposedChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
          {grid}
          <XAxis dataKey="label" {...axis} minTickGap={28} />
          <YAxis {...axis} width={52} domain={bars ? [0, "auto"] : ["auto", "auto"]} />
          <Tooltip {...tooltip} formatter={value} />
          {thresholds.filter((t) => t.y <= peak * 1.25).map((t) => (
            <ReferenceLine key={t.y} y={t.y} stroke="var(--muted)" strokeDasharray="2 4"
              label={{ value: t.label, position: "insideTopLeft", fill: "var(--muted)", fontSize: 11 }} />
          ))}
          {bars ? (
            <>
              <Bar isAnimationActive={false} dataKey="observed" name="Observed" fill="var(--observed)" radius={[4, 4, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="forecast" name="Forecast" fill="var(--series)" radius={[4, 4, 0, 0]} />
            </>
          ) : (
            <>
              <Line dataKey="observed" name="Observed" stroke="var(--observed)" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line dataKey="forecast" name="Forecast" stroke="var(--series)" strokeWidth={2.5} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
            </>
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export function Sparkline({ values }: { values: (number | null)[] }) {
  return (
    <div className="h-12 w-full" aria-hidden>
      <ResponsiveContainer>
        <AreaChart data={values.map((v, i) => ({ i, v }))} margin={{ top: 2, bottom: 0, left: 0, right: 0 }}>
          <YAxis hide domain={["dataMin", "dataMax"]} />
          <Area dataKey="v" stroke="var(--series)" strokeWidth={2} fill="var(--series)" fillOpacity={0.12} isAnimationActive={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

export function SimpleBars({ data, name, digits = 1, height = 240 }: {
  data: { label: string; value: number }[]; name: string; digits?: number; height?: number;
}) {
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
          {grid}
          <XAxis dataKey="label" {...axis} minTickGap={8} />
          <YAxis {...axis} width={52} />
          <Tooltip {...tooltip} formatter={(v) => [Number(v).toFixed(digits), name]} />
          <Bar isAnimationActive={false} dataKey="value" fill="var(--series)" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Horizontal bars with the category names beside them; `highlight` picks out one row. */
export function RankBars({ data, name, digits = 2, highlight }: {
  data: { label: string; value: number }[]; name: string; digits?: number; highlight?: string;
}) {
  return (
    <div style={{ height: Math.max(180, data.length * 34 + 30) }} className="w-full">
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="var(--line)" horizontal={false} />
          <XAxis type="number" {...axis} />
          <YAxis type="category" dataKey="label" {...axis} width={138} interval={0} />
          <Tooltip {...tooltip} formatter={(v) => [Number(v).toFixed(digits), name]} />
          <Bar isAnimationActive={false} dataKey="value" radius={[0, 4, 4, 0]} barSize={18}>
            {data.map((d) => <Cell key={d.label} fill={!highlight || d.label === highlight ? "var(--series)" : "var(--observed)"} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
