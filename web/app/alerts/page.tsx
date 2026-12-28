"use client";
import { Bell, Bot, Newspaper, Radar } from "lucide-react";
import { useState } from "react";
import { Card, Empty, HazardList, PageTitle, Table, Tabs, WithData } from "@/components/ui";
import { dateTime, type Audience } from "@/lib/data";

const AUDIENCES: { value: Audience; label: string }[] = [
  { value: "public", label: "General public" }, { value: "sensitive", label: "Sensitive groups" },
  { value: "outdoor", label: "Outdoor workers" },
];
const ICONS = { report: Newspaper, alert: Bell, drift: Radar, training: Bot };
const RULES = [
  ["Air quality (AQI)", "101+", "151+", "201+"], ["Temperature", "≥38 or ≤5 °C", "≥42 or ≤2 °C", "≥45 or ≤0 °C"],
  ["Rain", "chance ≥70%", "≥7.6 mm/h or ≥30 mm/day", "≥50 mm/day"], ["Humidity", "≥85% when hot, or ≤20%", "heat index ≥41 °C", "heat index ≥54 °C"],
  ["UV index", "6+", "8+", "11+"], ["Wind", "≥39 km/h", "≥50 km/h", "≥62 km/h"],
];

export default function Alerts() {
  const [audience, setAudience] = useState<Audience>("public");
  return (
    <WithData>
      {(data) => (
        <>
          <PageTitle title="Alerts and agent activity"
            sub="Fixed safety rules decide when there is a hazard. A language model only writes the message, one version for each audience." />
          <Tabs label="Audience" value={audience} options={AUDIENCES} onChange={setAudience} />
          <HazardList hazards={data.hazards} audience={audience} />
          <Card title="Agent timeline" hint="What the agents have done recently (Karachi time)">
            {data.events.length ? (
              <ol className="scroll-thin max-h-96 overflow-auto">
                {data.events.map((e, i) => {
                  const Icon = ICONS[e.kind];
                  return (
                    <li key={i} className="flex gap-3 border-b border-line/60 py-3 last:border-0">
                      <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-card-2 text-primary"><Icon className="size-4" aria-hidden /></span>
                      <div className="min-w-0">
                        <p className="text-sm font-semibold">{e.agent} agent <span className="ml-1 font-mono text-xs font-normal text-muted">{dateTime(e.at)}</span></p>
                        <p className="text-sm text-muted">{e.text}</p>
                      </div>
                    </li>
                  );
                })}
              </ol>
            ) : <Empty>Nothing logged yet.</Empty>}
          </Card>
          <Card title="Alert rules">
            <Table rows={RULES} empty="" columns={["Hazard", "Advisory", "Warning", "Severe"].map((head, i) => ({ head, cell: (r: string[]) => r[i] }))} />
          </Card>
        </>
      )}
    </WithData>
  );
}
