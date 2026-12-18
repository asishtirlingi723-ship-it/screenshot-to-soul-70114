import type { ReactNode } from "react";
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import summary from "@/data/summary.json";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const monthly = summary.monthly.map((row) => ({ ...row, name: MONTHS[row.month - 1] ?? "" }));

const COLUMN_NAMES: Record<string, string> = {
  temperature: "Temperature",
  humidity: "Humidity",
  pressure: "Pressure",
  wind_speed: "Wind",
  rainfall: "Rainfall",
};

const conditions = Object.entries(summary.conditionCounts).sort((a, b) => b[1] - a[1]);
const maxCondition = Math.max(...conditions.map(([, count]) => count));

const tooltipStyle = {
  background: "var(--card)",
  border: "1px solid var(--border)",
  borderRadius: 6,
  fontSize: 12,
};

export function DataSection() {
  return (
    <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
      <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">The dataset</p>
      <h2 className="mt-1 font-display text-3xl font-semibold sm:text-4xl">What the models studied</h2>
      <p className="mt-3 max-w-2xl text-muted-foreground">
        {summary.rows.toLocaleString("en-US")} days of real weather in {summary.city}, from{" "}
        {summary.start.slice(0, 4)} to {summary.end.slice(0, 4)}. Each row is one day. Looking at the
        data before training is called exploratory data analysis (EDA).
      </p>

      <div className="mt-8 grid gap-6 lg:grid-cols-2">
        <Card title="A typical year" note="Line: average temperature (°C). Bars: average rain per day (mm).">
          <ResponsiveContainer width="100%" height={260}>
            <ComposedChart data={monthly} margin={{ left: -20, right: -20, top: 8 }}>
              <CartesianGrid stroke="var(--border)" vertical={false} />
              <XAxis dataKey="name" tick={{ fontSize: 12 }} stroke="var(--muted-foreground)" />
              <YAxis yAxisId="t" tick={{ fontSize: 12 }} stroke="var(--muted-foreground)" />
              <YAxis yAxisId="r" orientation="right" tick={{ fontSize: 12 }} stroke="var(--muted-foreground)" />
              <Tooltip contentStyle={tooltipStyle} />
              <Bar yAxisId="r" dataKey="rainfall" name="Rain (mm/day)" fill="var(--rain)" radius={[3, 3, 0, 0]} isAnimationActive={false} />
              <Line yAxisId="t" dataKey="temperature" name="Temperature (°C)" stroke="var(--temp)" strokeWidth={2.5} dot={false} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </Card>

        <Card title="Eleven years of temperature" note="Average temperature of every month (°C). The same wave repeats each year.">
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={summary.monthlySeries} margin={{ left: -20, right: 8, top: 8 }}>
              <CartesianGrid stroke="var(--border)" vertical={false} />
              <XAxis dataKey="date" tick={{ fontSize: 12 }} stroke="var(--muted-foreground)" minTickGap={50} tickFormatter={(d: string) => d.slice(0, 4)} />
              <YAxis tick={{ fontSize: 12 }} stroke="var(--muted-foreground)" />
              <Tooltip contentStyle={tooltipStyle} />
              <Line dataKey="temperature" name="Temperature (°C)" stroke="var(--temp)" strokeWidth={1.8} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </Card>

        <Card title="Days of each condition" note="How often each label appears in the data.">
          <ul className="space-y-3">
            {conditions.map(([label, count]) => (
              <li key={label} className="grid grid-cols-[4.5rem_minmax(0,1fr)_3rem] items-center gap-3 text-sm">
                <span>{label}</span>
                <span className="h-3 overflow-hidden rounded-full bg-muted">
                  <span className="block h-full rounded-full bg-primary" style={{ width: `${(count / maxCondition) * 100}%` }} />
                </span>
                <span className="text-right font-mono text-xs">{count}</span>
              </li>
            ))}
          </ul>
        </Card>

        <Card
          title="Which measurements move together"
          note="Correlation: +1 means they rise together, −1 means one rises as the other falls, 0 means no link."
        >
          <div className="overflow-x-auto">
            <table className="w-full border-separate border-spacing-1 text-center text-xs">
              <thead>
                <tr>
                  <th />
                  {summary.correlation.labels.map((label) => (
                    <th key={label} className="font-medium text-muted-foreground">
                      {COLUMN_NAMES[label] ?? label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {summary.correlation.values.map((row, i) => (
                  <tr key={summary.correlation.labels[i]}>
                    <th className="pr-1 text-right font-medium text-muted-foreground">
                      {COLUMN_NAMES[summary.correlation.labels[i] ?? ""]}
                    </th>
                    {row.map((value, j) => (
                      <td
                        key={j}
                        className="rounded px-1 py-2.5 font-mono"
                        style={{
                          background: `color-mix(in oklab, var(${value >= 0 ? "--temp" : "--rain"}) ${Math.round(Math.abs(value) * 75)}%, var(--card))`,
                          color: Math.abs(value) > 0.55 ? "white" : "var(--foreground)",
                        }}
                      >
                        {value.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      <div className="mt-6 rounded-xl border bg-card p-5">
        <h3 className="font-display text-lg font-semibold">The first five rows</h3>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[640px] text-left text-sm">
            <thead className="text-xs uppercase tracking-wider text-muted-foreground">
              <tr>
                <th className="py-2 pr-4">date</th>
                <th className="py-2 pr-4">temperature (°C)</th>
                <th className="py-2 pr-4">humidity (%)</th>
                <th className="py-2 pr-4">pressure (hPa)</th>
                <th className="py-2 pr-4">wind_speed (km/h)</th>
                <th className="py-2 pr-4">rainfall (mm)</th>
                <th className="py-2">condition</th>
              </tr>
            </thead>
            <tbody className="font-mono text-xs">
              {summary.sampleRows.map((row) => (
                <tr key={row.date} className="border-t">
                  <td className="py-2 pr-4">{row.date}</td>
                  <td className="py-2 pr-4">{row.temperature}</td>
                  <td className="py-2 pr-4">{row.humidity}</td>
                  <td className="py-2 pr-4">{row.pressure}</td>
                  <td className="py-2 pr-4">{row.wind_speed}</td>
                  <td className="py-2 pr-4">{row.rainfall}</td>
                  <td className="py-2">{row.condition}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-muted-foreground">
          Weather data by{" "}
          <a className="underline" href="https://open-meteo.com/" target="_blank" rel="noreferrer">
            Open-Meteo.com
          </a>{" "}
          (CC BY 4.0). Column names were shortened and a condition label was added.
        </p>
      </div>
    </section>
  );
}

function Card({ title, note, children }: { title: string; note: string; children: ReactNode }) {
  return (
    <div className="rounded-xl border bg-card p-5">
      <h3 className="font-display text-lg font-semibold">{title}</h3>
      <p className="mb-4 mt-1 text-xs text-muted-foreground">{note}</p>
      {children}
    </div>
  );
}
