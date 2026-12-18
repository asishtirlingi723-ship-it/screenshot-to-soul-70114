import { useQuery } from "@tanstack/react-query";
import { Cloud, CloudDrizzle, CloudRain, Droplets, Sun, Thermometer, Wind } from "lucide-react";
import { useMemo, useState, type ComponentType } from "react";

import summary from "@/data/summary.json";
import { predictTomorrow, type ModelBundle, type WeatherInput } from "@/lib/predict";

type NumberField = "temperature" | "humidity" | "pressure" | "windSpeed" | "rainfall";

const FIELDS: {
  key: NumberField;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  seen: [number, number];
}[] = [
  { key: "temperature", label: "Temperature", unit: "°C", min: -5, max: 50, step: 0.5, seen: [6.8, 39.3] },
  { key: "humidity", label: "Humidity", unit: "%", min: 0, max: 100, step: 1, seen: [10, 96] },
  { key: "pressure", label: "Pressure", unit: "hPa", min: 955, max: 1010, step: 0.5, seen: [967.1, 998.2] },
  { key: "windSpeed", label: "Wind speed", unit: "km/h", min: 0, max: 40, step: 0.5, seen: [2, 24.3] },
  { key: "rainfall", label: "Rainfall today", unit: "mm", min: 0, max: 130, step: 0.5, seen: [0, 122.7] },
];

const PRESETS: { name: string; input: WeatherInput }[] = [
  {
    name: "Last day in the data",
    input: {
      date: summary.latest.date,
      temperature: summary.latest.temperature,
      humidity: summary.latest.humidity,
      pressure: summary.latest.pressure,
      windSpeed: summary.latest.wind_speed,
      rainfall: summary.latest.rainfall,
    },
  },
  {
    name: "Monsoon day",
    input: { date: "2025-07-15", temperature: 31, humidity: 78, pressure: 975, windSpeed: 9, rainfall: 6 },
  },
  {
    name: "Hot dry day",
    input: { date: "2025-05-20", temperature: 36, humidity: 22, pressure: 976.5, windSpeed: 14, rainfall: 0 },
  },
  {
    name: "Winter morning",
    input: { date: "2025-01-05", temperature: 12.5, humidity: 85, pressure: 992, windSpeed: 5.5, rainfall: 0 },
  },
];

const ICONS: Record<string, ComponentType<{ className?: string }>> = {
  Sunny: Sun,
  Cloudy: Cloud,
  Drizzle: CloudDrizzle,
  Rainy: CloudRain,
};

const reg = summary.metrics.regression;
const cls = summary.metrics.classification;
const bestRow = <T extends { model: string }>(job: { best: string; results: T[] }) =>
  job.results.find((row) => row.model === job.best);

const tempMae = bestRow(reg.temperature)?.mae ?? 0;
const humidityMae = bestRow(reg.humidity)?.mae ?? 0;
const windMae = bestRow(reg.wind_speed)?.mae ?? 0;
const rainAccuracy = bestRow(cls.rain)?.accuracy ?? 0;
const conditionAccuracy = bestRow(cls.condition)?.accuracy ?? 0;

async function loadModels(): Promise<ModelBundle> {
  const response = await fetch("/models.json");
  if (!response.ok) throw new Error("The models could not be loaded");
  return (await response.json()) as ModelBundle;
}

export function PredictPanel() {
  const first = PRESETS[0];
  const [input, setInput] = useState<WeatherInput>(
    first ? first.input : { date: "2025-01-01", temperature: 20, humidity: 60, pressure: 985, windSpeed: 8, rainfall: 0 },
  );
  const models = useQuery({ queryKey: ["models"], queryFn: loadModels, staleTime: Infinity });
  const result = useMemo(
    () => (models.data ? predictTomorrow(models.data, input) : null),
    [models.data, input],
  );

  const Icon = (result && ICONS[result.condition]) || Cloud;
  const change = result ? result.temperature - input.temperature : 0;

  return (
    <div className="grid overflow-hidden rounded-xl border bg-card shadow-xl lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
      <form className="space-y-5 p-6 sm:p-8" onSubmit={(event) => event.preventDefault()}>
        <div>
          <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">Step 1</p>
          <h2 className="font-display text-2xl font-semibold">Enter today's weather</h2>
        </div>

        <div className="flex flex-wrap gap-2">
          {PRESETS.map((preset) => (
            <button
              key={preset.name}
              type="button"
              onClick={() => setInput(preset.input)}
              className="rounded-full border px-3 py-1 text-xs font-medium transition-colors hover:bg-accent"
            >
              {preset.name}
            </button>
          ))}
        </div>

        <div>
          <label htmlFor="date" className="text-sm font-medium">
            Date
          </label>
          <input
            id="date"
            type="date"
            value={input.date}
            onChange={(event) => {
              if (event.target.value) setInput({ ...input, date: event.target.value });
            }}
            className="mt-1 block w-full rounded-md border border-input bg-background px-3 py-2 font-mono text-sm"
          />
          <p className="mt-1 text-xs text-muted-foreground">The date tells the models which season it is.</p>
        </div>

        {FIELDS.map((field) => {
          const value = input[field.key];
          const outside = value < field.seen[0] || value > field.seen[1];
          return (
            <div key={field.key}>
              <div className="flex items-center justify-between gap-3">
                <label htmlFor={field.key} className="text-sm font-medium">
                  {field.label}
                </label>
                <div className="flex items-center gap-1.5">
                  <input
                    id={field.key}
                    type="number"
                    min={field.min}
                    max={field.max}
                    step={field.step}
                    value={value}
                    onChange={(event) => {
                      const next = Number(event.target.value);
                      if (event.target.value !== "" && Number.isFinite(next)) {
                        setInput({ ...input, [field.key]: Math.min(Math.max(next, field.min), field.max) });
                      }
                    }}
                    className="w-20 rounded-md border border-input bg-background px-2 py-1 text-right font-mono text-sm"
                  />
                  <span className="w-9 text-xs text-muted-foreground">{field.unit}</span>
                </div>
              </div>
              <input
                type="range"
                aria-label={`${field.label} slider`}
                min={field.min}
                max={field.max}
                step={field.step}
                value={value}
                onChange={(event) => setInput({ ...input, [field.key]: Number(event.target.value) })}
                className="mt-2 w-full accent-primary"
              />
              {outside && (
                <p className="text-xs text-temp">
                  Outside what the models studied ({field.seen[0]} to {field.seen[1]} {field.unit}), so
                  the estimate is less trustworthy.
                </p>
              )}
            </div>
          );
        })}
      </form>

      <div className="isobars bg-ink p-6 text-ink-foreground sm:p-8" aria-live="polite">
        <p className="font-mono text-xs uppercase tracking-widest opacity-70">Step 2</p>
        <h2 className="font-display text-2xl font-semibold">The models' estimate for tomorrow</h2>

        {models.isError && (
          <p className="mt-6 text-sm">The models could not be loaded. Please reload the page.</p>
        )}
        {!result && !models.isError && <p className="mt-6 text-sm opacity-70">Loading the models…</p>}

        {result && (
          <div data-testid="prediction">
            <div className="mt-6 flex items-center gap-4">
              <Icon className="size-16 shrink-0 text-sun" />
              <div className="min-w-0">
                <p className="font-display text-5xl font-semibold" data-testid="condition">
                  {result.condition}
                </p>
                <p className="mt-1 text-sm opacity-75">
                  {result.conditionChances
                    .map((c) => `${c.label} ${Math.round(c.chance * 100)}%`)
                    .join(" · ")}
                </p>
              </div>
            </div>

            <div className="mt-8 grid grid-cols-2 gap-px overflow-hidden rounded-lg bg-ink-foreground/15">
              <Stat
                icon={Thermometer}
                label="Temperature"
                value={`${result.temperature.toFixed(1)} °C`}
                note={`${change >= 0 ? "+" : ""}${change.toFixed(1)} °C vs today · usually off by ${tempMae.toFixed(1)} °C`}
                testId="temperature"
              />
              <Stat
                icon={Droplets}
                label="Humidity"
                value={`${result.humidity} %`}
                note={`usually off by ${humidityMae.toFixed(1)} points`}
                testId="humidity"
              />
              <Stat
                icon={Wind}
                label="Wind speed"
                value={`${result.windSpeed.toFixed(1)} km/h`}
                note={`usually off by ${windMae.toFixed(1)} km/h`}
                testId="wind"
              />
              <Stat
                icon={CloudRain}
                label="Chance of rain"
                value={`${result.rainProbability} %`}
                note={`rain / no rain was right ${Math.round(rainAccuracy * 100)}% of test days`}
                testId="rain"
              />
            </div>

            <div className="mt-5">
              <div className="h-2 overflow-hidden rounded-full bg-ink-foreground/15">
                <div
                  className="h-full rounded-full bg-sun transition-all"
                  style={{ width: `${result.rainProbability}%` }}
                />
              </div>
              <p className="mt-2 text-xs opacity-70">Chance of at least 1 mm of rain tomorrow.</p>
            </div>

            <p className="mt-6 border-t border-ink-foreground/15 pt-4 text-xs leading-relaxed opacity-75">
              An estimate from past patterns in {summary.city}, not a real forecast. The condition
              guess was right on only {Math.round(conditionAccuracy * 100)}% of test days.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

function Stat({
  icon: Icon,
  label,
  value,
  note,
  testId,
}: {
  icon: ComponentType<{ className?: string }>;
  label: string;
  value: string;
  note: string;
  testId: string;
}) {
  return (
    <div className="bg-ink p-4">
      <p className="flex items-center gap-1.5 text-xs uppercase tracking-wider opacity-70">
        <Icon className="size-3.5" />
        {label}
      </p>
      <p className="mt-1 font-mono text-2xl font-medium" data-testid={testId}>
        {value}
      </p>
      <p className="mt-1 text-xs opacity-65">{note}</p>
    </div>
  );
}
