import { useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import summary from "@/data/summary.json";

const { regression, classification, split } = summary.metrics;

type RegressionJob = keyof typeof regression;
type ClassificationJob = keyof typeof classification;
type Job = RegressionJob | ClassificationJob;

const JOBS: { key: Job; label: string; unit: string; kind: string }[] = [
  { key: "temperature", label: "Temperature", unit: "°C", kind: "Regression: guess a number" },
  { key: "humidity", label: "Humidity", unit: "points", kind: "Regression: guess a number" },
  { key: "wind_speed", label: "Wind speed", unit: "km/h", kind: "Regression: guess a number" },
  { key: "rain", label: "Rain or no rain", unit: "", kind: "Classification: pick a label" },
  { key: "condition", label: "Condition", unit: "", kind: "Classification: pick a label" },
];

const isRegression = (job: Job): job is RegressionJob => job in regression;
const isBaseline = (model: string) => model.startsWith("Baseline");
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

export function ModelSection() {
  const [job, setJob] = useState<Job>("temperature");
  const info = JOBS.find((j) => j.key === job);

  return (
    <section className="border-y bg-secondary/50">
      <div className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">The exam results</p>
        <h2 className="mt-1 font-display text-3xl font-semibold sm:text-4xl">How good are the models?</h2>
        <p className="mt-3 max-w-2xl text-muted-foreground">
          The models studied {split.train_rows.toLocaleString("en-US")} days ({split.train_start} to{" "}
          {split.train_end}). Then they were tested on {split.test_rows} later days ({split.test_start} to{" "}
          {split.test_end}) that they had never seen. Every score below comes from those test days.
        </p>

        <div className="mt-8 flex flex-wrap gap-2" role="tablist" aria-label="Prediction job">
          {JOBS.map((j) => (
            <button
              key={j.key}
              type="button"
              role="tab"
              aria-selected={job === j.key}
              onClick={() => setJob(j.key)}
              className={`rounded-full border px-4 py-1.5 text-sm font-medium transition-colors ${
                job === j.key ? "border-primary bg-primary text-primary-foreground" : "bg-card hover:bg-accent"
              }`}
            >
              {j.label}
            </button>
          ))}
        </div>

        <div className="mt-6 rounded-xl border bg-card p-5 sm:p-6">
          <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">{info?.kind}</p>
          {isRegression(job) ? (
            <RegressionReport job={job} unit={info?.unit ?? ""} />
          ) : (
            <ClassificationReport job={job} />
          )}
        </div>

        <div className="mt-6 grid gap-4 text-sm sm:grid-cols-2 lg:grid-cols-4">
          <Term name="MAE" text="Mean Absolute Error. The average size of the mistake. Lower is better." />
          <Term name="RMSE" text="Like MAE, but big mistakes count extra. MSE is this number squared. Lower is better." />
          <Term name="R²" text="How much of the ups and downs the model explains. 1 is perfect, 0 is useless." />
          <Term name="Accuracy" text="The share of days where the label guess was right. Higher is better." />
        </div>
      </div>
    </section>
  );
}

function RegressionReport({ job, unit }: { job: RegressionJob; unit: string }) {
  const { results, best } = regression[job];
  const bestRow = results.find((row) => row.model === best);
  const baseline = results.find((row) => row.model === "Baseline: same as today");
  const beats = bestRow && baseline ? bestRow.rmse < baseline.rmse : false;

  return (
    <>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[520px] text-left text-sm">
          <thead className="text-xs uppercase tracking-wider text-muted-foreground">
            <tr>
              <th className="py-2 pr-4">Model</th>
              <th className="py-2 pr-4 text-right">MAE</th>
              <th className="py-2 pr-4 text-right">MSE</th>
              <th className="py-2 pr-4 text-right">RMSE</th>
              <th className="py-2 text-right">R²</th>
            </tr>
          </thead>
          <tbody>
            {results.map((row) => (
              <tr key={row.model} className={`border-t ${row.model === best ? "font-semibold" : ""}`}>
                <td className="py-2.5 pr-4">
                  <span className={isBaseline(row.model) ? "text-muted-foreground" : ""}>{row.model}</span>
                  {row.model === best && <BestBadge />}
                </td>
                <td className="py-2.5 pr-4 text-right font-mono">{row.mae.toFixed(3)}</td>
                <td className="py-2.5 pr-4 text-right font-mono">{row.mse.toFixed(3)}</td>
                <td className="py-2.5 pr-4 text-right font-mono">{row.rmse.toFixed(3)}</td>
                <td className="py-2.5 text-right font-mono">{row.r2.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {bestRow && baseline && (
        <p className="mt-4 rounded-lg bg-muted p-4 text-sm leading-relaxed" data-testid="verdict">
          <strong>In plain words:</strong> {best} is wrong by {bestRow.mae} {unit} on an average day. The
          simplest possible guess, “tomorrow will be the same as today”, is wrong by {baseline.mae} {unit}.{" "}
          {beats
            ? "So the model is a little better than that simple guess when big mistakes are counted (lower RMSE), but not by much. Weather changes slowly from one day to the next, which makes the simple guess hard to beat."
            : "So the model does not beat that simple guess."}
        </p>
      )}

      {job === "temperature" && (
        <div className="mt-6">
          <h3 className="font-display text-lg font-semibold">Actual vs predicted on the test days</h3>
          <p className="mb-3 mt-1 text-xs text-muted-foreground">
            Dark line: what really happened. Orange line: what the model guessed one day earlier (°C).
          </p>
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={summary.testSeries} margin={{ left: -20, right: 8, top: 8 }}>
              <CartesianGrid stroke="var(--border)" vertical={false} />
              <XAxis dataKey="date" tick={{ fontSize: 12 }} stroke="var(--muted-foreground)" minTickGap={70} tickFormatter={(d: string) => d.slice(0, 7)} />
              <YAxis tick={{ fontSize: 12 }} stroke="var(--muted-foreground)" />
              <Tooltip contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 6, fontSize: 12 }} />
              <Line dataKey="actual" name="Actual" stroke="var(--primary)" strokeWidth={1.4} dot={false} isAnimationActive={false} />
              <Line dataKey="predicted" name="Predicted" stroke="var(--temp)" strokeWidth={1.4} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </>
  );
}

function ClassificationReport({ job }: { job: ClassificationJob }) {
  const { results, best, labels } = classification[job];
  const bestRow = results.find((row) => row.model === best);
  const baselines = results.filter((row) => isBaseline(row.model));
  const topBaseline = [...baselines].sort((a, b) => b.accuracy - a.accuracy)[0];
  const beats = bestRow && topBaseline ? bestRow.accuracy > topBaseline.accuracy : false;

  return (
    <>
      <ul className="mt-4 space-y-3">
        {results.map((row) => (
          <li key={row.model} className="grid grid-cols-[minmax(0,1fr)_4rem] items-center gap-x-4 gap-y-1 text-sm sm:grid-cols-[16rem_minmax(0,1fr)_4rem]">
            <span className={`min-w-0 ${row.model === best ? "font-semibold" : ""} ${isBaseline(row.model) ? "text-muted-foreground" : ""}`}>
              {row.model}
              {row.model === best && <BestBadge />}
            </span>
            <span className="order-last col-span-2 h-2.5 overflow-hidden rounded-full bg-muted sm:order-none sm:col-span-1">
              <span
                className={`block h-full rounded-full ${isBaseline(row.model) ? "bg-muted-foreground/50" : "bg-rain"}`}
                style={{ width: percent(row.accuracy) }}
              />
            </span>
            <span className="text-right font-mono">{percent(row.accuracy)}</span>
          </li>
        ))}
      </ul>

      {bestRow && topBaseline && (
        <p className="mt-5 rounded-lg bg-muted p-4 text-sm leading-relaxed" data-testid="verdict">
          <strong>In plain words:</strong> {best} picked the right label on {percent(bestRow.accuracy)} of
          the test days. The best simple guess ({topBaseline.model.replace("Baseline: ", "")}) was right on{" "}
          {percent(topBaseline.accuracy)}.{" "}
          {beats
            ? "So the model learned something useful, but the gain is small."
            : "So here the simple guess is actually better than our trained models. That is an honest and common result: with only five measurements from one place, the models cannot see what weather is on its way."}
        </p>
      )}

      {bestRow && (
        <div className="mt-6">
          <h3 className="font-display text-lg font-semibold">Confusion matrix for {best}</h3>
          <p className="mb-3 mt-1 text-xs text-muted-foreground">
            Each row is what really happened. Each column is what the model guessed. The diagonal holds
            the correct guesses; everything else is a mistake.
          </p>
          <div className="overflow-x-auto">
            <table className="border-separate border-spacing-1 text-center text-sm">
              <thead>
                <tr>
                  <th className="pr-2 text-right text-xs font-normal text-muted-foreground">actual ↓ / guessed →</th>
                  {labels.map((label) => (
                    <th key={label} className="px-2 text-xs font-medium">{label}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {bestRow.confusion_matrix.map((row, i) => {
                  const total = row.reduce((a, b) => a + b, 0) || 1;
                  return (
                    <tr key={labels[i]}>
                      <th className="pr-2 text-right text-xs font-medium">{labels[i]}</th>
                      {row.map((count, j) => (
                        <td
                          key={j}
                          className={`min-w-16 rounded px-3 py-3 font-mono ${i === j ? "ring-1 ring-primary/40" : ""}`}
                          style={{
                            background: `color-mix(in oklab, var(--rain) ${Math.round((count / total) * 85)}%, var(--card))`,
                            color: count / total > 0.5 ? "white" : "var(--foreground)",
                          }}
                        >
                          {count}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}

function BestBadge() {
  return (
    <span className="ml-2 rounded-full bg-sun/30 px-2 py-0.5 align-middle text-[10px] font-semibold uppercase tracking-wider">
      Best model
    </span>
  );
}

function Term({ name, text }: { name: string; text: string }) {
  return (
    <div className="rounded-lg border bg-card p-4">
      <p className="font-mono text-sm font-medium">{name}</p>
      <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{text}</p>
    </div>
  );
}
