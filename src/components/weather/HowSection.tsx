const STEPS = [
  { title: "Collect", text: "Download years of real daily weather for one city as a CSV file." },
  { title: "Clean", text: "Fix missing days and impossible values, like 140% humidity." },
  { title: "Learn", text: "Show each model today's weather and what really happened the next day, thousands of times." },
  { title: "Test", text: "Score the models on the newest days, which they were never shown." },
  { title: "Predict", text: "Give the best models today's weather and read their estimate for tomorrow." },
];

const LIMITS = [
  "It knows one city only. Its estimates mean nothing for other places.",
  "It sees five measurements. It cannot see clouds, storms or winds that are on their way.",
  "It looks one day ahead, not a week.",
  "It mostly learned that tomorrow looks like today, so it misses sudden changes, which are the days that matter most.",
];

export function HowSection() {
  return (
    <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
      <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">Behind the scenes</p>
      <h2 className="mt-1 font-display text-3xl font-semibold sm:text-4xl">How it works</h2>

      <ol className="mt-8 grid gap-px overflow-hidden rounded-xl border bg-border sm:grid-cols-2 lg:grid-cols-5">
        {STEPS.map((step, i) => (
          <li key={step.title} className="bg-card p-5">
            <p className="font-mono text-xs text-muted-foreground">0{i + 1}</p>
            <h3 className="mt-1 font-display text-xl font-semibold">{step.title}</h3>
            <p className="mt-2 text-sm leading-relaxed text-muted-foreground">{step.text}</p>
          </li>
        ))}
      </ol>

      <div className="mt-8 grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border bg-card p-6">
          <h3 className="font-display text-xl font-semibold">This project vs a real forecast</h3>
          <dl className="mt-4 space-y-4 text-sm leading-relaxed">
            <div>
              <dt className="font-semibold">This project: learning from history</dt>
              <dd className="mt-1 text-muted-foreground">
                The models look for patterns in past days at one spot. It is like guessing tomorrow from
                a diary of old weather.
              </dd>
            </div>
            <div>
              <dt className="font-semibold">Real forecasts: measuring and simulating</dt>
              <dd className="mt-1 text-muted-foreground">
                Weather services measure the air right now with satellites, radar, weather balloons and
                thousands of stations. Supercomputers then use the laws of physics to work out how that
                air will move. That is why they can warn about a storm that has no match in the diary.
              </dd>
            </div>
          </dl>
        </div>

        <div className="rounded-xl border bg-card p-6">
          <h3 className="font-display text-xl font-semibold">Limits you should know</h3>
          <ul className="mt-4 space-y-3 text-sm leading-relaxed text-muted-foreground">
            {LIMITS.map((limit) => (
              <li key={limit} className="grid grid-cols-[auto_minmax(0,1fr)] gap-3">
                <span className="mt-2 size-1.5 rounded-full bg-temp" />
                {limit}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </section>
  );
}
