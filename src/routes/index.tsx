import { createFileRoute } from "@tanstack/react-router";

import { DataSection } from "@/components/weather/DataSection";
import { HowSection } from "@/components/weather/HowSection";
import { ModelSection } from "@/components/weather/ModelSection";
import { PredictPanel } from "@/components/weather/PredictPanel";
import summary from "@/data/summary.json";

const TITLE = "SkyLearn — Estimate tomorrow's weather with machine learning";
const DESCRIPTION =
  "Enter today's weather and five models trained on 11 years of real New Delhi data estimate tomorrow's temperature, humidity, wind, rain and condition.";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: TITLE },
      { name: "description", content: DESCRIPTION },
      { property: "og:title", content: TITLE },
      { property: "og:description", content: DESCRIPTION },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

function Index() {
  return (
    <main>
      <header className="isobars bg-ink pb-40 text-ink-foreground">
        <div className="mx-auto max-w-6xl px-4 pt-8 sm:px-6">
          <p className="flex items-center gap-2 font-display text-xl font-semibold">
            <img src="/favicon.svg" alt="" className="size-7 rounded-md" />
            SkyLearn
          </p>
          <h1 className="mt-14 max-w-3xl font-display text-4xl font-semibold leading-tight sm:text-6xl">
            Can a computer learn tomorrow's weather from yesterday's?
          </h1>
          <p className="mt-5 max-w-2xl text-lg opacity-80">
            Five machine learning models studied {summary.rows.toLocaleString("en-US")} days of real
            weather in {summary.city}. Give them today's readings and see what they expect tomorrow, and
            how often they are right.
          </p>
          <p className="mt-6 inline-block rounded-md border border-ink-foreground/25 px-3 py-2 text-sm opacity-90">
            A learning project. It guesses from past patterns and is not a real weather forecast.
          </p>
        </div>
      </header>

      <div className="mx-auto -mt-28 max-w-6xl px-4 sm:px-6">
        <PredictPanel />
      </div>

      <DataSection />
      <ModelSection />
      <HowSection />

      <footer className="border-t py-8 text-center text-xs text-muted-foreground">
        SkyLearn · Weather data by Open-Meteo.com (CC BY 4.0) · Models trained with Python and scikit-learn
      </footer>
    </main>
  );
}
