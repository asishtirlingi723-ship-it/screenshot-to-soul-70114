import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { dayOfYear, predictTomorrow, type ModelBundle, type WeatherInput } from "@/lib/predict";
import cases from "./fixtures/predictions.json";

// The fixture holds answers produced by the Python project (prediction.py)
// for the same inputs, so the dashboard must agree with the Python models.
const models = JSON.parse(
  readFileSync(resolve(process.cwd(), "public/models.json"), "utf8"),
) as ModelBundle;

describe("predictTomorrow", () => {
  it("counts the day of the year like pandas does", () => {
    expect(dayOfYear("2025-01-01")).toBe(1);
    expect(dayOfYear("2024-12-31")).toBe(366);
    expect(dayOfYear("2025-07-15")).toBe(196);
  });

  it("gives the same answers as the Python models", () => {
    for (const { input, expected } of cases) {
      const result = predictTomorrow(models, input as WeatherInput);
      expect(Math.abs(result.temperature - expected.temperature)).toBeLessThanOrEqual(0.11);
      expect(Math.abs(result.humidity - expected.humidity)).toBeLessThanOrEqual(1);
      expect(Math.abs(result.windSpeed - expected.wind_speed)).toBeLessThanOrEqual(0.11);
      expect(Math.abs(result.rainProbability - expected.rain_probability)).toBeLessThanOrEqual(1);
      expect(result.condition).toBe(expected.condition);
    }
  });
});
