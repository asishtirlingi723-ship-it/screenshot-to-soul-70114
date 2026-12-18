// Runs the models trained by the Python project (python-project/train_model.py)
// in the browser. The numbers come from public/models.json.

export type WeatherInput = {
  date: string; // YYYY-MM-DD
  temperature: number;
  humidity: number;
  pressure: number;
  windSpeed: number;
  rainfall: number;
};

type LinearModel = { kind: "linear"; coef: number[]; intercept: number };
type LogisticModel = {
  kind: "logistic";
  classes: string[];
  mean: number[];
  scale: number[];
  coef: number[][];
  intercept: number[];
};
type Tree = { f: number[]; t: number[]; l: number[]; r: number[]; v: (number | number[])[] };
type ForestModel = { kind: "forest"; classes?: string[]; trees: Tree[] };
export type Model = LinearModel | LogisticModel | ForestModel;

export type ModelBundle = {
  temperature: Model;
  humidity: Model;
  wind_speed: Model;
  rain: Model;
  condition: Model;
};

export type Prediction = {
  temperature: number;
  humidity: number;
  windSpeed: number;
  rainProbability: number;
  condition: string;
  conditionChances: { label: string; chance: number }[];
};

export function dayOfYear(date: string): number {
  const [y, m, d] = date.split("-").map(Number);
  if (!y || !m || !d) return 1;
  return Math.round((Date.UTC(y, m - 1, d) - Date.UTC(y, 0, 0)) / 86_400_000);
}

/** Same order as FEATURES in python-project/data_preprocessing.py. */
export function featureVector(input: WeatherInput): number[] {
  const angle = (2 * Math.PI * dayOfYear(input.date)) / 365.25;
  return [
    input.temperature,
    input.humidity,
    input.pressure,
    input.windSpeed,
    input.rainfall,
    Math.sin(angle),
    Math.cos(angle),
  ];
}

function dot(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] ?? 0) * (b[i] ?? 0);
  return sum;
}

function leafValue(tree: Tree, x: number[]): number | number[] {
  let node = 0;
  for (;;) {
    const feature = tree.f[node] ?? -2;
    if (feature < 0) return tree.v[node] ?? 0;
    const goLeft = (x[feature] ?? 0) <= (tree.t[node] ?? 0);
    node = (goLeft ? tree.l[node] : tree.r[node]) ?? 0;
  }
}

function predictNumber(model: Model, x: number[]): number {
  if (model.kind === "linear") return dot(model.coef, x) + model.intercept;
  if (model.kind === "forest") {
    let sum = 0;
    for (const tree of model.trees) {
      const value = leafValue(tree, x);
      sum += typeof value === "number" ? value : 0;
    }
    return sum / Math.max(model.trees.length, 1);
  }
  throw new Error("This model cannot predict a number");
}

function predictChances(model: Model, x: number[]): { label: string; chance: number }[] {
  if (model.kind === "logistic") {
    const scaled = x.map((value, i) => (value - (model.mean[i] ?? 0)) / (model.scale[i] ?? 1));
    const scores = model.coef.map((row, i) => dot(row, scaled) + (model.intercept[i] ?? 0));
    let chances: number[];
    if (scores.length === 1) {
      const p = 1 / (1 + Math.exp(-(scores[0] ?? 0)));
      chances = [1 - p, p];
    } else {
      const top = Math.max(...scores);
      const exps = scores.map((s) => Math.exp(s - top));
      const total = exps.reduce((a, b) => a + b, 0);
      chances = exps.map((e) => e / total);
    }
    return model.classes.map((label, i) => ({ label, chance: chances[i] ?? 0 }));
  }
  if (model.kind === "forest" && model.classes) {
    const totals = model.classes.map(() => 0);
    for (const tree of model.trees) {
      const value = leafValue(tree, x);
      if (Array.isArray(value)) value.forEach((p, i) => (totals[i] = (totals[i] ?? 0) + p));
    }
    const count = Math.max(model.trees.length, 1);
    return model.classes.map((label, i) => ({ label, chance: (totals[i] ?? 0) / count }));
  }
  throw new Error("This model cannot predict a label");
}

const round = (value: number, digits: number) => {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
};

export function predictTomorrow(models: ModelBundle, input: WeatherInput): Prediction {
  const x = featureVector(input);
  const rain = predictChances(models.rain, x).find((c) => c.label === "Rain")?.chance ?? 0;
  const conditionChances = predictChances(models.condition, x).sort((a, b) => b.chance - a.chance);
  return {
    temperature: round(predictNumber(models.temperature, x), 1),
    humidity: Math.round(Math.min(Math.max(predictNumber(models.humidity, x), 0), 100)),
    windSpeed: round(Math.max(predictNumber(models.wind_speed, x), 0), 1),
    rainProbability: Math.round(rain * 100),
    condition: conditionChances[0]?.label ?? "Cloudy",
    conditionChances,
  };
}
