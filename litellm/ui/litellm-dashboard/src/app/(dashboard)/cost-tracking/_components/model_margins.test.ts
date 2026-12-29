import { describe, expect, it } from "vitest";
import {
  effectiveMargin,
  filterModelMarginRows,
  formatModelMargin,
  marginPatch,
  toAccessGroupRows,
  toModelMarginRows,
} from "./model_margins";

const entry = (id: string, name: string, info = {}) => ({
  model_name: name,
  litellm_params: { model: `vendor/${id}` },
  model_info: { id, db_model: true, ...info },
});

describe("model margins", () => {
  it("lists each deployment once, sorted by name", () => {
    const rows = toModelMarginRows([entry("b", "video/b"), entry("a", "image/a"), entry("b", "expanded")]);
    expect(rows.map((row) => row.name)).toEqual(["image/a", "video/b"]);
  });

  it("shows the public name of a team model and locks a config.yaml one", () => {
    const [team] = toModelMarginRows([
      entry("a", "model_name_1", { team_public_model_name: "public", db_model: false }),
    ]);
    expect(team).toMatchObject({ name: "public", editable: false });
  });

  it("searches by model name and by upstream model", () => {
    const rows = toModelMarginRows([entry("flux", "image/a"), entry("wan", "video/b")]);
    expect(filterModelMarginRows(rows, " IMAGE/ ").map((row) => row.id)).toEqual(["flux"]);
    expect(filterModelMarginRows(rows, "vendor/wan").map((row) => row.id)).toEqual(["wan"]);
  });

  it("formats a margin with its price multiplier", () => {
    expect(formatModelMargin(0.5)).toBe("50% (x1.5)");
    expect(formatModelMargin(0)).toBe("0% (x1)");
    expect(formatModelMargin({ percentage: 1, fixed_amount: 0.001 })).toBe("100% (x2) + $0.001");
    expect(formatModelMargin(undefined)).toBeNull();
  });

  it("takes the margin of the model, then the highest group, then the provider", () => {
    const groups = { images: 1, extra: { percentage: 1, fixed_amount: 0.01 }, low: 0.2 };
    const source = (info: object, providers = {}) => {
      const [row] = toModelMarginRows([entry("a", "a", info)]);
      const found = effectiveMargin(row, groups, providers);
      return found && [found.source, found.name];
    };
    const access_groups = ["low", "images", "extra"];
    expect(source({ cost_margin: 0, access_groups })).toEqual(["model", "a"]);
    expect(source({ access_groups }, { vendor: 3 })).toEqual(["group", "extra"]);
    expect(source({ access_groups: ["basic"] }, { vendor: 0, global: 3 })).toEqual(["provider", "vendor"]);
    expect(source({}, { global: 3 })).toEqual(["provider", "global"]);
    expect(source({ access_groups: ["basic"] })).toBeNull();
  });

  it("lists every group of the models and every priced group", () => {
    const models = toModelMarginRows([
      entry("a", "a", { access_groups: ["images"], cost_margin: 0 }),
      entry("b", "b", { access_groups: ["images", "basic"] }),
    ]);
    expect(toAccessGroupRows(models, { images: 1, gone: 2 })).toEqual([
      { group: "basic", models: 1, overridden: 0, margin: undefined },
      { group: "gone", models: 0, overridden: 0, margin: 2 },
      { group: "images", models: 2, overridden: 1, margin: 1 },
    ]);
  });

  it("sends only the margin, null when blank, and keeps a fixed amount", () => {
    const [plain] = toModelMarginRows([entry("a", "a", { cost_margin: 0.5 })]);
    const [fixed] = toModelMarginRows([entry("a", "a", { cost_margin: { percentage: 0.5, fixed_amount: 0.001 } })]);
    const [unset] = toModelMarginRows([entry("a", "a")]);
    expect(marginPatch(plain, "100")).toEqual({ model_info: { cost_margin: 1 } });
    expect(marginPatch(plain, "")).toEqual({ model_info: { cost_margin: null } });
    expect(marginPatch(unset, "")).toEqual({ model_info: { cost_margin: null } });
    expect(marginPatch(fixed, "100")).toEqual({ model_info: { cost_margin: { percentage: 1, fixed_amount: 0.001 } } });
  });
});
