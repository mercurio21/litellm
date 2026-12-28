import { describe, expect, it } from "vitest";
import { filterModelMarginRows, formatModelMargin, marginPatch, toModelMarginRows } from "./model_margins";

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
