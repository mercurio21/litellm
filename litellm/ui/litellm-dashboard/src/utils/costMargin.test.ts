import { describe, expect, it } from "vitest";
import { applyCostMargin, costMarginToPercent, isValidCostMarginPercent } from "./costMargin";

describe("costMargin", () => {
  it("shows the stored fraction as percent", () => {
    expect(costMarginToPercent(0.5)).toBe(50);
    expect(costMarginToPercent({ percentage: 0.07, fixed_amount: 0.001 })).toBe(7);
    expect(costMarginToPercent(undefined)).toBeNull();
  });

  it("saves percent as a fraction and keeps the other fields", () => {
    expect(applyCostMargin({ id: "a" }, "50")).toEqual({ id: "a", cost_margin: 0.5 });
    expect(applyCostMargin({ id: "a" }, 0)).toEqual({ id: "a", cost_margin: 0 });
  });

  it("keeps a fixed amount the form does not show", () => {
    const info = { cost_margin: { percentage: 0.5, fixed_amount: 0.001 } };
    expect(applyCostMargin(info, "100")).toEqual({ cost_margin: { percentage: 1, fixed_amount: 0.001 } });
    expect(applyCostMargin(info, "")).toEqual({ cost_margin: { fixed_amount: 0.001 } });
  });

  it("clears a stored margin with null and leaves an unset one out", () => {
    expect(applyCostMargin({ cost_margin: 0.5 }, "")).toEqual({ cost_margin: null });
    expect(applyCostMargin({ id: "a" }, null)).toEqual({ id: "a" });
  });

  it("accepts blank or 0 to 1000 percent", () => {
    expect(["", null, 0, "50", 1000].every(isValidCostMarginPercent)).toBe(true);
    expect([-1, 1001, "abc"].some(isValidCostMarginPercent)).toBe(false);
  });
});
