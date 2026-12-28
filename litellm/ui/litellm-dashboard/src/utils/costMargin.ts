export type StoredCostMargin = number | { percentage?: number; fixed_amount?: number } | null | undefined;

export const MAX_COST_MARGIN_PERCENT = 1000;

const isBlank = (value: string | number | null | undefined): boolean => value == null || String(value).trim() === "";

const rounded = (value: number): number => Number(value.toFixed(6));

/** model_info.cost_margin holds a fraction (0.5 = +50%), the form shows percent. */
export const costMarginToPercent = (margin: StoredCostMargin): number | null => {
  const fraction = margin != null && typeof margin === "object" ? margin.percentage : margin;
  return fraction == null ? null : rounded(fraction * 100);
};

export const isValidCostMarginPercent = (percent: string | number | null | undefined): boolean =>
  isBlank(percent) || (Number(percent) >= 0 && Number(percent) <= MAX_COST_MARGIN_PERCENT);

/** A fixed amount set through the API is not shown in the form, so it is kept. A null clears the margin. */
export const applyCostMargin = (
  modelInfo: Record<string, unknown>,
  percent: string | number | null | undefined,
): Record<string, unknown> => {
  const stored = modelInfo?.cost_margin as StoredCostMargin;
  const fixedAmount = stored != null && typeof stored === "object" ? stored.fixed_amount : undefined;
  if (isBlank(percent)) {
    if (stored == null) return modelInfo;
    return { ...modelInfo, cost_margin: fixedAmount == null ? null : { fixed_amount: fixedAmount } };
  }
  const percentage = rounded(Number(percent) / 100);
  return {
    ...modelInfo,
    cost_margin: fixedAmount == null ? percentage : { percentage, fixed_amount: fixedAmount },
  };
};
