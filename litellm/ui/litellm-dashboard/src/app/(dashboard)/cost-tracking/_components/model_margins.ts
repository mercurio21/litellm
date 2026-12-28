import { StoredCostMargin, applyCostMargin, costMarginToPercent } from "@/utils/costMargin";

export interface ModelMarginRow {
  id: string;
  name: string;
  upstreamModel: string;
  margin: StoredCostMargin;
  /** Models from config.yaml cannot be changed through the API. */
  editable: boolean;
}

interface ModelInfoEntry {
  model_name?: string | null;
  litellm_params?: { model?: string | null } | null;
  model_info?: {
    id?: string | null;
    db_model?: boolean | null;
    team_public_model_name?: string | null;
    cost_margin?: StoredCostMargin;
  } | null;
}

/** One row per deployment: a wildcard deployment is listed many times under the same id. */
export const toModelMarginRows = (entries: readonly ModelInfoEntry[]): ModelMarginRow[] => {
  const rows = new Map<string, ModelMarginRow>();
  entries.forEach(({ model_name, litellm_params, model_info }) => {
    const id = model_info?.id;
    if (!id || rows.has(id)) return;
    rows.set(id, {
      id,
      name: model_info?.team_public_model_name || model_name || id,
      upstreamModel: litellm_params?.model ?? "",
      margin: model_info?.cost_margin,
      editable: model_info?.db_model === true,
    });
  });
  return [...rows.values()].sort((a, b) => a.name.localeCompare(b.name) || a.id.localeCompare(b.id));
};

export const filterModelMarginRows = (rows: readonly ModelMarginRow[], search: string): ModelMarginRow[] => {
  const query = search.trim().toLowerCase();
  return rows.filter((row) => `${row.name} ${row.upstreamModel}`.toLowerCase().includes(query));
};

/** "50% (x1.5)", null when the model has no margin of its own. */
export const formatModelMargin = (margin: StoredCostMargin): string | null => {
  if (margin == null) return null;
  const percent = costMarginToPercent(margin);
  const fixedAmount = typeof margin === "object" ? margin.fixed_amount : undefined;
  const parts = [
    ...(percent == null ? [] : [`${percent}% (x${Number((1 + percent / 100).toFixed(4))})`]),
    ...(fixedAmount == null ? [] : [`$${fixedAmount}`]),
  ];
  return parts.join(" + ");
};

/** The PATCH merges model_info, so only the margin is sent. */
export const marginPatch = (
  row: ModelMarginRow,
  percent: string,
): { model_info: { cost_margin: StoredCostMargin } } => ({
  model_info: {
    cost_margin: (applyCostMargin({ cost_margin: row.margin }, percent).cost_margin ?? null) as StoredCostMargin,
  },
});
