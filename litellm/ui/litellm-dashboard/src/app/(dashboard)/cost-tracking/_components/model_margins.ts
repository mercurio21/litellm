import { StoredCostMargin, applyCostMargin, costMarginToPercent } from "@/utils/costMargin";
import { MarginConfig } from "./types";

export const MODELS_PAGE_SIZE = 1000;

export interface ModelMarginRow {
  id: string;
  name: string;
  upstreamModel: string;
  provider: string;
  accessGroups: readonly string[];
  margin: StoredCostMargin;
  /** Models from config.yaml cannot be changed through the API. */
  editable: boolean;
}

interface ModelInfoEntry {
  model_name?: string | null;
  litellm_params?: { model?: string | null; custom_llm_provider?: string | null } | null;
  model_info?: {
    id?: string | null;
    db_model?: boolean | null;
    team_public_model_name?: string | null;
    access_groups?: string[] | null;
    cost_margin?: StoredCostMargin;
  } | null;
}

/** One row per deployment: a wildcard deployment is listed many times under the same id. */
export const toModelMarginRows = (entries: readonly ModelInfoEntry[]): ModelMarginRow[] => {
  const rows = new Map<string, ModelMarginRow>();
  entries.forEach(({ model_name, litellm_params, model_info }) => {
    const id = model_info?.id;
    if (!id || rows.has(id)) return;
    const row: ModelMarginRow = {
      id,
      name: model_info?.team_public_model_name || model_name || id,
      upstreamModel: litellm_params?.model ?? "",
      provider: litellm_params?.custom_llm_provider || (litellm_params?.model ?? "").split("/")[0],
      accessGroups: model_info?.access_groups ?? [],
      margin: model_info?.cost_margin,
      editable: model_info?.db_model === true,
    };
    rows.set(id, row);
  });
  return [...rows.values()].sort((a, b) => a.name.localeCompare(b.name) || a.id.localeCompare(b.id));
};

export const filterModelMarginRows = (rows: readonly ModelMarginRow[], search: string): ModelMarginRow[] => {
  const query = search.trim().toLowerCase();
  return rows.filter((row) => `${row.name} ${row.upstreamModel}`.toLowerCase().includes(query));
};

export interface EffectiveMargin {
  source: "model" | "group" | "provider";
  name: string;
  margin: StoredCostMargin;
}

const marginParts = (margin: StoredCostMargin): [number, number] =>
  margin != null && typeof margin === "object" ? [margin.percentage ?? 0, margin.fixed_amount ?? 0] : [margin ?? 0, 0];

/** Mirrors the backend: the model's own margin, else the highest of its groups, else the provider's. */
export const effectiveMargin = (
  row: ModelMarginRow,
  groupMargins: MarginConfig,
  providerMargins: MarginConfig,
): EffectiveMargin | null => {
  if (row.margin != null) return { source: "model", name: row.name, margin: row.margin };
  const [group] = row.accessGroups
    .filter((name) => groupMargins[name] != null)
    .map((name) => ({ name, margin: groupMargins[name], parts: marginParts(groupMargins[name]) }))
    .sort((a, b) => b.parts[0] - a.parts[0] || b.parts[1] - a.parts[1]);
  if (group) return { source: "group", name: group.name, margin: group.margin };
  const name = providerMargins[row.provider] != null ? row.provider : "global";
  return providerMargins[name] != null ? { source: "provider", name, margin: providerMargins[name] } : null;
};

export interface AccessGroupRow {
  group: string;
  models: number;
  /** Models of the group with a margin of their own, which the group's margin does not change. */
  overridden: number;
  margin: StoredCostMargin;
}

export const toAccessGroupRows = (models: readonly ModelMarginRow[], groupMargins: MarginConfig): AccessGroupRow[] => {
  const names = new Set([...models.flatMap((model) => model.accessGroups), ...Object.keys(groupMargins)]);
  return [...names].sort().map((group) => {
    const members = models.filter((model) => model.accessGroups.includes(group));
    return {
      group,
      models: members.length,
      overridden: members.filter((model) => model.margin != null).length,
      margin: groupMargins[group],
    };
  });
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
