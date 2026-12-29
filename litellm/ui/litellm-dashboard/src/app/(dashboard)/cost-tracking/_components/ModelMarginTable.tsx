import React, { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { modelKeys, useModelsInfo } from "@/app/(dashboard)/hooks/models/useModels";
import { SimpleTable } from "@/components/common_components/simple_table";
import { modelPatchUpdateCall } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { toast } from "@/lib/toast";
import { MAX_COST_MARGIN_PERCENT, isValidCostMarginPercent } from "@/utils/costMargin";
import MarginPercentCell from "./MarginPercentCell";
import {
  MODELS_PAGE_SIZE,
  ModelMarginRow,
  effectiveMargin,
  filterModelMarginRows,
  formatModelMargin,
  marginPatch,
  toModelMarginRows,
} from "./model_margins";
import { MarginConfig } from "./types";
import { useAccessGroupMargins } from "./use_access_group_margins";

interface ModelMarginTableProps {
  accessToken: string;
  providerMargins: MarginConfig;
}

const ModelMarginTable: React.FC<ModelMarginTableProps> = ({ accessToken, providerMargins }) => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const { data, isLoading, isError } = useModelsInfo(1, MODELS_PAGE_SIZE);
  const groupMargins = useAccessGroupMargins(accessToken);
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const [bulkPercent, setBulkPercent] = useState("");
  const [isSaving, setIsSaving] = useState(false);

  const shown = filterModelMarginRows(toModelMarginRows(data?.data ?? []), search);
  const selectable = shown.filter((row) => row.editable);
  // a model hidden by the search is never changed, even if it was ticked before
  const targets = selectable.filter((row) => selected.has(row.id));
  const allSelected = selectable.length > 0 && targets.length === selectable.length;

  const toggle = (ids: string[], checked: boolean) => {
    const next = new Set(selected);
    ids.forEach((id) => (checked ? next.add(id) : next.delete(id)));
    setSelected(next);
  };

  const save = async (rows: ModelMarginRow[], percent: string): Promise<boolean> => {
    if (!isValidCostMarginPercent(percent)) {
      toast.fromError(t("modelInfoEditForm.validation.costMarginRange", { max: MAX_COST_MARGIN_PERCENT }));
      return false;
    }
    setIsSaving(true);
    const failed: string[] = [];
    for (const row of rows) {
      try {
        await modelPatchUpdateCall(accessToken, marginPatch(row, percent), row.id);
      } catch (error) {
        console.error("Error updating model margin:", error);
        failed.push(row.name);
      }
    }
    await queryClient.invalidateQueries({ queryKey: modelKeys.lists() });
    setIsSaving(false);
    if (failed.length > 0) {
      toast.fromError(t("costTracking.modelMargins.toasts.failed", { names: failed.join(", ") }));
      return false;
    }
    toast.success(t("costTracking.modelMargins.toasts.updated", { count: rows.length }));
    return true;
  };

  const saveSelected = async (percent: string) => {
    if (await save(targets, percent)) {
      setSelected(new Set());
      setBulkPercent("");
    }
  };

  const marginCell = (row: ModelMarginRow) => {
    const effective = effectiveMargin(row, groupMargins.data?.values ?? {}, providerMargins);
    return (
      <MarginPercentCell
        name={row.name}
        margin={row.margin}
        disabled={!row.editable || isSaving}
        onSave={(percent) => save([row], percent)}
      >
        <div>
          <p className={effective?.source === "model" ? "font-medium" : "text-muted-foreground"}>
            {formatModelMargin(effective?.margin) ?? t("costTracking.modelMargins.notSet")}
          </p>
          {effective && (
            <p className="text-xs text-muted-foreground">
              {t(`costTracking.modelMargins.source.${effective.source}`, { name: effective.name })}
            </p>
          )}
        </div>
      </MarginPercentCell>
    );
  };

  return (
    <div className="mt-8">
      <p className="font-medium text-foreground">{t("costTracking.modelMargins.title")}</p>
      <p className="mt-1 text-sm text-muted-foreground">{t("costTracking.modelMargins.description")}</p>
      <div className="my-4 flex flex-wrap items-center gap-3">
        <Input
          type="search"
          aria-label={t("costTracking.modelMargins.search")}
          placeholder={t("costTracking.modelMargins.search")}
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          className="w-64"
        />
        <label className="flex items-center gap-2 text-sm">
          <Checkbox
            checked={allSelected}
            disabled={selectable.length === 0 || isSaving}
            onCheckedChange={(checked) =>
              toggle(
                selectable.map((row) => row.id),
                checked === true,
              )
            }
          />
          {t("costTracking.modelMargins.selectShown", { count: selectable.length })}
        </label>
        <div className="ml-auto flex items-center gap-2">
          <Input
            aria-label={t("costTracking.modelMargins.bulkPercent")}
            placeholder="50"
            value={bulkPercent}
            onChange={(event) => setBulkPercent(event.target.value)}
            disabled={isSaving}
            className="w-20"
          />
          <span className="text-muted-foreground">%</span>
          <Button
            disabled={targets.length === 0 || bulkPercent.trim() === "" || isSaving}
            onClick={() => void saveSelected(bulkPercent)}
          >
            {t("costTracking.modelMargins.apply", { count: targets.length })}
          </Button>
          <Button variant="outline" disabled={targets.length === 0 || isSaving} onClick={() => void saveSelected("")}>
            {t("costTracking.modelMargins.clear")}
          </Button>
        </div>
      </div>
      <SimpleTable
        data={shown}
        isLoading={isLoading}
        loadingMessage={t("costTracking.settings.loading")}
        emptyMessage={t(isError ? "costTracking.modelMargins.loadFailed" : "costTracking.modelMargins.empty")}
        getRowKey={(row) => row.id}
        columns={[
          {
            header: "",
            width: "40px",
            cell: (row) => (
              <Checkbox
                aria-label={t("costTracking.modelMargins.select", { name: row.name })}
                checked={selected.has(row.id)}
                disabled={!row.editable || isSaving}
                onCheckedChange={(checked) => toggle([row.id], checked === true)}
              />
            ),
          },
          {
            header: t("costTracking.modelMargins.model"),
            cell: (row) => (
              <div>
                <p className="font-medium">{row.name}</p>
                <p className="text-xs text-muted-foreground">
                  {row.editable ? row.upstreamModel : t("costTracking.modelMargins.configOwned")}
                </p>
              </div>
            ),
          },
          { header: t("costTracking.marginTable.columns.margin"), numeric: true, width: "350px", cell: marginCell },
        ]}
      />
    </div>
  );
};

export default ModelMarginTable;
