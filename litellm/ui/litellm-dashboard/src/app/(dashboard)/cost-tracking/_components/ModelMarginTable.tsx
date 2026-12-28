import React, { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Check, SquarePen, X } from "lucide-react";
import { modelKeys, useModelsInfo } from "@/app/(dashboard)/hooks/models/useModels";
import { SimpleTable } from "@/components/common_components/simple_table";
import { modelPatchUpdateCall } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { toast } from "@/lib/toast";
import { MAX_COST_MARGIN_PERCENT, costMarginToPercent, isValidCostMarginPercent } from "@/utils/costMargin";
import {
  ModelMarginRow,
  filterModelMarginRows,
  formatModelMargin,
  marginPatch,
  toModelMarginRows,
} from "./model_margins";

const PAGE_SIZE = 1000;

const ModelMarginTable: React.FC<{ accessToken: string }> = ({ accessToken }) => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const { data, isLoading, isError } = useModelsInfo(1, PAGE_SIZE);
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const [bulkPercent, setBulkPercent] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editPercent, setEditPercent] = useState("");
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

  const saveRow = async (row: ModelMarginRow) => {
    if (await save([row], editPercent)) setEditingId(null);
  };

  const saveSelected = async (percent: string) => {
    if (await save(targets, percent)) {
      setSelected(new Set());
      setBulkPercent("");
    }
  };

  const marginCell = (row: ModelMarginRow) => {
    if (editingId !== row.id) {
      return (
        <div className="flex items-center justify-end gap-2">
          <span className={row.margin == null ? "text-muted-foreground" : "font-medium"}>
            {formatModelMargin(row.margin) ?? t("costTracking.modelMargins.notSet")}
          </span>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label={t("costTracking.marginTable.actions.edit", { name: row.name })}
            disabled={!row.editable || isSaving}
            onClick={() => {
              setEditingId(row.id);
              setEditPercent(costMarginToPercent(row.margin)?.toString() ?? "");
            }}
            className="cursor-pointer text-info hover:text-info/80"
          >
            <SquarePen className="size-5" />
          </Button>
        </div>
      );
    }
    return (
      <form
        className="flex items-center justify-end gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          void saveRow(row);
        }}
      >
        <Input
          aria-label={t("costTracking.modelMargins.percentFor", { name: row.name })}
          value={editPercent}
          onChange={(event) => setEditPercent(event.target.value)}
          disabled={isSaving}
          placeholder="50"
          className="w-20"
          autoFocus
        />
        <span className="text-muted-foreground">%</span>
        <Button
          type="submit"
          variant="ghost"
          size="icon-sm"
          aria-label={t("costTracking.marginTable.actions.save", { name: row.name })}
          disabled={isSaving}
          className="cursor-pointer text-success hover:text-success/80"
        >
          <Check className="size-5" />
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label={t("costTracking.marginTable.actions.cancel", { name: row.name })}
          disabled={isSaving}
          onClick={() => setEditingId(null)}
          className="cursor-pointer text-muted-foreground hover:text-foreground"
        >
          <X className="size-5" />
        </Button>
      </form>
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
