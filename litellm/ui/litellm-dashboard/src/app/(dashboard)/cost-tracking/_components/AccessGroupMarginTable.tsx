import React from "react";
import { useTranslation } from "react-i18next";
import { useModelsInfo } from "@/app/(dashboard)/hooks/models/useModels";
import { SimpleTable } from "@/components/common_components/simple_table";
import { toast } from "@/lib/toast";
import { MAX_COST_MARGIN_PERCENT, isValidCostMarginPercent } from "@/utils/costMargin";
import MarginPercentCell from "./MarginPercentCell";
import { MODELS_PAGE_SIZE, formatModelMargin, toAccessGroupRows, toModelMarginRows } from "./model_margins";
import { useAccessGroupMargins, useSaveAccessGroupMargin } from "./use_access_group_margins";

const AccessGroupMarginTable: React.FC<{ accessToken: string }> = ({ accessToken }) => {
  const { t } = useTranslation();
  const models = useModelsInfo(1, MODELS_PAGE_SIZE);
  const margins = useAccessGroupMargins(accessToken);
  const saveMargin = useSaveAccessGroupMargin(accessToken);
  const rows = toAccessGroupRows(toModelMarginRows(models.data?.data ?? []), margins.data?.values ?? {});

  const save = async (group: string, percent: string): Promise<boolean> => {
    if (!isValidCostMarginPercent(percent)) {
      toast.fromError(t("modelInfoEditForm.validation.costMarginRange", { max: MAX_COST_MARGIN_PERCENT }));
      return false;
    }
    try {
      await saveMargin.mutateAsync({ group, percent });
    } catch (error) {
      toast.fromError(error);
      return false;
    }
    toast.success(t("costTracking.groupMargins.updated", { name: group }));
    return true;
  };

  return (
    <div className="mt-8">
      <p className="font-medium text-foreground">{t("costTracking.groupMargins.title")}</p>
      <p className="mt-1 mb-4 text-sm text-muted-foreground">{t("costTracking.groupMargins.description")}</p>
      <SimpleTable
        data={margins.isError ? [] : rows}
        isLoading={models.isLoading || margins.isLoading}
        loadingMessage={t("costTracking.settings.loading")}
        emptyMessage={t(margins.isError ? "costTracking.groupMargins.loadFailed" : "costTracking.groupMargins.empty")}
        getRowKey={(row) => row.group}
        columns={[
          {
            header: t("costTracking.groupMargins.group"),
            cell: (row) => (
              <div>
                <p className="font-medium">{row.group}</p>
                <p className="text-xs text-muted-foreground">
                  {t("costTracking.groupMargins.models", { total: row.models, own: row.overridden })}
                </p>
              </div>
            ),
          },
          {
            header: t("costTracking.marginTable.columns.margin"),
            numeric: true,
            width: "350px",
            cell: (row) => (
              <MarginPercentCell
                name={row.group}
                margin={row.margin}
                disabled={!margins.data?.editable || saveMargin.isPending}
                onSave={(percent) => save(row.group, percent)}
              >
                <span className={row.margin == null ? "text-muted-foreground" : "font-medium"}>
                  {formatModelMargin(row.margin) ?? t("costTracking.modelMargins.notSet")}
                </span>
              </MarginPercentCell>
            ),
          },
        ]}
      />
    </div>
  );
};

export default AccessGroupMarginTable;
