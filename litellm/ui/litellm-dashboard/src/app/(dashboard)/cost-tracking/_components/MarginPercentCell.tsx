import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { Check, SquarePen, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { StoredCostMargin, costMarginToPercent } from "@/utils/costMargin";

interface MarginPercentCellProps {
  name: string;
  margin: StoredCostMargin;
  disabled: boolean;
  /** Resolves to true when the margin is saved and the editor can close. */
  onSave: (percent: string) => Promise<boolean>;
  children: React.ReactNode;
}

const MarginPercentCell: React.FC<MarginPercentCellProps> = ({ name, margin, disabled, onSave, children }) => {
  const { t } = useTranslation();
  const [percent, setPercent] = useState<string | null>(null);

  if (percent === null) {
    return (
      <div className="flex items-center justify-end gap-2">
        {children}
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label={t("costTracking.marginTable.actions.edit", { name })}
          disabled={disabled}
          onClick={() => setPercent(costMarginToPercent(margin)?.toString() ?? "")}
          className="cursor-pointer text-info hover:text-info/80"
        >
          <SquarePen className="size-5" />
        </Button>
      </div>
    );
  }

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (await onSave(percent)) setPercent(null);
  };

  return (
    <form className="flex items-center justify-end gap-2" onSubmit={(event) => void submit(event)}>
      <Input
        aria-label={t("costTracking.modelMargins.percentFor", { name })}
        value={percent}
        onChange={(event) => setPercent(event.target.value)}
        disabled={disabled}
        placeholder="50"
        className="w-20"
        autoFocus
      />
      <span className="text-muted-foreground">%</span>
      <Button
        type="submit"
        variant="ghost"
        size="icon-sm"
        aria-label={t("costTracking.marginTable.actions.save", { name })}
        disabled={disabled}
        className="cursor-pointer text-success hover:text-success/80"
      >
        <Check className="size-5" />
      </Button>
      <Button
        type="button"
        variant="ghost"
        size="icon-sm"
        aria-label={t("costTracking.marginTable.actions.cancel", { name })}
        disabled={disabled}
        onClick={() => setPercent(null)}
        className="cursor-pointer text-muted-foreground hover:text-foreground"
      >
        <X className="size-5" />
      </Button>
    </form>
  );
};

export default MarginPercentCell;
