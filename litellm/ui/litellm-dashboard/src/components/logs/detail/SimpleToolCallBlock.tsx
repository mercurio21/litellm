/**
 * SimpleToolCallBlock - Simple tool call display without copy button
 * Used in compact/tree views
 */

import { useTranslation } from "react-i18next";
import { cn } from "@/lib/cva.config";
import { ToolCall } from "./prettyMessagesTypes";

const INLINE_VALUE_MAX_LENGTH = 80;

/** Strings are shown as written (real line breaks, no JSON quoting or escapes); anything else as indented JSON. */
const formatArgumentValue = (value: unknown): string =>
  typeof value === "string" ? value : (JSON.stringify(value, null, 2) ?? String(value));

interface SimpleToolCallBlockProps {
  tool: ToolCall;
  compact?: boolean;
}

export function SimpleToolCallBlock({ tool, compact = false }: SimpleToolCallBlockProps) {
  const { t } = useTranslation();
  return (
    <div
      className={cn(
        "relative mt-2 rounded-md border border-border bg-muted font-mono text-xs",
        compact ? "px-2.5 py-1.5" : "px-3.5 py-2.5",
      )}
    >
      {/* Function badge */}
      <div className="absolute -top-2 left-3 rounded-[3px] border border-border bg-background px-1.5 text-[10px] text-muted-foreground">
        {t("logs.detail.toolCall.badge")}
      </div>

      <span className="mb-1.5 block text-[13px] font-semibold">{tool.name}</span>

      {Object.keys(tool.arguments).length > 0 && (
        <div>
          {Object.entries(tool.arguments).map(([key, value]) => {
            const text = formatArgumentValue(value);
            // Long or multi-line values go on their own lines so they stay readable.
            const isBlock = text.includes("\n") || text.length > INLINE_VALUE_MAX_LENGTH;
            return (
              <div key={key} className="mb-0.5">
                <span className="text-xs text-muted-foreground">{key}: </span>
                {isBlock ? (
                  <div className="mt-0.5 whitespace-pre-wrap break-words text-xs leading-relaxed">{text}</div>
                ) : (
                  <span className="text-xs">{text}</span>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
