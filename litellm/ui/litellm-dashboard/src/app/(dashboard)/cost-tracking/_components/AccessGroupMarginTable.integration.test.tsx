import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import AccessGroupMarginTable from "./AccessGroupMarginTable";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token", userId: "admin", userRole: "Admin" }),
}));

const model = (id: string, access_groups: string[], cost_margin?: number) => ({
  model_name: id,
  litellm_params: { model: `vendor/${id}` },
  model_info: { id, db_model: true, access_groups, cost_margin },
});

const patches: unknown[] = [];
let editable = true;
let values: Record<string, number> = {};

const saveMargin = async (group: string, percent: string) => {
  const user = userEvent.setup();
  await user.click(await screen.findByRole("button", { name: `Edit margin for ${group}` }));
  fireEvent.change(screen.getByLabelText(`Margin percent for ${group}`), { target: { value: percent } });
  await user.click(screen.getByRole("button", { name: `Save margin for ${group}` }));
};

describe("AccessGroupMarginTable", () => {
  beforeEach(() => {
    patches.length = 0;
    testQueryClient.clear();
    editable = true;
    values = { images: 1, videos: 1 };
    vi.spyOn(global, "fetch").mockImplementation(async (input, init) => {
      const url = input instanceof Request ? input.url : String(input);
      const method = init?.method ?? (input instanceof Request ? input.method : "GET");
      if (method === "PATCH") {
        values = JSON.parse(input instanceof Request ? await input.text() : String(init?.body));
        patches.push(values);
      }
      const data = [model("a", ["images"]), model("b", ["images"], 0.5), model("c", ["basic"])];
      const body = url.includes("access_group_margin_config")
        ? { values, editable }
        : { data, total_count: 3, current_page: 1, total_pages: 1, size: 1000 };
      return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
    });
  });

  it("changes one group and keeps the margins of the others, a change made elsewhere included", async () => {
    renderWithProviders(<AccessGroupMarginTable accessToken="test-token" />);
    expect(await screen.findByText("Models: 2, with their own margin: 1")).toBeInTheDocument();
    values = { ...values, videos: 3 };
    await saveMargin("images", "80");
    await waitFor(() => expect(patches).toEqual([{ images: 0.8, videos: 3 }]));
    expect(await screen.findByText("80% (x1.8)")).toBeInTheDocument();
  });

  it("removes the margin when the percent is blank", async () => {
    renderWithProviders(<AccessGroupMarginTable accessToken="test-token" />);
    await saveMargin("images", "");
    await waitFor(() => expect(patches).toEqual([{ videos: 1 }]));
  });

  it("refuses a margin out of range", async () => {
    renderWithProviders(<AccessGroupMarginTable accessToken="test-token" />);
    await saveMargin("basic", "1001");
    expect(patches).toHaveLength(0);
  });

  it("cannot be edited when config.yaml owns the margins", async () => {
    editable = false;
    renderWithProviders(<AccessGroupMarginTable accessToken="test-token" />);
    expect(await screen.findByRole("button", { name: "Edit margin for images" })).toBeDisabled();
  });
});
