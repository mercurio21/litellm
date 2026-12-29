import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import ModelMarginTable from "./ModelMarginTable";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token", userId: "admin", userRole: "Admin" }),
}));

const model = (id: string, name: string, cost_margin?: number, info = {}) => ({
  model_name: name,
  litellm_params: { model: `vendor/${id}` },
  model_info: { id, db_model: true, cost_margin, ...info },
});

const patches: { url: string; body: unknown }[] = [];

describe("ModelMarginTable", () => {
  beforeEach(() => {
    patches.length = 0;
    testQueryClient.clear();
    vi.spyOn(global, "fetch").mockImplementation(async (input, init) => {
      const url = input instanceof Request ? input.url : String(input);
      const method = init?.method ?? (input instanceof Request ? input.method : "GET");
      if (method === "PATCH") {
        const body = input instanceof Request ? await input.text() : String(init?.body);
        patches.push({ url, body: JSON.parse(body) });
      }
      if (url.includes("access_group_margin_config")) {
        return new Response(JSON.stringify({ values: { images: 1.5 }, editable: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      const data = [
        model("1", "image/flux", 0.5),
        model("2", "image/grok", undefined, { access_groups: ["images"] }),
        model("3", "video/wan", 1),
        model("4", "image/yaml", undefined, { db_model: false }),
      ];
      const page = { data, total_count: 4, current_page: 1, total_pages: 1, size: 1000 };
      return new Response(JSON.stringify(page), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
  });

  it("changes the margin of one model", async () => {
    const user = userEvent.setup();
    renderWithProviders(<ModelMarginTable accessToken="test-token" providerMargins={{}} />);
    expect(await screen.findByText("50% (x1.5)")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Edit margin for image/yaml" })).toBeDisabled();

    await user.click(screen.getByRole("button", { name: "Edit margin for image/flux" }));
    fireEvent.change(screen.getByLabelText("Margin percent for image/flux"), { target: { value: "70" } });
    await user.click(screen.getByRole("button", { name: "Save margin for image/flux" }));

    await waitFor(() => expect(patches).toHaveLength(1));
    expect(patches[0].url).toContain("/model/1/update");
    expect(patches[0].body).toEqual({ model_info: { cost_margin: 0.7 } });
  });

  it("shows a margin that comes from the access group", async () => {
    renderWithProviders(<ModelMarginTable accessToken="test-token" providerMargins={{}} />);
    expect(await screen.findByText("150% (x2.5)")).toBeInTheDocument();
    expect(screen.getByText("From access group images")).toBeInTheDocument();
  });

  it("applies a margin only to the selected models that the search shows", async () => {
    const user = userEvent.setup();
    renderWithProviders(<ModelMarginTable accessToken="test-token" providerMargins={{}} />);
    await user.click(await screen.findByRole("checkbox", { name: "Select video/wan" }));
    fireEvent.change(screen.getByLabelText("Search models"), { target: { value: "image/" } });
    await user.click(screen.getByRole("checkbox", { name: "Select shown (2)" }));
    fireEvent.change(screen.getByLabelText("Margin percent for selected models"), { target: { value: "80" } });
    await user.click(screen.getByRole("button", { name: "Apply to selected (2)" }));

    await waitFor(() => expect(patches).toHaveLength(2));
    expect(patches.map((patch) => patch.url.match(/model\/(\d)\/update/)?.[1])).toEqual(["1", "2"]);
    expect(patches[1].body).toEqual({ model_info: { cost_margin: 0.8 } });
  });

  it("refuses a margin out of range", async () => {
    const user = userEvent.setup();
    renderWithProviders(<ModelMarginTable accessToken="test-token" providerMargins={{}} />);
    await user.click(await screen.findByRole("checkbox", { name: "Select image/flux" }));
    fireEvent.change(screen.getByLabelText("Margin percent for selected models"), { target: { value: "1001" } });
    await user.click(screen.getByRole("button", { name: "Apply to selected (1)" }));
    expect(patches).toHaveLength(0);
  });
});
