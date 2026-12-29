import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { createQueryKeys } from "@/app/(dashboard)/hooks/common/queryKeysFactory";
import { apiClient } from "@/components/networking";
import { StoredCostMargin, applyCostMargin } from "@/utils/costMargin";
import { MarginConfig } from "./types";

interface AccessGroupMargins {
  values: MarginConfig;
  editable: boolean;
}

const ENDPOINT = "/config/access_group_margin_config";
const accessGroupMarginKeys = createQueryKeys("accessGroupMargins");

export const useAccessGroupMargins = (accessToken: string) =>
  useQuery({
    queryKey: accessGroupMarginKeys.lists(),
    queryFn: () => apiClient.get<AccessGroupMargins>(ENDPOINT, { accessToken }),
  });

/** The PATCH replaces all groups, so the change is made over the values the server has now. A blank percent clears. */
export const useSaveAccessGroupMargin = (accessToken: string) => {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async ({ group, percent }: { group: string; percent: string }) => {
      const { values } = await apiClient.get<AccessGroupMargins>(ENDPOINT, { accessToken });
      const { [group]: stored, ...others } = values;
      const margin = applyCostMargin({ cost_margin: stored }, percent).cost_margin as StoredCostMargin;
      const body: MarginConfig = margin == null ? others : { ...others, [group]: margin };
      return apiClient.patch<AccessGroupMargins>(ENDPOINT, { accessToken, body });
    },
    onSuccess: (saved) => queryClient.setQueryData(accessGroupMarginKeys.lists(), saved),
  });
};
