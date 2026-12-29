"""The margin of a deployment: its own ``model_info.cost_margin``, else the one of its access group.

Same format as one ``cost_margin_config`` value: ``0.5`` is +50%, or ``{"percentage": 0.5, "fixed_amount": 0.001}``.
Access groups are priced in ``litellm_settings.access_group_margin_config``: ``{"images": 1.0}``. Margins never add
up: the deployment's own one wins over the group's, and of several priced groups the highest percentage wins.
Both replace the provider's margin and, unlike it, also apply to a cost the provider reported itself.
"""

from collections.abc import Mapping
from typing import Annotated, Final, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, TypeAdapter, ValidationError, model_validator

import litellm
from litellm._logging import verbose_logger

MarginRate = Annotated[StrictInt | StrictFloat, Field(ge=0, le=10)]


class CostMargin(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    percentage: MarginRate = 0.0
    fixed_amount: Annotated[StrictInt | StrictFloat, Field(ge=0, allow_inf_nan=False)] = 0.0

    @model_validator(mode="after")
    def _not_empty(self) -> "CostMargin":
        if not self.model_fields_set:
            raise ValueError("cost_margin must include 'percentage' and/or 'fixed_amount'")
        return self


DeploymentMargin = MarginRate | CostMargin
_MARGIN: Final[TypeAdapter[MarginRate | CostMargin]] = TypeAdapter(DeploymentMargin)


class MarginedCost(NamedTuple):
    cost: float
    percent: float
    fixed_amount: float
    total_amount: float


def parse_margin(value: object) -> CostMargin | None:
    if value is None:
        return None
    try:
        margin: Final = _MARGIN.validate_python(value)
    except ValidationError as e:
        verbose_logger.error("Ignoring an invalid cost margin: %s", e)
        return None
    return margin if isinstance(margin, CostMargin) else CostMargin(percentage=margin)


def access_group_margin(groups: object) -> CostMargin | None:
    configured: Final = getattr(litellm, "access_group_margin_config", None)
    if not isinstance(configured, Mapping) or not isinstance(groups, (list, tuple)):
        return None
    margins: Final = tuple(parse_margin(configured.get(group)) for group in groups if isinstance(group, str))
    return max(
        (margin for margin in margins if margin is not None),
        key=lambda margin: (margin.percentage, margin.fixed_amount),
        default=None,
    )


def model_info_margin(model_info: object) -> CostMargin | None:
    """The margin set for the deployment itself (0 counts as set), else the margin of its access group."""
    if not isinstance(model_info, Mapping):
        return None
    if model_info.get("cost_margin") is not None:
        return parse_margin(model_info["cost_margin"])
    return access_group_margin(model_info.get("access_groups"))


def deployment_margin(litellm_params: object) -> CostMargin | None:
    """The margin of the deployment the router sent this call to, ``None`` when it and its groups set none."""
    params: Final = litellm_params if isinstance(litellm_params, Mapping) else {}
    for key in ("litellm_metadata", "metadata"):
        metadata = params.get(key)
        margin = model_info_margin(metadata.get("model_info")) if isinstance(metadata, Mapping) else None
        if margin is not None:
            return margin
    return None


def with_margin(cost: float, margin: CostMargin) -> MarginedCost:
    """A free call stays free: a fixed amount is not charged for a failed call or a poll of an unfinished job."""
    if cost <= 0:
        return MarginedCost(cost, margin.percentage, 0.0, 0.0)
    total: Final = cost * margin.percentage + margin.fixed_amount
    return MarginedCost(cost + total, margin.percentage, margin.fixed_amount, total)
