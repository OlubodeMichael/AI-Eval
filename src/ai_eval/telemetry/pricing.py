"""Developer-configured prices for one provider and one exact model.

Rates are decimal amounts per million tokens. The registry does not fetch
live provider catalogs, and it does not guess a vendor from a model name.
"""

from datetime import date
from decimal import Decimal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

_PriceKey = tuple[str, str, date]


class ModelPricing(BaseModel):
    """One published or contracted text-token rate."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    provider: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    input_usd_per_1m_tokens: Decimal = Field(ge=0, allow_inf_nan=False)
    output_usd_per_1m_tokens: Decimal = Field(ge=0, allow_inf_nan=False)
    effective_from: date
    pricing_version: str = Field(min_length=1)

    @field_validator(
        "input_usd_per_1m_tokens",
        "output_usd_per_1m_tokens",
        mode="before",
    )
    @classmethod
    def reject_float_rates(cls, value: object) -> object:
        """Reject binary floats so a rate cannot lose decimal precision."""

        if isinstance(value, float):
            raise ValueError(  # noqa: TRY004
                "Pricing rates must be decimals, not floats."
            )
        return value


class PricingRegistry(BaseModel):
    """Historical prices selected by provider, model, and date."""

    model_config = ConfigDict(extra="forbid")

    entries: list[ModelPricing]

    @model_validator(mode="after")
    def reject_duplicate_entries(self) -> "PricingRegistry":
        """Reject two rates for the same provider, model, and date."""

        seen: set[_PriceKey] = set()
        for entry in self.entries:
            key = (entry.provider, entry.model_name, entry.effective_from)
            if key in seen:
                raise ValueError(
                    "Duplicate pricing entry for one provider, model, and date."
                )
            seen.add(key)
        return self

    def price_for(
        self,
        provider: str,
        model_name: str,
        as_of: date,
    ) -> ModelPricing | None:
        """Return the newest rate effective on or before as_of."""

        matches = [
            entry
            for entry in self.entries
            if _matches(entry, provider, model_name, as_of)
        ]
        if not matches:
            return None
        return max(matches, key=_effective_date)


def _matches(
    entry: ModelPricing,
    provider: str,
    model_name: str,
    as_of: date,
) -> bool:
    """Return whether an entry is an exact historical match."""

    return (
        entry.provider == provider
        and entry.model_name == model_name
        and entry.effective_from <= as_of
    )


def _effective_date(entry: ModelPricing) -> date:
    """Return the date used to choose the newest applicable rate."""

    return entry.effective_from
