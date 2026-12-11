import lightgbm as lgb

from ..lgb_data_types import LightGBMPartition


def make_lgb_DataLoader(
    partition: LightGBMPartition,
    categorical_features: list[str],
    reference: lgb.Dataset | None = None,
) -> lgb.Dataset:
    """Wrap one row partition in the LightGBM training input interface."""
    # Preserve pandas columns and categorical metadata for LightGBM's native dataset.
    return lgb.Dataset(
        partition.features,
        label=partition.targets,
        reference=reference,
        categorical_feature=categorical_features,
    )
