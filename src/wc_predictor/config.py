"""Application configuration and filesystem paths.

Settings load from environment variables prefixed with ``WC_`` (see ``.env.example``).
The global ``settings`` instance is imported across the package.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration with sensible defaults for local development."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="WC_", extra="ignore")

    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    fixtures_dir: Path = Path("fixtures")

    train_cutoff_year: int = 2018  # train on matches <= this year; holdout is after
    min_match_year: int = 1990  # ignore older matches in preprocessing

    elo_k: float = 20.0  # Elo sensitivity per game
    elo_home_advantage: float = 100.0  # rating boost for home team (non-neutral)
    elo_initial: float = 1500.0  # default rating for unseen teams

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def matches_path(self) -> Path:
        return self.processed_data_dir / "matches.parquet"

    @property
    def features_path(self) -> Path:
        return self.processed_data_dir / "features.parquet"

    @property
    def team_map_path(self) -> Path:
        return self.fixtures_dir / "team_names.json"

    @property
    def wc2026_fixtures_path(self) -> Path:
        return self.fixtures_dir / "wc2026_matches.json"

    @property
    def fifa_current_path(self) -> Path:
        return self.fixtures_dir / "fifa_rankings_current.json"

    @property
    def squads_path(self) -> Path:
        return self.fixtures_dir / "squads" / "wc2026_squads.json"

    @property
    def home_model_path(self) -> Path:
        return self.models_dir / "home_goals_model.joblib"

    @property
    def away_model_path(self) -> Path:
        return self.models_dir / "away_goals_model.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.models_dir / "metrics.json"


settings = Settings()
