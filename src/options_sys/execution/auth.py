"""Dual-mode Alpaca authentication supporting .env API keys and `alpaca` CLI OAuth profiles."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.trading.client import TradingClient
from dotenv import load_dotenv

DEFAULT_CLI_PROFILES_DIR = Path.home() / ".config" / "alpaca" / "profiles"


class AlpacaAuthError(RuntimeError):
    """Raised when no valid Alpaca credentials can be resolved."""


@dataclass(frozen=True)
class AlpacaCredentials:
    """Resolved Alpaca credentials with automatic secret redaction in string representations."""

    auth_mode: str
    source: str
    paper: bool = True
    api_key: str | None = field(default=None, repr=False)
    secret_key: str | None = field(default=None, repr=False)
    oauth_token: str | None = field(default=None, repr=False)

    def create_trading_client(self) -> TradingClient:
        """Instantiate an authenticated Alpaca TradingClient."""
        if self.auth_mode == "api_keys":
            return TradingClient(api_key=self.api_key, secret_key=self.secret_key, paper=self.paper)
        return TradingClient(oauth_token=self.oauth_token, paper=self.paper)

    def create_option_data_client(self) -> OptionHistoricalDataClient:
        """Instantiate an authenticated Alpaca OptionHistoricalDataClient."""
        if self.auth_mode == "api_keys":
            return OptionHistoricalDataClient(api_key=self.api_key, secret_key=self.secret_key)
        return OptionHistoricalDataClient(oauth_token=self.oauth_token)

    def create_stock_data_client(self) -> StockHistoricalDataClient:
        """Instantiate an authenticated Alpaca StockHistoricalDataClient."""
        if self.auth_mode == "api_keys":
            return StockHistoricalDataClient(api_key=self.api_key, secret_key=self.secret_key)
        return StockHistoricalDataClient(oauth_token=self.oauth_token)


def _clean_secret(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip().strip("'").strip('"')
    if not stripped or stripped.lower() == "null":
        return None
    return stripped


def resolve_alpaca_credentials(
    env_file: Path | None = None,
    profiles_dir: Path = DEFAULT_CLI_PROFILES_DIR,
    force_paper: bool = True,
    profile_override: str | None = None,
) -> AlpacaCredentials:
    """Resolve Alpaca credentials from environment variables or local CLI OAuth profile."""
    if env_file is not None and env_file.exists():
        load_dotenv(dotenv_path=env_file, override=True)
    else:
        load_dotenv(override=False)

    paper_flag = force_paper or os.getenv("ALPACA_PAPER", "true").lower() in {"1", "true", "yes"}
    if profile_override is None:
        api_key = _clean_secret(os.getenv("ALPACA_API_KEY"))
        secret_key = _clean_secret(os.getenv("ALPACA_SECRET_KEY"))
        if api_key and secret_key:
            return AlpacaCredentials(
                auth_mode="api_keys",
                source="env:ALPACA_API_KEY",
                paper=paper_flag,
                api_key=api_key,
                secret_key=secret_key,
            )

        oauth_env = _clean_secret(os.getenv("ALPACA_OAUTH_TOKEN"))
        if oauth_env:
            return AlpacaCredentials(
                auth_mode="oauth",
                source="env:ALPACA_OAUTH_TOKEN",
                paper=paper_flag,
                oauth_token=oauth_env,
            )

    profile_name = (profile_override or os.getenv("ALPACA_PROFILE", "paper")).strip() or "paper"
    profile_path = profiles_dir / f"{profile_name}.yaml"
    if not profile_path.exists():
        raise AlpacaAuthError(
            f"No ALPACA_API_KEY/ALPACA_OAUTH_TOKEN found and CLI profile {profile_path} is missing."
        )

    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise AlpacaAuthError(f"Invalid YAML structure in Alpaca CLI profile {profile_path}.")

    cli_key = _clean_secret(raw.get("api_key"))
    cli_secret = _clean_secret(raw.get("secret_key"))
    if cli_key and cli_secret:
        return AlpacaCredentials(
            auth_mode="api_keys",
            source=f"cli_profile:{profile_name}",
            paper=paper_flag,
            api_key=cli_key,
            secret_key=cli_secret,
        )

    cli_token = _clean_secret(raw.get("access_token"))
    if cli_token:
        return AlpacaCredentials(
            auth_mode="oauth",
            source=f"cli_profile:{profile_name}",
            paper=paper_flag,
            oauth_token=cli_token,
        )

    raise AlpacaAuthError(f"Alpaca CLI profile {profile_path} contains neither API keys nor access_token.")
