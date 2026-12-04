"""Verify that Compose can use the bundled settings with environment overrides."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from reviewbuddy.config import Settings


class SettingsTest(unittest.TestCase):
    """Load the tracked Compose configuration with controlled environment values."""

    def setUp(self) -> None:
        """Find the default configuration and load its settings from YAML."""
        self.path = Path(__file__).resolve().parents[1] / "configuration.yaml"
        with patch.dict(os.environ, {"REVIEWBUDDY_CONFIG": str(self.path)}, clear=True):
            self.defaults = Settings()

    def test_compose_environment_overrides_the_gitlab_url(self) -> None:
        """Read the instance URL from the environment and keep the YAML defaults."""
        with patch.dict(os.environ, {
            "REVIEWBUDDY_CONFIG": str(self.path),
            "GITLAB__URL": "https://gitlab.example.test",
            "MODEL__ID": "",
        }, clear=True):
            settings = Settings()

        self.assertEqual(settings.gitlab.url, "https://gitlab.example.test")
        self.assertEqual(settings.gitlab.mode, "polling")
        self.assertEqual(settings.gitlab.poll_interval_seconds, 60)
        self.assertEqual(settings.model.id, self.defaults.model.id)

    def test_compose_can_override_the_openai_model(self) -> None:
        """Use a supplied model while reading the GitLab URL from YAML."""
        with patch.dict(os.environ, {
            "REVIEWBUDDY_CONFIG": str(self.path),
            "GITLAB__URL": "",
            "MODEL__ID": "alternate-model",
        }, clear=True):
            settings = Settings()

        self.assertEqual(settings.gitlab.url, self.defaults.gitlab.url)
        self.assertEqual(settings.model.id, "alternate-model")

    def test_repository_retention_can_be_overridden(self) -> None:
        """Read the default retention and allow overriding it in the environment."""
        self.assertEqual(self.defaults.review.repository_retention_days, 30)
        with patch.dict(os.environ, {
            "REVIEWBUDDY_CONFIG": str(self.path),
            "REVIEW__REPOSITORY_RETENTION_DAYS": "45",
        }, clear=True):
            self.assertEqual(Settings().review.repository_retention_days, 45)
