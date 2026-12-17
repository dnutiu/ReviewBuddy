"""Verify DeepAgents review skill discovery and read-only loading."""

import pytest

from reviewbuddy.application.ports import ReviewFailure
from reviewbuddy.infrastructure.skills import load_review_skills


def test_loads_default_skills_from_repository_skills_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("REVIEWBUDDY_SKILLS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    skills = load_review_skills()

    assert set(skills.get_skill_names()) == {
        "review-compatibility",
        "review-correctness",
        "review-security",
        "review-structure",
        "review-testing",
    }
    assert skills.middleware is not None
    assert skills.tool is not None
    assert "Correctness review" in skills.tool.invoke({"skill": "review-correctness"})
    assert "Defensive security review" in skills.tool.invoke(
        {"skill": "/review-security/SKILL.md"}
    )


def test_loads_skills_from_working_directory_skills_folder(tmp_path, monkeypatch):
    skill_dir = tmp_path / "skills" / "review-api-conventions"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: review-api-conventions\n"
        "description: Check the team's API conventions.\n---\n\n"
        "Check pagination on new list endpoints.\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("REVIEWBUDDY_SKILLS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    skills = load_review_skills()

    assert set(skills.get_skill_names()) == {"review-api-conventions"}
    assert skills.get_skill_instructions("review-api-conventions") == (
        "Check pagination on new list endpoints."
    )


def test_loads_only_skills_from_configured_skills_directory(tmp_path, monkeypatch):
    skill_dir = tmp_path / "review-api-conventions"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: review-api-conventions\n"
        "description: Check the team's API conventions.\n---\n\n"
        "Check pagination on new list endpoints.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REVIEWBUDDY_SKILLS_DIR", str(tmp_path))

    skills = load_review_skills()

    assert set(skills.get_skill_names()) == {"review-api-conventions"}
    assert skills.tool is not None
    assert (
        skills.tool.invoke({"skill": "review-api-conventions"})
        == "Check pagination on new list endpoints."
    )


def test_load_skill_rejects_unknown_names_and_path_traversal(tmp_path, monkeypatch):
    skill_dir = tmp_path / "review-api-conventions"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: review-api-conventions\n"
        "description: Check the team's API conventions.\n---\n\n"
        "Check pagination.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REVIEWBUDDY_SKILLS_DIR", str(tmp_path))

    skills = load_review_skills()

    assert skills.tool is not None
    result = skills.tool.invoke({"skill": "../../etc/passwd"})
    assert "Unknown review skill" in result
    assert "review-api-conventions" in result


def test_reports_a_missing_skills_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("REVIEWBUDDY_SKILLS_DIR", str(tmp_path / "missing"))

    with pytest.raises(ReviewFailure, match="REVIEWBUDDY_SKILLS_DIR"):
        load_review_skills()
