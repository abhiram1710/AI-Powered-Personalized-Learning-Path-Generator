"""Portable loaders and prerequisite-aware recommendations for educational exports."""

from __future__ import annotations

import csv
import heapq
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


EDUCATIONAL_FILES = {
    "catalogue": "complete_course_catalogue.csv",
    "mapped_courses": "mapped_educational_dataset.csv",
    "verified_courses": "verified_course_catalogue.csv",
    "branches": "academic_branch_catalogue.csv",
    "documentation": "dataset_documentation.csv",
    "profiles": "synthetic_learner_profiles.json",
    "train_profiles": "train_profiles.json",
    "development_profiles": "development_profiles.json",
    "test_profiles": "test_profiles.json",
}
GRAPH_FILES = {
    "topics": "topic_nodes.csv",
    "edges": "prerequisite_edges.csv",
    "course_mapping": "course_topic_mapping.csv",
    "career_mapping": "career_topic_mapping.json",
}
EVALUATION_FILES = (
    "prerequisite_validation.csv",
    "target_topic_coverage.csv",
    "learner_workload_evaluation.csv",
    "topic_recommendation_summary.csv",
    "course_diversity_summary.csv",
)

CSV_COLUMNS = {
    "complete_course_catalogue.csv": {
        "course_id", "name", "institution", "average_rating", "review_count", "knowledge"
    },
    "mapped_educational_dataset.csv": {
        "course_id", "name", "institution", "average_rating", "review_count",
        "knowledge", "topic_id", "mapping_method", "provenance", "topic_name",
        "domain", "description", "difficulty", "learning_objectives",
        "estimated_hours", "prerequisite_topic_ids", "prerequisite_topics",
    },
    "verified_course_catalogue.csv": {
        "course_id", "name", "provider", "institution", "course_url",
        "domain", "primary_skill", "skills_covered", "difficulty",
        "estimated_duration", "cost", "topic_id", "description",
        "prerequisites",
    },
    "academic_branch_catalogue.csv": {"branch_id", "academic_branch"},
    "dataset_documentation.csv": {
        "dataset", "records", "description", "source", "label_status"
    },
    "topic_nodes.csv": {
        "topic_id", "topic_name", "domain", "description", "difficulty",
        "learning_objectives", "estimated_hours",
    },
    "prerequisite_edges.csv": {
        "prerequisite_topic_id", "dependent_topic_id", "relationship", "provenance"
    },
    "course_topic_mapping.csv": {
        "course_name", "institution", "topic_id", "mapping_method", "provenance"
    },
    "prerequisite_validation.csv": {
        "learner_id", "recommendation_count", "prerequisite_errors", "validation_status"
    },
    "target_topic_coverage.csv": {
        "learner_id", "expected_topics", "recommended_topics", "missing_topics",
        "coverage_status",
    },
    "learner_workload_evaluation.csv": {
        "learner_id", "target_domain", "available_hours_per_week",
        "recommended_topics", "total_learning_hours", "estimated_weeks",
    },
    "topic_recommendation_summary.csv": {
        "learner_id", "academic_branch", "learning_goal", "topic_id", "topic_name",
        "course_count", "course_status",
    },
    "course_diversity_summary.csv": {
        "topic_id", "topic_name", "unique_courses", "institutions"
    },
}

SUPPORTED_DOMAINS = (
    "Artificial Intelligence and Machine Learning",
    "Data Science",
    "Data Analytics",
    "Web Development",
    "Cloud Computing",
    "Cybersecurity",
    "Software Development",
)

DOMAIN_TOPIC_IDS = {
    "artificialintelligenceandmachinelearning": (
        "T10", "T11", "T12", "T13", "T14", "T15", "T16", "T17", "T28",
    ),
    "aiandml": (
        "T10", "T11", "T12", "T13", "T14", "T15", "T16", "T17", "T28",
    ),
    "datascience": ("T04", "T05", "T06", "T07", "T08", "T09", "T18"),
    "dataanalytics": ("T04", "T06", "T07", "T08", "T09", "T18"),
    "webdevelopment": ("T19", "T20", "T21", "T22", "T23"),
    "cloudcomputing": ("T24", "T25", "T26", "T27"),
    "cybersecurity": ("T30", "T31", "T32", "T33"),
    "softwaredevelopment": (
        "T01", "T02", "T03", "T19", "T20", "T21", "T22", "T23", "T29",
    ),
}

PROFILE_COLUMNS = {
    "learner_id",
    "academic_branch",
    "branch_id",
    "target_domain",
    "current_level",
    "known_skills",
    "known_topic_ids",
    "target_skills",
    "target_topic_ids",
    "learning_goal",
    "learning_interests",
    "preferred_learning_mode",
    "available_hours_per_week",
    "recommended_courses",
    "data_type",
}


@dataclass(frozen=True)
class RecommendationData:
    data_root: Path
    catalogue: tuple[dict[str, str], ...]
    mapped_courses: tuple[dict[str, str], ...]
    verified_courses: tuple[dict[str, str], ...]
    branches: tuple[dict[str, str], ...]
    documentation: tuple[dict[str, str], ...]
    topics: tuple[dict[str, str], ...]
    edges: tuple[dict[str, str], ...]
    graph_course_mapping: tuple[dict[str, str], ...]
    career_mapping: dict[str, Any]
    profiles: tuple[dict[str, Any], ...]
    train_profiles: tuple[dict[str, Any], ...]
    development_profiles: tuple[dict[str, Any], ...]
    test_profiles: tuple[dict[str, Any], ...]
    evaluation: dict[str, tuple[dict[str, str], ...]]


def _read_csv(path: Path, required_columns: set[str]) -> tuple[dict[str, str], ...]:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)):
            raise ValueError(f"{path.name} contains duplicate column names.")
        missing = required_columns - set(columns)
        if missing:
            raise ValueError(
                f"{path.name} is missing required columns: {', '.join(sorted(missing))}"
            )
        rows = []
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"{path.name} has an inconsistent CSV row at line {line_number}."
                )
            rows.append(dict(row))
    return tuple(rows)


def _read_json_records(path: Path) -> tuple[dict[str, Any], ...]:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError(f"{path.name} must contain a JSON array of objects.")
    for index, row in enumerate(data):
        missing = PROFILE_COLUMNS - set(row)
        if missing:
            raise ValueError(
                f"{path.name} record {index} is missing fields: "
                f"{', '.join(sorted(missing))}"
            )
    return tuple(data)


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    return data


def _profile_topic_ids(profile: dict[str, Any], field: str) -> list[str]:
    value = profile.get(field, [])
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{field} for learner {profile.get('learner_id')} must be a list.")
    return [str(topic_id) for topic_id in value]


def _validate_data(data: RecommendationData) -> None:
    node_ids = [str(row["topic_id"]) for row in data.topics]
    node_id_set = set(node_ids)
    if len(node_ids) != len(node_id_set):
        raise ValueError("topic_nodes.csv contains duplicate topic_id values.")

    for row in data.topics:
        try:
            hours = float(row["estimated_hours"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Topic {row['topic_id']} has invalid estimated_hours."
            ) from error
        if not math.isfinite(hours) or hours < 0:
            raise ValueError(f"Topic {row['topic_id']} has invalid estimated_hours.")

    edge_pairs = set()
    for edge in data.edges:
        prerequisite = str(edge["prerequisite_topic_id"])
        dependent = str(edge["dependent_topic_id"])
        if prerequisite not in node_id_set or dependent not in node_id_set:
            raise ValueError(
                f"Prerequisite edge references an unknown topic: "
                f"{prerequisite} -> {dependent}"
            )
        pair = prerequisite, dependent
        if pair in edge_pairs:
            raise ValueError(f"Duplicate prerequisite edge: {prerequisite} -> {dependent}")
        edge_pairs.add(pair)

    catalogue_ids = {row["course_id"] for row in data.catalogue}
    if len(catalogue_ids) != len(data.catalogue):
        raise ValueError("complete_course_catalogue.csv has duplicate course_id values.")
    verified_ids = [row["course_id"] for row in data.verified_courses]
    if len(verified_ids) != len(set(verified_ids)):
        raise ValueError("verified_course_catalogue.csv has duplicate course_id values.")
    duplicate_ids = set(verified_ids) & catalogue_ids
    if duplicate_ids:
        raise ValueError(
            "Verified course IDs already exist in the original catalogue: "
            + ", ".join(sorted(duplicate_ids))
        )
    supported_domains = {domain.casefold() for domain in SUPPORTED_DOMAINS}
    verified_urls = set()
    for row in data.verified_courses:
        if row["topic_id"] not in node_id_set:
            raise ValueError(
                f"Verified course {row['course_id']} references unknown topic "
                f"{row['topic_id']}."
            )
        if row["domain"].casefold() not in supported_domains:
            raise ValueError(
                f"Verified course {row['course_id']} uses unsupported domain "
                f"{row['domain']}."
            )
        parsed_url = urlsplit(row["course_url"].strip())
        if parsed_url.scheme != "https" or not parsed_url.hostname:
            raise ValueError(f"Verified course {row['course_id']} has an invalid URL.")
        normalized_url = (
            f"{parsed_url.scheme}://{parsed_url.netloc}{parsed_url.path}"
        ).rstrip("/").casefold()
        if normalized_url in verified_urls:
            raise ValueError(
                f"Verified course catalogue contains a duplicate URL: {row['course_url']}"
            )
        verified_urls.add(normalized_url)
        if not all(
            row[field].strip()
            for field in ("provider", "skills_covered", "difficulty", "estimated_duration", "cost")
        ):
            raise ValueError(f"Verified course {row['course_id']} is missing catalog metadata.")
        if row["difficulty"].casefold() not in {"beginner", "intermediate", "advanced"}:
            raise ValueError(
                f"Verified course {row['course_id']} has an unsupported difficulty."
            )
    for row in data.mapped_courses:
        if row["topic_id"] not in node_id_set:
            raise ValueError(
                f"Mapped course {row['course_id']} references unknown topic "
                f"{row['topic_id']}."
            )
        if row["course_id"] not in catalogue_ids:
            raise ValueError(
                f"Mapped course ID {row['course_id']} is absent from the catalogue."
            )

    graph_mapping_keys = [
        (row["course_name"].strip().casefold(), row["topic_id"])
        for row in data.graph_course_mapping
    ]
    if len(graph_mapping_keys) != len(set(graph_mapping_keys)):
        raise ValueError("course_topic_mapping.csv contains duplicate course-topic mappings.")
    graph_mapping_key_set = set(graph_mapping_keys)
    for row in data.graph_course_mapping:
        if row["topic_id"] not in node_id_set:
            raise ValueError(
                f"Graph course mapping references unknown topic {row['topic_id']}."
            )
    for row in data.verified_courses:
        mapping_key = row["name"].strip().casefold(), row["topic_id"]
        if mapping_key not in graph_mapping_key_set:
            raise ValueError(
                f"Verified course {row['course_id']} is missing its graph course-topic mapping."
            )

    career_mapping = data.career_mapping
    careers = career_mapping.get("careers")
    skill_topic_map = career_mapping.get("skill_topic_map")
    if not isinstance(careers, dict) or not isinstance(skill_topic_map, dict):
        raise ValueError("career_topic_mapping.json must contain careers and skill_topic_map objects.")
    for career, details in careers.items():
        if not isinstance(details, dict):
            raise ValueError(f"Career mapping for {career} must be an object.")
        unknown = set(map(str, details.get("ordered_topic_ids", []))) - node_id_set
        if unknown:
            raise ValueError(
                f"Career {career} references unknown topics: {', '.join(sorted(unknown))}"
            )
    unknown_skill_topics = {
        str(topic_id)
        for topic_id in skill_topic_map.values()
        if str(topic_id) not in node_id_set
    }
    if unknown_skill_topics:
        raise ValueError(
            "Skill-topic mapping references unknown topics: "
            + ", ".join(sorted(unknown_skill_topics))
        )

    branches = {row["branch_id"] for row in data.branches}
    profile_sets = {
        "all": data.profiles,
        "train": data.train_profiles,
        "development": data.development_profiles,
        "test": data.test_profiles,
    }
    learner_ids: dict[str, set[str]] = {}
    for name, profiles in profile_sets.items():
        ids = [str(profile["learner_id"]) for profile in profiles]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name} profile data contains duplicate learner IDs.")
        learner_ids[name] = set(ids)
        for profile in profiles:
            if profile.get("branch_id") not in branches:
                raise ValueError(
                    f"Learner {profile['learner_id']} references unknown branch "
                    f"{profile.get('branch_id')}."
                )
            if name == "all" and profile.get("data_type") != "synthetic":
                raise ValueError(
                    f"Learner {profile['learner_id']} is not labeled synthetic."
                )
            for field in ("known_topic_ids", "target_topic_ids"):
                unknown = set(_profile_topic_ids(profile, field)) - node_id_set
                if unknown:
                    raise ValueError(
                        f"Learner {profile['learner_id']} has unknown {field}: "
                        f"{', '.join(sorted(unknown))}"
                    )

    splits = ("train", "development", "test")
    for index, left in enumerate(splits):
        for right in splits[index + 1:]:
            overlap = learner_ids[left] & learner_ids[right]
            if overlap:
                raise ValueError(
                    f"Learner profiles overlap between {left} and {right}: "
                    f"{', '.join(sorted(overlap))}"
                )
    if set.union(*(learner_ids[name] for name in splits)) != learner_ids["all"]:
        raise ValueError("Train/development/test profiles do not partition all profiles.")

    topological_topic_order(data)


def load_recommendation_data(data_root: Path | str | None = None) -> RecommendationData:
    """Load and validate all exported educational, graph, profile, and evaluation data."""
    root = Path(data_root) if data_root is not None else Path(__file__).resolve().parent / "data"

    educational = root / "educational_dataset"
    graph = root / "knowledge_graph"
    evaluation_dir = root / "evaluation"

    educational_csvs = {
        name: _read_csv(educational / filename, CSV_COLUMNS[filename])
        for name, filename in EDUCATIONAL_FILES.items()
        if filename.endswith(".csv")
    }
    graph_csvs = {
        name: _read_csv(graph / filename, CSV_COLUMNS[filename])
        for name, filename in GRAPH_FILES.items()
        if filename.endswith(".csv")
    }
    evaluation = {
        filename: _read_csv(evaluation_dir / filename, CSV_COLUMNS[filename])
        for filename in EVALUATION_FILES
    }

    data = RecommendationData(
        data_root=root,
        catalogue=educational_csvs["catalogue"],
        mapped_courses=educational_csvs["mapped_courses"],
        verified_courses=educational_csvs["verified_courses"],
        branches=educational_csvs["branches"],
        documentation=educational_csvs["documentation"],
        topics=graph_csvs["topics"],
        edges=graph_csvs["edges"],
        graph_course_mapping=graph_csvs["course_mapping"],
        career_mapping=_read_json_object(graph / GRAPH_FILES["career_mapping"]),
        profiles=_read_json_records(educational / EDUCATIONAL_FILES["profiles"]),
        train_profiles=_read_json_records(educational / EDUCATIONAL_FILES["train_profiles"]),
        development_profiles=_read_json_records(
            educational / EDUCATIONAL_FILES["development_profiles"]
        ),
        test_profiles=_read_json_records(educational / EDUCATIONAL_FILES["test_profiles"]),
        evaluation=evaluation,
    )
    _validate_data(data)
    return data


def topological_topic_order(data: RecommendationData) -> list[str]:
    """Return a stable topological order using only the exported prerequisite edges."""
    node_order = [str(row["topic_id"]) for row in data.topics]
    node_index = {topic_id: index for index, topic_id in enumerate(node_order)}
    adjacency: dict[str, list[str]] = {topic_id: [] for topic_id in node_order}
    indegree = {topic_id: 0 for topic_id in node_order}

    for edge in data.edges:
        prerequisite = str(edge["prerequisite_topic_id"])
        dependent = str(edge["dependent_topic_id"])
        adjacency[prerequisite].append(dependent)
        indegree[dependent] += 1

    ready = [
        (node_index[topic_id], topic_id)
        for topic_id, degree in indegree.items()
        if degree == 0
    ]
    heapq.heapify(ready)
    ordered = []
    while ready:
        _, topic_id = heapq.heappop(ready)
        ordered.append(topic_id)
        for dependent in adjacency[topic_id]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, (node_index[dependent], dependent))

    if len(ordered) != len(node_order):
        raise ValueError("Prerequisite graph contains a cycle.")
    return ordered


def _normalise(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())


def _as_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def _resolve_targets(
    learner: dict[str, Any], data: RecommendationData
) -> tuple[list[str], list[str]]:
    explicit = _profile_topic_ids(learner, "target_topic_ids")
    if explicit:
        return list(dict.fromkeys(explicit)), []

    skill_topic_map = {
        _normalise(skill): str(topic_id)
        for skill, topic_id in data.career_mapping["skill_topic_map"].items()
    }
    target_skills = _as_strings(learner.get("target_skills"))
    if not target_skills:
        context = " ".join(
            item
            for field in ("learning_goal", "learning_interests")
            for item in _as_strings(learner.get(field))
        )
        target_skills = [
            skill
            for skill in data.career_mapping["skill_topic_map"]
            if re.search(
                rf"(?<![a-z0-9]){re.escape(str(skill).casefold())}(?![a-z0-9])",
                context.casefold(),
            )
        ]
    if target_skills:
        targets = []
        unmapped = []
        for skill in target_skills:
            topic_id = skill_topic_map.get(_normalise(skill))
            if topic_id is None:
                unmapped.append(skill)
            else:
                targets.append(topic_id)
        if targets:
            return list(dict.fromkeys(targets)), unmapped
        raise ValueError(
            "No target skills map to graph topics for learner "
            f"{learner.get('learner_id', '<custom>')}: {', '.join(unmapped)}"
        )

    domain = _normalise(learner.get("target_domain", learner.get("career_goal", "")))
    for career, details in data.career_mapping["careers"].items():
        if _normalise(career) == domain:
            targets = list(dict.fromkeys(map(str, details.get("ordered_topic_ids", []))))
            if targets:
                return targets, list(map(str, details.get("unmapped_skills", [])))

    domain_topics = DOMAIN_TOPIC_IDS.get(domain)
    if domain_topics:
        return list(domain_topics), []

    raise ValueError(
        "Provide target_topic_ids, mapped target_skills, or a target_domain "
        "listed in career_topic_mapping.json."
    )


def _resolve_known_topics(learner: dict[str, Any], data: RecommendationData) -> list[str]:
    explicit = _profile_topic_ids(learner, "known_topic_ids")
    if explicit:
        return list(dict.fromkeys(explicit))

    skill_topic_map = {
        _normalise(skill): str(topic_id)
        for skill, topic_id in data.career_mapping["skill_topic_map"].items()
    }
    return list(
        dict.fromkeys(
            topic_id
            for skill in _as_strings(learner.get("known_skills"))
            if (topic_id := skill_topic_map.get(_normalise(skill))) is not None
        )
    )


def _course_rating(course: dict[str, str]) -> float:
    try:
        rating = float(course.get("average_rating", ""))
    except (TypeError, ValueError):
        return float("-inf")
    return rating if math.isfinite(rating) else float("-inf")


def _course_priority(course: dict[str, str], learner: dict[str, Any]) -> tuple[int, int, int, float]:
    learner_level = _normalise(learner.get("current_level"))
    course_level = _normalise(course.get("difficulty", course.get("level", "")))
    context_terms = set(
        re.findall(
            r"[a-z0-9]+",
            " ".join(
                item
                for field in ("learning_goal", "learning_interests", "target_skills")
                for item in _as_strings(learner.get(field))
            ).casefold(),
        )
    )
    course_text = " ".join(
        str(course.get(field, ""))
        for field in (
            "name", "description", "learning_objectives", "skills_covered",
            "primary_skill", "knowledge",
        )
    ).casefold()
    course_terms = set(re.findall(r"[a-z0-9]+", course_text))
    interest_overlap = len(
        {term for term in context_terms if len(term) > 2} & course_terms
    )
    has_verified_url = int(str(course.get("course_url", "")).startswith("https://"))
    return (
        int(bool(learner_level) and learner_level == course_level),
        interest_overlap,
        has_verified_url,
        _course_rating(course),
    )


def domain_topic_ids(domain: str, data: RecommendationData) -> tuple[str, ...]:
    """Return the graph topics belonging to a supported registration domain."""
    topic_ids = DOMAIN_TOPIC_IDS.get(_normalise(domain))
    if topic_ids is None:
        raise ValueError(f"Unsupported learning domain: {domain}")
    available = {str(row["topic_id"]) for row in data.topics}
    unknown = set(topic_ids) - available
    if unknown:
        raise ValueError(
            f"Domain {domain} references unknown graph topics: "
            + ", ".join(sorted(unknown))
        )
    return topic_ids


def _hours(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return parsed if math.isfinite(parsed) and parsed >= 0 else 0.0


def build_learning_path(
    learner: dict[str, Any], data: RecommendationData
) -> dict[str, Any]:
    """Resolve topics, include unmet prerequisites, then select mapped courses per topic."""
    topics_by_id = {str(row["topic_id"]): row for row in data.topics}
    node_ids = set(topics_by_id)
    known_topics = _resolve_known_topics(learner, data)
    target_topics, unmapped_target_skills = _resolve_targets(learner, data)

    invalid = (set(known_topics) | set(target_topics)) - node_ids
    if invalid:
        raise ValueError(f"Learner references unknown topic IDs: {', '.join(sorted(invalid))}")

    prerequisites: dict[str, list[str]] = {topic_id: [] for topic_id in node_ids}
    for edge in data.edges:
        prerequisites[str(edge["dependent_topic_id"])].append(
            str(edge["prerequisite_topic_id"])
        )

    required = set()
    pending = list(target_topics)
    while pending:
        topic_id = pending.pop()
        if topic_id in required:
            continue
        required.add(topic_id)
        pending.extend(prerequisites[topic_id])
    required.difference_update(known_topics)

    course_rows: dict[str, list[dict[str, str]]] = {
        topic_id: [] for topic_id in node_ids
    }
    seen_courses: dict[str, set[str]] = {topic_id: set() for topic_id in node_ids}
    course_sources = list(data.mapped_courses)
    topic_by_id = {str(row["topic_id"]): row for row in data.topics}
    for row in data.verified_courses:
        topic = topic_by_id[row["topic_id"]]
        course_sources.append({
            **row,
            "course_name": row["name"],
            "topic_name": topic["topic_name"],
            "institution": row["institution"],
            "average_rating": "",
            "review_count": "",
            "knowledge": row["description"],
            "mapping_method": "verified_course_catalogue",
            "provenance": row["course_url"],
            "learning_objectives": row["skills_covered"],
            "estimated_hours": topic["estimated_hours"],
            "prerequisite_topic_ids": "[]",
            "prerequisite_topics": "[]",
        })
    for row in course_sources:
        topic_id = str(row["topic_id"])
        course_id = str(row["course_id"])
        if course_id not in seen_courses[topic_id]:
            course_rows[topic_id].append(row)
            seen_courses[topic_id].add(course_id)

    recommendations = []
    used_course_ids: set[str] = set()
    for sequence, topic_id in enumerate(
        (topic_id for topic_id in topological_topic_order(data) if topic_id in required),
        start=1,
    ):
        node = topics_by_id[topic_id]
        courses = [
            course for course in course_rows[topic_id]
            if str(course["course_id"]) not in used_course_ids
        ]
        courses.sort(
            key=lambda course: _course_priority(course, learner),
            reverse=True,
        )
        used_course_ids.update(str(course["course_id"]) for course in courses)
        recommendations.append({
            "sequence": sequence,
            "topic_id": topic_id,
            "topic_name": node["topic_name"],
            "domain": node["domain"],
            "difficulty": node["difficulty"],
            "estimated_hours": _hours(node["estimated_hours"]),
            "prerequisite_topic_ids": prerequisites[topic_id],
            "courses": courses,
            "course_status": "Available" if courses else "No mapped course",
        })

    total_hours = sum(row["estimated_hours"] for row in recommendations)
    try:
        weekly_hours = float(learner.get("available_hours_per_week", ""))
    except (TypeError, ValueError):
        weekly_hours = 0.0
    estimated_weeks = (
        round(total_hours / weekly_hours, 2)
        if math.isfinite(weekly_hours) and weekly_hours > 0
        else None
    )

    return {
        "learner_id": learner.get("learner_id"),
        "known_topic_ids": known_topics,
        "target_topic_ids": target_topics,
        "unmapped_target_skills": unmapped_target_skills,
        "recommendations": recommendations,
        "total_learning_hours": total_hours,
        "available_hours_per_week": weekly_hours,
        "estimated_weeks": estimated_weeks,
    }


def validate_learning_path(
    recommendation: dict[str, Any], data: RecommendationData
) -> list[str]:
    known = set(recommendation["known_topic_ids"])
    rows = recommendation["recommendations"]
    positions = {row["topic_id"]: row["sequence"] for row in rows}
    errors = []

    for target in recommendation["target_topic_ids"]:
        if target not in known and target not in positions:
            errors.append(f"Target topic {target} is not in the learning path.")

    for row in rows:
        course_ids = [
            str(course["course_id"])
            for course in row["courses"]
            if str(course.get("course_id", "")).strip()
        ]
        if len(course_ids) != len(set(course_ids)):
            errors.append(f"{row['topic_id']}: duplicate course recommendations.")
        for prerequisite in row["prerequisite_topic_ids"]:
            if prerequisite in known:
                continue
            if prerequisite not in positions:
                errors.append(
                    f"{row['topic_id']}: missing prerequisite {prerequisite}."
                )
            elif positions[prerequisite] >= positions[row["topic_id"]]:
                errors.append(
                    f"{row['topic_id']}: prerequisite {prerequisite} is not earlier."
                )
    return errors


def evaluate_profiles(
    profiles: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    data: RecommendationData,
) -> list[dict[str, Any]]:
    """Evaluate one profile split at a time; missing course mappings remain visible."""
    results = []
    for profile in profiles:
        recommendation = build_learning_path(profile, data)
        errors = validate_learning_path(recommendation, data)
        known = set(recommendation["known_topic_ids"])
        targets = set(recommendation["target_topic_ids"])
        recommended = {
            row["topic_id"] for row in recommendation["recommendations"]
        }
        missing_targets = targets - known - recommended
        missing_courses = sum(
            row["course_status"] == "No mapped course"
            for row in recommendation["recommendations"]
        )
        results.append({
            "learner_id": profile["learner_id"],
            "target_topic_count": len(targets - known),
            "recommended_topic_count": len(recommended),
            "missing_target_topic_ids": sorted(missing_targets),
            "prerequisite_errors": errors,
            "topics_without_courses": missing_courses,
            "total_learning_hours": recommendation["total_learning_hours"],
            "estimated_weeks": recommendation["estimated_weeks"],
            "validation_status": "PASS" if not errors else "FAIL",
            "coverage_status": "PASS" if not missing_targets else "FAIL",
        })
    return results
