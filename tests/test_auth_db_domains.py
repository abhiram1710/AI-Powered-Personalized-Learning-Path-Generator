import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "AI POWERED PERSONALISED LEARNING PATH GENERATOR"))

import auth_db
from educational_path_recommendations import build_learning_path, load_recommendation_data
from streamlit.testing.v1 import AppTest


class _PsycopgPlaceholderCheckingConnection:
    def __init__(self, connection):
        self.connection = connection

    def execute(self, query, parameters=()):
        placeholders = 0
        position = 0
        while position < len(query):
            if query[position] != "%":
                position += 1
                continue
            if position + 1 == len(query):
                raise ValueError("Incomplete Psycopg placeholder")
            marker = query[position + 1]
            if marker == "%":
                position += 2
            elif marker in {"s", "b", "t"}:
                placeholders += 1
                position += 2
            else:
                raise ValueError(f"Invalid Psycopg placeholder: %{marker}")
        if placeholders != len(parameters):
            raise ValueError("Psycopg placeholder count does not match parameters")
        return self.connection.execute(query.replace("%%", "%"), parameters)


class _PostgresConnectionForTest(auth_db._PostgresConnection):
    def __init__(self, connection):
        self.connection = _PsycopgPlaceholderCheckingConnection(connection)


class _FakePostgresUniqueViolation(Exception):
    sqlstate = "23505"

    def __init__(self, constraint_name, table_name="users"):
        super().__init__("database detail must not reach the user")
        self.diag = SimpleNamespace(
            constraint_name=constraint_name,
            table_name=table_name,
        )


class _RaisingPostgresConnection:
    def __init__(self, error):
        self.error = error
        self.execute_count = 0
        self.commit_count = 0
        self.rollback_count = 0
        self.close_count = 0

    def execute(self, query, parameters=()):
        self.execute_count += 1
        raise self.error

    def commit(self):
        self.commit_count += 1

    def rollback(self):
        self.rollback_count += 1

    def close(self):
        self.close_count += 1


class RegisteredDomainTests(unittest.TestCase):
    def test_password_reset_url_uses_streamlit_secret_and_rejects_missing_url(self):
        with (
            patch.dict(os.environ, {"APP_BASE_URL": ""}),
            patch.object(
                auth_db.st,
                "secrets",
                {"APP_BASE_URL": "https://learning.example.streamlit.app/"},
            ),
        ):
            self.assertEqual(
                auth_db._app_base_url(),
                "https://learning.example.streamlit.app",
            )

        with (
            patch.dict(os.environ, {"APP_BASE_URL": ""}),
            patch.object(auth_db.st, "secrets", {}),
        ):
            with self.assertRaisesRegex(RuntimeError, "APP_BASE_URL"):
                auth_db._app_base_url()

    def test_streamlit_path_uses_registered_domain_after_login(self):
        app_path = REPOSITORY_ROOT / "streamlit_app.py"
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(auth_db, "DB_PATH", Path(directory) / "app-test.db"),
                patch.object(
                    auth_db, "LEGACY_DB_PATH", Path(directory) / "missing-legacy.db"
                ),
                patch.object(auth_db, "database_backend", return_value="sqlite"),
            ):
                app = AppTest.from_file(str(app_path)).run(timeout=30)
                fields = {
                    "Full name": "Integration Learner",
                    "Username": "integration-user",
                    "Email": "integration@example.test",
                    "Confirm password": "SafePassword123",
                    "Career goal": "Data Scientist",
                    "Areas of interest": "Python, model deployment",
                    "Current skills": "Python, Statistics",
                }
                for label, value in fields.items():
                    next(item for item in app.text_input if item.label == label).set_value(value)
                next(
                    item for item in app.text_input
                    if item.label == "Password" and item.key is None
                ).set_value("SafePassword123")
                next(
                    item for item in app.selectbox
                    if item.label == "Preferred learning level"
                ).select("Intermediate")
                next(
                    item for item in app.selectbox
                    if item.label == "Preferred learning domain"
                ).select("Artificial Intelligence and Machine Learning")
                next(
                    item for item in app.button if item.label == "Create account"
                ).click().run(timeout=30)

                next(
                    item for item in app.text_input if item.key == "login_identifier"
                ).set_value("integration-user")
                next(
                    item for item in app.text_input if item.key == "login_password"
                ).set_value("SafePassword123")
                next(item for item in app.button if item.label == "Login").click().run(
                    timeout=30
                )
                user = app.session_state["user_record"]
                self.assertEqual(
                    user["preferred_domain"],
                    "Artificial Intelligence and Machine Learning",
                )

                profile_page = next(
                    option
                    for option in app.radio[0].options
                    if "My Learning Profile" in option
                )
                app.radio[0].set_value(profile_page).run(timeout=30)
                next(
                    item for item in app.selectbox if item.label == "Academic branch"
                ).select("Computer Science and Engineering")
                next(
                    item for item in app.selectbox
                    if item.label == "Current learning level"
                ).select("Intermediate")
                next(
                    item for item in app.selectbox
                    if item.label == "Preferred learning mode"
                ).select("Hands-on projects")
                next(
                    item for item in app.multiselect
                    if item.label == "Topics you want to learn in your registered domain"
                ).select("Model Deployment and MLOps (T28)")
                next(
                    item for item in app.button
                    if item.label == "Generate learning path"
                ).click().run(timeout=30)

                user_id = user["id"]
                learner = app.session_state[f"educational_profile:{user_id}"]
                recommendation = app.session_state[f"educational_result:{user_id}"]
                topic_ids = [
                    step["topic_id"] for step in recommendation["recommendations"]
                ]
                self.assertEqual(
                    learner["target_domain"],
                    "Artificial Intelligence and Machine Learning",
                )
                self.assertIn("T28", topic_ids)
                self.assertNotIn("T02", topic_ids)
                self.assertNotIn("T06", topic_ids)
                self.assertFalse(
                    any(
                        item.label == "Preferred learning domain"
                        for item in app.selectbox
                    )
                )

                learning_path = next(
                    option for option in app.radio[0].options
                    if "Learning Path" in option
                )
                app.radio[0].set_value(learning_path).run(timeout=30)
                self.assertFalse(app.exception)
                self.assertTrue(app.get("link_button"))
                self.assertTrue(
                    any(
                        "Difficulty:" in item.value and "Duration:" in item.value
                        for item in app.caption
                    )
                )

    def test_registration_and_login_preserve_the_registered_domain(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "learning.db"
            with (
                patch.object(auth_db, "DB_PATH", database_path),
                patch.object(
                    auth_db, "LEGACY_DB_PATH", Path(directory) / "missing-legacy.db"
                ),
                patch.object(auth_db, "database_backend", return_value="sqlite"),
            ):
                auth_db.init_db()
                user_id = auth_db.register_user(
                    "Test Learner",
                    "domain-test",
                    "domain-test@example.test",
                    "SafePassword123",
                    "Cybersecurity Analyst",
                    "Network security",
                    "Linux, Networking",
                    "Beginner",
                    "Cybersecurity",
                )

                user = auth_db.authenticate("domain-test", "SafePassword123")
                with auth_db.connect() as db:
                    profile = json.loads(
                        db.execute(
                            "SELECT profile_data FROM user_profiles WHERE user_id=?",
                            (user_id,),
                        ).fetchone()["profile_data"]
                    )

        self.assertEqual(user["preferred_domain"], "Cybersecurity")
        self.assertGreater(user_id, 0)
        self.assertEqual(profile["preferred_domain"], "Cybersecurity")
        recommendation_data = load_recommendation_data(
            REPOSITORY_ROOT / "data"
        )
        recommendation = build_learning_path(
            {
                "target_domain": user["preferred_domain"],
                "current_level": user["preferred_level"],
                "known_skills": user["current_skills"].split(","),
            },
            recommendation_data,
        )
        self.assertIn("T30", recommendation["target_topic_ids"])
        self.assertNotIn("T10", recommendation["target_topic_ids"])

    def test_duplicate_username_and_email_are_friendly_on_sqlite(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(auth_db, "DB_PATH", Path(directory) / "duplicates.db"),
                patch.object(
                    auth_db, "LEGACY_DB_PATH", Path(directory) / "missing-legacy.db"
                ),
                patch.object(auth_db, "database_backend", return_value="sqlite"),
            ):
                auth_db.init_db()
                auth_db.register_user(
                    "Original User",
                    "existing-user",
                    "existing@example.test",
                    "SafePassword123",
                    "Data Scientist",
                    "",
                    "",
                    "Beginner",
                    "Data Science",
                )
                with self.assertRaisesRegex(ValueError, "username is already registered"):
                    auth_db.register_user(
                        "Other User",
                        "existing-user",
                        "other@example.test",
                        "SafePassword123",
                        "Data Scientist",
                        "",
                        "",
                        "Beginner",
                        "Data Science",
                    )
                with self.assertRaisesRegex(ValueError, "email address is already registered"):
                    auth_db.register_user(
                        "Other User",
                        "other-user",
                        "existing@example.test",
                        "SafePassword123",
                        "Data Scientist",
                        "",
                        "",
                        "Beginner",
                        "Data Science",
                    )
                with auth_db.connect() as db:
                    user_count = db.execute("SELECT COUNT(*) FROM users").fetchone()[0]
                    profile_count = db.execute(
                        "SELECT COUNT(*) FROM user_profiles"
                    ).fetchone()[0]

        self.assertEqual(user_count, 1)
        self.assertEqual(profile_count, 1)

    def test_postgres_unique_violations_are_friendly_and_roll_back(self):
        cases = (
            ("users_username_key", "username is already registered"),
            ("users_email_key", "email address is already registered"),
            ("users_pkey", "account record conflicts with existing data"),
        )
        for constraint_name, expected_message in cases:
            with self.subTest(constraint=constraint_name):
                connection = _RaisingPostgresConnection(
                    _FakePostgresUniqueViolation(constraint_name)
                )
                with (
                    patch.object(
                        auth_db, "database_backend", return_value="postgresql"
                    ),
                    patch.object(
                        auth_db, "_database_url", return_value="postgresql://test"
                    ),
                    patch.object(
                        auth_db, "_PostgresConnection", return_value=connection
                    ),
                ):
                    with self.assertRaisesRegex(
                        ValueError, expected_message
                    ) as raised:
                        auth_db.register_user(
                            "Test User",
                            "test-user",
                            "test@example.test",
                            "SafePassword123",
                            "Data Scientist",
                            "",
                            "",
                            "Beginner",
                            "Data Science",
                        )

                self.assertNotIn("database detail", str(raised.exception))
                self.assertNotIn(constraint_name, str(raised.exception))
                self.assertEqual(connection.execute_count, 1)
                self.assertEqual(connection.commit_count, 0)
                self.assertEqual(connection.rollback_count, 1)
                self.assertEqual(connection.close_count, 1)

    def test_legacy_career_goal_is_migrated_to_a_supported_domain(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "legacy.db"
            connection = sqlite3.connect(database_path)
            try:
                connection.execute(
                    "CREATE TABLE users ("
                    "id INTEGER PRIMARY KEY, full_name TEXT NOT NULL, "
                    "username TEXT UNIQUE NOT NULL, email TEXT UNIQUE NOT NULL, "
                    "password_hash TEXT NOT NULL, career_goal TEXT NOT NULL, "
                    "interests TEXT NOT NULL, current_skills TEXT NOT NULL, "
                    "preferred_level TEXT NOT NULL, created_at TEXT NOT NULL)"
                )
                connection.execute(
                    "INSERT INTO users VALUES "
                    "(1, 'Legacy Learner', 'legacy', 'legacy@example.test', "
                    "'unused', 'Data Scientist', '', '', 'Beginner', '2023-01-01')"
                )
                connection.execute(
                    "INSERT INTO users VALUES "
                    "(2, 'Unmapped Learner', 'unmapped', 'unmapped@example.test', "
                    "'unused', 'Product Manager', '', '', 'Beginner', '2023-01-01')"
                )
                connection.commit()
            finally:
                connection.close()

            with (
                patch.object(auth_db, "DB_PATH", database_path),
                patch.object(
                    auth_db, "LEGACY_DB_PATH", Path(directory) / "missing-legacy.db"
                ),
                patch.object(auth_db, "database_backend", return_value="sqlite"),
            ):
                auth_db.init_db()
                user = auth_db.get_user(1)
                unmapped_user = auth_db.get_user(2)

        self.assertEqual(user["preferred_domain"], "Data Science")
        self.assertIsNone(unmapped_user["preferred_domain"])

    def test_domain_backfill_runs_with_sqlite_and_psycopg_placeholders(self):
        career_goals = [
            (1, "Machine Learning Engineer", None),
            (2, "Data Scientist", None),
            (3, "Data Analytics Specialist", None),
            (4, "Cyber Security Analyst", None),
            (5, "Web Developer", None),
            (6, "Cloud Engineer", None),
            (7, "Software Engineer", None),
            (8, "Web Developer", "Cybersecurity"),
            (9, "Cloud Engineer", ""),
        ]
        expected_domains = {
            1: "Artificial Intelligence and Machine Learning",
            2: "Data Science",
            3: "Data Analytics",
            4: "Cybersecurity",
            5: "Web Development",
            6: "Cloud Computing",
            7: "Software Development",
            8: "Cybersecurity",
            9: "Cloud Computing",
        }

        for backend in ("sqlite", "postgresql"):
            with self.subTest(backend=backend):
                connection = sqlite3.connect(":memory:")
                connection.row_factory = sqlite3.Row
                connection.execute(
                    "CREATE TABLE users (id INTEGER PRIMARY KEY, career_goal TEXT, "
                    "preferred_domain TEXT)"
                )
                connection.executemany(
                    "INSERT INTO users(id, career_goal, preferred_domain) "
                    "VALUES (?, ?, ?)",
                    career_goals,
                )
                db = (
                    connection
                    if backend == "sqlite"
                    else _PostgresConnectionForTest(connection)
                )

                auth_db._backfill_preferred_domains(db)

                rows = connection.execute(
                    "SELECT id, preferred_domain FROM users ORDER BY id"
                ).fetchall()
                self.assertEqual(len(rows), len(career_goals))
                self.assertEqual(
                    {row["id"]: row["preferred_domain"] for row in rows},
                    expected_domains,
                )
                connection.close()

    def test_registration_rejects_an_unsupported_domain(self):
        with self.assertRaisesRegex(ValueError, "supported learning domain"):
            auth_db.register_user(
                "Test Learner",
                "invalid-domain",
                "invalid-domain@example.test",
                "SafePassword123",
                "Data Analyst",
                "",
                "",
                "Beginner",
                "Unlisted domain",
            )


if __name__ == "__main__":
    unittest.main()
