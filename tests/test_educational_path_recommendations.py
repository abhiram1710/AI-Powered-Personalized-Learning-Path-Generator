import unittest

from educational_path_recommendations import (
    SUPPORTED_DOMAINS,
    build_learning_path,
    domain_topic_ids,
    evaluate_profiles,
    load_recommendation_data,
    validate_learning_path,
)


class EducationalPathRecommendationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_recommendation_data()

    def test_exports_load_with_expected_counts_and_disjoint_splits(self):
        self.assertEqual(len(self.data.catalogue), 604)
        self.assertEqual(len(self.data.mapped_courses), 112)
        self.assertEqual(len({row["course_id"] for row in self.data.mapped_courses}), 88)
        self.assertEqual(len(self.data.topics), 33)
        self.assertEqual(len(self.data.edges), 47)
        self.assertEqual(len(self.data.verified_courses), 27)
        self.assertEqual(len(self.data.profiles), 100)
        self.assertEqual(len(self.data.train_profiles), 60)
        self.assertEqual(len(self.data.development_profiles), 20)
        self.assertEqual(len(self.data.test_profiles), 20)

    def test_known_topics_are_not_repeated_and_path_follows_prerequisites(self):
        learner = next(
            profile for profile in self.data.profiles
            if profile["learner_id"] == "L003"
        )
        result = build_learning_path(learner, self.data)
        topic_ids = [row["topic_id"] for row in result["recommendations"]]
        self.assertEqual(topic_ids, ["T19", "T21"])
        self.assertEqual(validate_learning_path(result, self.data), [])

    def test_verified_course_is_available_for_previously_unmapped_topic(self):
        result = build_learning_path(
            {"target_topic_ids": ["T22"], "known_topic_ids": []},
            self.data,
        )
        topic = next(
            row for row in result["recommendations"]
            if row["topic_id"] == "T22"
        )
        self.assertEqual(topic["course_status"], "Available")
        self.assertTrue(any(
            course["course_id"] == "fullstack-open"
            for course in topic["courses"]
        ))

    def test_registered_domains_have_course_covered_prerequisite_paths(self):
        for domain in SUPPORTED_DOMAINS:
            with self.subTest(domain=domain):
                topic_ids = set(domain_topic_ids(domain, self.data))
                result = build_learning_path(
                    {
                        "learner_id": domain,
                        "target_domain": domain,
                        "current_level": "Beginner",
                    },
                    self.data,
                )
                recommendations = result["recommendations"]
                self.assertTrue(topic_ids.issubset(result["target_topic_ids"]))
                self.assertTrue(all(row["courses"] for row in recommendations))
                self.assertEqual(validate_learning_path(result, self.data), [])
                course_ids = [
                    course["course_id"]
                    for row in recommendations
                    for course in row["courses"]
                ]
                self.assertEqual(len(course_ids), len(set(course_ids)))

    def test_development_and_test_splits_are_evaluated_independently(self):
        development = evaluate_profiles(self.data.development_profiles, self.data)
        test = evaluate_profiles(self.data.test_profiles, self.data)
        self.assertEqual(len(development), 20)
        self.assertEqual(len(test), 20)
        self.assertEqual(
            {row["learner_id"] for row in development}
            & {row["learner_id"] for row in test},
            set(),
        )
        self.assertTrue(all(row["validation_status"] == "PASS" for row in development))
        self.assertTrue(all(row["coverage_status"] == "PASS" for row in development))
        self.assertTrue(all(row["validation_status"] == "PASS" for row in test))
        self.assertTrue(all(row["coverage_status"] == "PASS" for row in test))


if __name__ == "__main__":
    unittest.main()
