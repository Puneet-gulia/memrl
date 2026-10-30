"""Synthetic fact and query generation for the MemRL environment."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional


# ──────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Fact:
    """A single piece of information in the stream."""

    fact_id: int
    text: str
    topic: int
    importance: float  # Ground-truth importance [0, 1]
    noisy_importance: float  # Observable noisy importance
    timestamp: int  # Step at which the fact was generated
    supersedes: Optional[int] = None  # fact_id this supersedes, if any
    is_irrelevant: bool = False
    is_superseded: bool = False  # Set when a newer fact replaces this one


@dataclass
class Query:
    """A query that requires previously encountered facts."""

    query_id: int
    text: str
    topic: int
    required_fact_ids: list[int] = field(default_factory=list)
    timestamp: int = 0


# ──────────────────────────────────────────────────────────────────────
# Fact / query templates
# ──────────────────────────────────────────────────────────────────────

TOPIC_NAMES = [
    "programming",
    "food",
    "travel",
    "health",
    "finance",
]

# Templates per topic: (fact_template, query_template)
TEMPLATES: dict[int, list[tuple[str, str, str]]] = {
    0: [  # programming
        ("The user prefers {lang}.", "What programming language does the user prefer?", "The user prefers {lang}."),
        ("The user's IDE is {ide}.", "What IDE does the user use?", "The user's IDE is {ide}."),
        ("The user is working on a {proj} project.", "What project is the user working on?", "The user is working on a {proj} project."),
        ("The user uses {vcs} for version control.", "What version control system does the user use?", "The user uses {vcs} for version control."),
        ("The user's preferred OS is {os}.", "What operating system does the user prefer?", "The user's preferred OS is {os}."),
    ],
    1: [  # food
        ("The user's favourite cuisine is {cuisine}.", "What is the user's favourite cuisine?", "The user's favourite cuisine is {cuisine}."),
        ("The user is allergic to {allergen}.", "What food allergies does the user have?", "The user is allergic to {allergen}."),
        ("The user prefers {diet} diet.", "What diet does the user follow?", "The user prefers {diet} diet."),
        ("The user's favourite restaurant is {restaurant}.", "What is the user's favourite restaurant?", "The user's favourite restaurant is {restaurant}."),
        ("The user dislikes {food}.", "What food does the user dislike?", "The user dislikes {food}."),
    ],
    2: [  # travel
        ("The user has visited {country}.", "Which countries has the user visited?", "The user has visited {country}."),
        ("The user's next trip is to {dest}.", "Where is the user travelling next?", "The user's next trip is to {dest}."),
        ("The user prefers {transport} for travel.", "How does the user prefer to travel?", "The user prefers {transport} for travel."),
        ("The user's passport is from {nation}.", "What nationality is the user?", "The user's passport is from {nation}."),
        ("The user's favourite city is {city}.", "What is the user's favourite city?", "The user's favourite city is {city}."),
    ],
    3: [  # health
        ("The user exercises {freq}.", "How often does the user exercise?", "The user exercises {freq}."),
        ("The user takes {med} medication.", "What medication does the user take?", "The user takes {med} medication."),
        ("The user sleeps {hours} hours per night.", "How much sleep does the user get?", "The user sleeps {hours} hours per night."),
        ("The user's blood type is {bt}.", "What is the user's blood type?", "The user's blood type is {bt}."),
        ("The user's doctor is Dr. {doc}.", "Who is the user's doctor?", "The user's doctor is Dr. {doc}."),
    ],
    4: [  # finance
        ("The user's salary is ${sal}k.", "What is the user's salary?", "The user's salary is ${sal}k."),
        ("The user invests in {asset}.", "What does the user invest in?", "The user invests in {asset}."),
        ("The user's bank is {bank}.", "Which bank does the user use?", "The user's bank is {bank}."),
        ("The user's monthly budget is ${budget}.", "What is the user's monthly budget?", "The user's monthly budget is ${budget}."),
        ("The user's credit score is {score}.", "What is the user's credit score?", "The user's credit score is {score}."),
    ],
}

FILL_VALUES: dict[int, dict[str, list[str]]] = {
    0: {
        "lang": ["Python", "Java", "Rust", "Go", "TypeScript", "C++"],
        "ide": ["VS Code", "IntelliJ", "Vim", "Emacs", "PyCharm"],
        "proj": ["web", "ML", "mobile", "embedded", "data-pipeline"],
        "vcs": ["Git", "Mercurial", "SVN"],
        "os": ["Linux", "macOS", "Windows"],
    },
    1: {
        "cuisine": ["Italian", "Japanese", "Indian", "Mexican", "Thai"],
        "allergen": ["peanuts", "shellfish", "gluten", "dairy", "soy"],
        "diet": ["vegetarian", "vegan", "keto", "paleo", "Mediterranean"],
        "restaurant": ["Olive Garden", "Nobu", "Chipotle", "Nando's"],
        "food": ["broccoli", "liver", "anchovies", "tofu", "mushrooms"],
    },
    2: {
        "country": ["Japan", "France", "Brazil", "Australia", "Kenya"],
        "dest": ["Iceland", "New Zealand", "Peru", "Norway", "Greece"],
        "transport": ["flying", "trains", "driving", "cycling"],
        "nation": ["USA", "UK", "Canada", "Germany", "India"],
        "city": ["Tokyo", "Paris", "New York", "London", "Berlin"],
    },
    3: {
        "freq": ["daily", "three times a week", "weekly", "rarely"],
        "med": ["allergy", "blood-pressure", "thyroid", "vitamin-D"],
        "hours": ["6", "7", "8", "9"],
        "bt": ["A+", "B+", "O+", "AB+", "O-"],
        "doc": ["Smith", "Patel", "Garcia", "Kim", "Müller"],
    },
    4: {
        "sal": ["60", "85", "120", "150", "200"],
        "asset": ["stocks", "bonds", "crypto", "real estate", "index funds"],
        "bank": ["Chase", "HSBC", "Barclays", "Goldman Sachs"],
        "budget": ["3000", "5000", "8000", "12000"],
        "score": ["680", "720", "780", "800", "850"],
    },
}

IRRELEVANT_FACTS = [
    "The weather today is partly cloudy.",
    "A random number: 42.",
    "Did you know? Honey never spoils.",
    "The current time is 3:14 PM.",
    "Fun fact: Octopuses have three hearts.",
    "Breaking: Local man finds old coin.",
    "Tip: Drink more water.",
    "System update: version 2.3.1 released.",
    "Quote of the day: 'Be yourself.'",
    "Trivia: The Eiffel Tower grows 6 inches in summer.",
]


# ──────────────────────────────────────────────────────────────────────
# Generator
# ──────────────────────────────────────────────────────────────────────

class SyntheticStreamGenerator:
    """Generates a stream of facts and queries for the MemRL environment.

    The generator maintains ground-truth state for computing rewards but
    does NOT expose future query information to the agent.
    """

    def __init__(
        self,
        num_topics: int = 5,
        noise_level: float = 0.2,
        supersede_prob: float = 0.1,
        irrelevant_prob: float = 0.15,
        topic_skew: float = 1.5,
        query_recency_bias: float = 0.3,
        seed: Optional[int] = None,
    ):
        self.num_topics = min(num_topics, len(TOPIC_NAMES))
        self.noise_level = noise_level
        self.supersede_prob = supersede_prob
        self.irrelevant_prob = irrelevant_prob
        self.topic_skew = topic_skew
        self.query_recency_bias = query_recency_bias

        self.rng = random.Random(seed)
        self._np_rng_seed = seed

        # State
        self._fact_counter = 0
        self._query_counter = 0
        self._step = 0

        # Track facts by topic for query generation
        self._facts_by_topic: dict[int, list[Fact]] = {
            t: [] for t in range(self.num_topics)
        }
        self._all_facts: dict[int, Fact] = {}

        # Topic frequency tracking (recent window)
        self._recent_topics: list[int] = []
        self._recent_window = 20

        # Topic distribution (Zipf-like)
        self._topic_weights = self._compute_topic_weights()

        # Track which template slot was used per fact for superseding
        self._template_usage: dict[int, list[tuple[int, Fact]]] = {
            t: [] for t in range(self.num_topics)
        }

    def _compute_topic_weights(self) -> list[float]:
        """Compute Zipf-like topic probability distribution."""
        raw = [1.0 / (i + 1) ** self.topic_skew for i in range(self.num_topics)]
        total = sum(raw)
        return [w / total for w in raw]

    def _sample_topic(self) -> int:
        """Sample a topic from the Zipf distribution."""
        return self.rng.choices(range(self.num_topics), weights=self._topic_weights, k=1)[0]

    def _sample_query_topic(self) -> Optional[int]:
        """Sample a topic for query, biased toward recent topics."""
        # Only query topics that have at least one non-superseded fact
        valid_topics = [
            t for t in range(self.num_topics)
            if any(not f.is_superseded and not f.is_irrelevant for f in self._facts_by_topic[t])
        ]
        if not valid_topics:
            return None

        # Blend topic weights with recency bias
        recency_counts = [0.0] * self.num_topics
        for t in self._recent_topics:
            recency_counts[t] += 1.0
        max_rc = max(recency_counts) if max(recency_counts) > 0 else 1.0
        recency_weights = [c / max_rc for c in recency_counts]

        blended = []
        for t in valid_topics:
            base = self._topic_weights[t]
            recency = recency_weights[t]
            w = (1 - self.query_recency_bias) * base + self.query_recency_bias * recency
            blended.append(max(w, 0.01))  # Ensure non-zero

        return self.rng.choices(valid_topics, weights=blended, k=1)[0]

    def get_topic_frequencies(self) -> list[float]:
        """Return normalised recent topic frequencies (observable)."""
        counts = [0.0] * self.num_topics
        for t in self._recent_topics:
            counts[t] += 1.0
        total = sum(counts)
        if total == 0:
            return [0.0] * self.num_topics
        return [c / total for c in counts]

    def generate_fact(self) -> Fact:
        """Generate a new fact."""
        self._step += 1

        # Decide if irrelevant
        if self.rng.random() < self.irrelevant_prob:
            return self._generate_irrelevant_fact()

        topic = self._sample_topic()
        self._recent_topics.append(topic)
        if len(self._recent_topics) > self._recent_window:
            self._recent_topics.pop(0)

        # Pick a template
        templates = TEMPLATES[topic]
        tmpl_idx = self.rng.randint(0, len(templates) - 1)
        fact_template, _, _ = templates[tmpl_idx]

        # Fill in values
        fills = FILL_VALUES[topic]
        filled_values = {}
        for key, values in fills.items():
            if "{" + key + "}" in fact_template:
                filled_values[key] = self.rng.choice(values)

        text = fact_template.format(**filled_values)

        # Ground-truth importance based on topic frequency + randomness
        base_importance = self._topic_weights[topic]
        importance = min(1.0, max(0.0, base_importance + self.rng.uniform(-0.2, 0.3)))

        # Noisy importance (what the agent sees)
        noise = self.rng.gauss(0, self.noise_level)
        noisy_importance = min(1.0, max(0.0, importance + noise))

        self._fact_counter += 1
        fact = Fact(
            fact_id=self._fact_counter,
            text=text,
            topic=topic,
            importance=importance,
            noisy_importance=noisy_importance,
            timestamp=self._step,
        )

        # Check for superseding
        if self.rng.random() < self.supersede_prob and self._template_usage[topic]:
            # Find facts that used the same template slot
            same_template = [
                (idx, f) for idx, f in self._template_usage[topic]
                if idx == tmpl_idx and not f.is_superseded
            ]
            if same_template:
                _, old_fact = same_template[-1]
                fact.supersedes = old_fact.fact_id
                old_fact.is_superseded = True

        self._template_usage[topic].append((tmpl_idx, fact))
        self._facts_by_topic[topic].append(fact)
        self._all_facts[fact.fact_id] = fact

        return fact

    def _generate_irrelevant_fact(self) -> Fact:
        """Generate an irrelevant / noisy fact."""
        self._fact_counter += 1
        text = self.rng.choice(IRRELEVANT_FACTS)
        fact = Fact(
            fact_id=self._fact_counter,
            text=text,
            topic=-1,  # No topic
            importance=0.0,
            noisy_importance=max(0.0, self.rng.gauss(0.1, self.noise_level)),
            timestamp=self._step,
            is_irrelevant=True,
        )
        self._all_facts[fact.fact_id] = fact
        return fact

    def generate_query(self) -> Optional[Query]:
        """Generate a query about a previously seen fact.

        Returns None if no facts have been generated yet.
        """
        topic = self._sample_query_topic()
        if topic is None:
            return None

        # Pick a non-superseded fact from this topic
        valid_facts = [
            f for f in self._facts_by_topic[topic]
            if not f.is_superseded and not f.is_irrelevant
        ]
        if not valid_facts:
            return None

        target_fact = self.rng.choice(valid_facts)

        # Find the template to generate the query text
        matching_templates = []
        for tmpl_idx, (ft, qt, _) in enumerate(TEMPLATES[topic]):
            # Check if the fact text could have come from this template
            # Simple heuristic: check if any fill value from this template is in the fact
            fills = FILL_VALUES[topic]
            for key, values in fills.items():
                if "{" + key + "}" in ft:
                    for v in values:
                        if v in target_fact.text:
                            matching_templates.append((tmpl_idx, qt))
                            break
                    break

        if matching_templates:
            _, query_text = self.rng.choice(matching_templates)
        else:
            query_text = f"What do you know about topic {topic}?"

        self._query_counter += 1
        return Query(
            query_id=self._query_counter,
            text=query_text,
            topic=topic,
            required_fact_ids=[target_fact.fact_id],
            timestamp=self._step,
        )

    def get_fact(self, fact_id: int) -> Optional[Fact]:
        """Look up a fact by ID (for reward computation)."""
        return self._all_facts.get(fact_id)

    def reset(self) -> None:
        """Reset generator state for a new episode."""
        self._fact_counter = 0
        self._query_counter = 0
        self._step = 0
        self._facts_by_topic = {t: [] for t in range(self.num_topics)}
        self._all_facts = {}
        self._recent_topics = []
        self._template_usage = {t: [] for t in range(self.num_topics)}
