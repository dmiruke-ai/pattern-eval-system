"""
Pattern Schema Definition

Defines the structure for design patterns used in the pattern-based evaluation system.
Follows the directive specification from CLAUDE_PATTERN_SYSTEM_DIRECTIVE.md
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum
import json


class ProblemType(Enum):
    """Categories of problems that patterns solve"""
    DATA_PROCESSING = "data_processing"
    COMMUNICATION = "communication"
    STATE_MANAGEMENT = "state_management"
    CONCURRENCY = "concurrency"
    SECURITY = "security"
    SCALABILITY = "scalability"
    ERROR_HANDLING = "error_handling"


@dataclass
class PatternImplementation:
    """Code implementations for a pattern in different languages"""
    python: Optional[str] = None
    go: Optional[str] = None
    typescript: Optional[str] = None

    def to_dict(self) -> Dict:
        """Serialize language implementations to a dict keyed by language name."""
        return {
            "python": self.python,
            "go": self.go,
            "typescript": self.typescript
        }


@dataclass
class Pattern:
    """
    Core pattern structure as defined in the directive.

    All designs must be grounded in retrieved patterns, not invented.
    """
    id: str
    name: str
    problem_type: str
    components: List[str] = field(default_factory=list)
    relationships: List[Dict[str, str]] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    failure_modes: List[str] = field(default_factory=list)
    tradeoffs: List[str] = field(default_factory=list)
    implementations: PatternImplementation = field(default_factory=PatternImplementation)
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert pattern to dictionary for JSON serialization"""
        return {
            "id": self.id,
            "name": self.name,
            "problem_type": self.problem_type,
            "components": self.components,
            "relationships": self.relationships,
            "constraints": self.constraints,
            "failure_modes": self.failure_modes,
            "tradeoffs": self.tradeoffs,
            "implementations": self.implementations.to_dict(),
            "metadata": self.metadata
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize pattern to JSON string"""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict) -> 'Pattern':
        """Create pattern from dictionary"""
        impl_data = data.get('implementations', {})
        implementations = PatternImplementation(
            python=impl_data.get('python'),
            go=impl_data.get('go'),
            typescript=impl_data.get('typescript')
        )

        return cls(
            id=data['id'],
            name=data['name'],
            problem_type=data['problem_type'],
            components=data.get('components', []),
            relationships=data.get('relationships', []),
            constraints=data.get('constraints', []),
            failure_modes=data.get('failure_modes', []),
            tradeoffs=data.get('tradeoffs', []),
            implementations=implementations,
            metadata=data.get('metadata', {})
        )

    def validate(self) -> tuple[bool, List[str]]:
        """
        Validate pattern structure.
        Returns (is_valid, list_of_errors)
        """
        errors = []

        if not self.id:
            errors.append("Pattern ID is required")

        if not self.name:
            errors.append("Pattern name is required")

        if not self.problem_type:
            errors.append("Problem type is required")

        if not self.components:
            errors.append("Pattern must have at least one component")

        if not self.failure_modes:
            errors.append("Pattern must document failure modes")

        return len(errors) == 0, errors


@dataclass
class PatternLibrary:
    """Collection of patterns with search and retrieval capabilities"""
    patterns: List[Pattern] = field(default_factory=list)

    def add_pattern(self, pattern: Pattern) -> None:
        """Add a pattern to the library"""
        is_valid, errors = pattern.validate()
        if not is_valid:
            raise ValueError(f"Invalid pattern: {errors}")
        self.patterns.append(pattern)

    def get_pattern(self, pattern_id: str) -> Optional[Pattern]:
        """Retrieve pattern by ID"""
        for pattern in self.patterns:
            if pattern.id == pattern_id:
                return pattern
        return None

    def find_by_problem_type(self, problem_type: str) -> List[Pattern]:
        """Find all patterns for a given problem type"""
        return [p for p in self.patterns if p.problem_type == problem_type]

    def to_json(self, indent: int = 2) -> str:
        """Serialize entire library to JSON"""
        return json.dumps(
            {"patterns": [p.to_dict() for p in self.patterns]},
            indent=indent
        )

    def save(self, filepath: str) -> None:
        """Save library to JSON file"""
        with open(filepath, 'w') as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, filepath: str) -> 'PatternLibrary':
        """Load library from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)

        library = cls()
        for pattern_data in data.get('patterns', []):
            library.add_pattern(Pattern.from_dict(pattern_data))

        return library
