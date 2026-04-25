"""
Sample Patterns

Defines a set of common design patterns for testing the pattern-based system.
These patterns are grounded in real-world design knowledge.
"""

from schema import Pattern, PatternImplementation, PatternLibrary


def create_producer_consumer_pattern() -> Pattern:
    """Producer-Consumer pattern for decoupling data production from consumption"""
    return Pattern(
        id="producer_consumer",
        name="Producer-Consumer Pattern",
        problem_type="concurrency",
        components=[
            "Producer",
            "Consumer",
            "Queue/Buffer",
            "Message/Task"
        ],
        relationships=[
            {"from": "Producer", "to": "Queue", "type": "writes"},
            {"from": "Queue", "to": "Consumer", "type": "reads"}
        ],
        constraints=[
            "Queue must be thread-safe",
            "Consumers must handle queue empty state",
            "Producers must handle queue full state",
            "Message order may or may not be guaranteed depending on implementation"
        ],
        failure_modes=[
            "Queue overflow if producer is faster than consumer",
            "Deadlock if queue blocks indefinitely",
            "Data loss if queue is not persisted",
            "Consumer starvation if multiple consumers compete"
        ],
        tradeoffs=[
            "Memory usage vs throughput (queue size)",
            "Synchronous vs asynchronous processing",
            "Single vs multiple consumers"
        ],
        implementations=PatternImplementation(
            python="""
import queue
import threading

class ProducerConsumer:
    def __init__(self, max_size=100):
        self.queue = queue.Queue(maxsize=max_size)

    def produce(self, item):
        self.queue.put(item)

    def consume(self):
        return self.queue.get()
""",
            go="""
package main

func producerConsumer() {
    ch := make(chan int, 100)

    // Producer
    go func() {
        for i := 0; i < 10; i++ {
            ch <- i
        }
        close(ch)
    }()

    // Consumer
    for item := range ch {
        // process item
    }
}
"""
        ),
        metadata={
            "tags": ["concurrency", "messaging", "decoupling"],
            "difficulty": "medium",
            "use_cases": ["Event processing", "Task queues", "Data pipelines"]
        }
    )


def create_circuit_breaker_pattern() -> Pattern:
    """Circuit Breaker pattern for fault tolerance"""
    return Pattern(
        id="circuit_breaker",
        name="Circuit Breaker Pattern",
        problem_type="error_handling",
        components=[
            "Circuit Breaker",
            "Protected Service",
            "Fallback Handler",
            "State Machine (Closed/Open/Half-Open)"
        ],
        relationships=[
            {"from": "Client", "to": "Circuit Breaker", "type": "calls"},
            {"from": "Circuit Breaker", "to": "Protected Service", "type": "proxies"},
            {"from": "Circuit Breaker", "to": "Fallback Handler", "type": "delegates_on_failure"}
        ],
        constraints=[
            "Must track failure rate over time window",
            "Must define threshold for opening circuit",
            "Must define timeout for half-open state",
            "State transitions must be atomic"
        ],
        failure_modes=[
            "False positives: circuit opens due to temporary issues",
            "False negatives: circuit stays closed despite persistent failures",
            "Thundering herd when circuit transitions to half-open",
            "Resource leaks if timeouts not properly handled"
        ],
        tradeoffs=[
            "Sensitivity vs stability (threshold tuning)",
            "Recovery time vs system protection",
            "Complexity vs reliability"
        ],
        implementations=PatternImplementation(
            python="""
from enum import Enum
import time

class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

class CircuitBreaker:
    def __init__(self, failure_threshold=5, timeout=60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failures = 0
        self.state = CircuitState.CLOSED
        self.last_failure_time = None

    def call(self, func, *args, **kwargs):
        if self.state == CircuitState.OPEN:
            if time.time() - self.last_failure_time > self.timeout:
                self.state = CircuitState.HALF_OPEN
            else:
                raise Exception("Circuit breaker is OPEN")

        try:
            result = func(*args, **kwargs)
            self.on_success()
            return result
        except Exception as e:
            self.on_failure()
            raise e

    def on_success(self):
        self.failures = 0
        self.state = CircuitState.CLOSED

    def on_failure(self):
        self.failures += 1
        self.last_failure_time = time.time()
        if self.failures >= self.failure_threshold:
            self.state = CircuitState.OPEN
"""
        ),
        metadata={
            "tags": ["resilience", "fault_tolerance", "microservices"],
            "difficulty": "medium",
            "use_cases": ["API calls", "Database connections", "External services"]
        }
    )


def create_retry_pattern() -> Pattern:
    """Retry pattern with exponential backoff"""
    return Pattern(
        id="retry_exponential_backoff",
        name="Retry with Exponential Backoff",
        problem_type="error_handling",
        components=[
            "Retry Logic",
            "Backoff Strategy",
            "Max Attempts Counter",
            "Protected Operation"
        ],
        relationships=[
            {"from": "Retry Logic", "to": "Protected Operation", "type": "invokes"},
            {"from": "Retry Logic", "to": "Backoff Strategy", "type": "uses"}
        ],
        constraints=[
            "Must have maximum retry limit",
            "Backoff delay must increase exponentially",
            "Should include jitter to prevent thundering herd",
            "Must distinguish retryable vs non-retryable errors"
        ],
        failure_modes=[
            "Excessive retries overwhelm failing service",
            "Total operation time exceeds acceptable latency",
            "Resource exhaustion from too many pending retries",
            "Amplification of load during outages"
        ],
        tradeoffs=[
            "Resilience vs latency",
            "Success rate vs resource usage",
            "Simple vs sophisticated retry logic"
        ],
        implementations=PatternImplementation(
            python="""
import time
import random

def retry_with_backoff(func, max_attempts=5, base_delay=1, max_delay=32):
    for attempt in range(max_attempts):
        try:
            return func()
        except Exception as e:
            if attempt == max_attempts - 1:
                raise

            delay = min(base_delay * (2 ** attempt), max_delay)
            jitter = random.uniform(0, delay * 0.1)
            time.sleep(delay + jitter)
"""
        ),
        metadata={
            "tags": ["resilience", "reliability", "network"],
            "difficulty": "easy",
            "use_cases": ["Network requests", "Database operations", "API calls"]
        }
    )


def create_saga_pattern() -> Pattern:
    """Saga pattern for distributed transactions"""
    return Pattern(
        id="saga_pattern",
        name="Saga Pattern",
        problem_type="state_management",
        components=[
            "Saga Orchestrator",
            "Local Transactions",
            "Compensating Transactions",
            "Event Bus"
        ],
        relationships=[
            {"from": "Orchestrator", "to": "Local Transaction", "type": "executes"},
            {"from": "Local Transaction", "to": "Event Bus", "type": "publishes"},
            {"from": "Orchestrator", "to": "Compensating Transaction", "type": "executes_on_failure"}
        ],
        constraints=[
            "Each step must have a compensating transaction",
            "Compensations must be idempotent",
            "Order of compensations is reverse of execution order",
            "State must be persisted for recovery"
        ],
        failure_modes=[
            "Partial compensation if compensating transaction fails",
            "Inconsistent state during compensation",
            "Lost events if event bus fails",
            "Compensation logic becomes complex over time"
        ],
        tradeoffs=[
            "Eventual consistency vs immediate consistency",
            "Complexity vs distributed transaction support",
            "Choreography vs orchestration"
        ],
        implementations=PatternImplementation(
            python="""
class SagaOrchestrator:
    def __init__(self):
        self.steps = []
        self.compensations = []

    def add_step(self, action, compensation):
        self.steps.append(action)
        self.compensations.append(compensation)

    def execute(self):
        executed = []
        try:
            for step in self.steps:
                result = step()
                executed.append(result)
            return executed
        except Exception as e:
            # Compensate in reverse order
            for i in range(len(executed) - 1, -1, -1):
                try:
                    self.compensations[i](executed[i])
                except Exception as comp_error:
                    # Log compensation failure
                    pass
            raise e
"""
        ),
        metadata={
            "tags": ["distributed_systems", "transactions", "microservices"],
            "difficulty": "hard",
            "use_cases": ["Distributed transactions", "Microservices", "Event-driven systems"]
        }
    )


def create_sample_library() -> PatternLibrary:
    """Create a library with sample patterns"""
    library = PatternLibrary()

    library.add_pattern(create_producer_consumer_pattern())
    library.add_pattern(create_circuit_breaker_pattern())
    library.add_pattern(create_retry_pattern())
    library.add_pattern(create_saga_pattern())

    return library


if __name__ == "__main__":
    # Create and save sample library
    library = create_sample_library()
    library.save("pattern_library.json")
    print(f"Created library with {len(library.patterns)} patterns")

    # Display patterns
    for pattern in library.patterns:
        print(f"\n{pattern.name} ({pattern.id})")
        print(f"  Problem: {pattern.problem_type}")
        print(f"  Components: {len(pattern.components)}")
        print(f"  Failure modes: {len(pattern.failure_modes)}")
