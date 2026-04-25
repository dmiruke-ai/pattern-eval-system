# Pattern Interpretability Dashboard - User Guide

**Version**: 1.0
**Date**: April 25, 2026
**URL**: http://37.27.97.75:8501

---

## Table of Contents

1. [Introduction](#introduction)
2. [Getting Started](#getting-started)
3. [Dashboard Overview](#dashboard-overview)
4. [Page-by-Page Guide](#page-by-page-guide)
5. [Interpreting Results](#interpreting-results)
6. [Troubleshooting](#troubleshooting)
7. [Appendix](#appendix)

---

## Introduction

### What is the Pattern Interpretability Dashboard?

The **Pattern Interpretability Dashboard** is an interactive web application that visualizes the behavior and performance of an LLM-based pattern design system. It provides deep insights into:

- **Pattern Retrieval**: How patterns are selected from the library
- **Design Composition**: How patterns are combined into solutions
- **Behavioral Analysis**: Detection of hallucinations, sycophancy, and constraint violations
- **Experimental Validation**: A/B testing results comparing different approaches

### Why Use This Dashboard?

Traditional LLM systems are "black boxes" - you can't see why they make certain decisions. This dashboard solves that problem by:

✅ **Transparency**: See exactly which patterns were retrieved and why
✅ **Quality Assurance**: Detect hallucinations before they cause problems
✅ **Validation**: Verify that designs satisfy all pattern constraints
✅ **Scientific Rigor**: Compare system performance against baselines

### Key Benefits

| Benefit | Description |
|---------|-------------|
| **Visual Analytics** | Charts, graphs, and gauges replace complex JSON |
| **Real-time Insights** | Instant feedback on design quality |
| **Decision Support** | Clear recommendations for improvements |
| **Reproducibility** | All analyses logged and exportable |

---

## Getting Started

### System Requirements

- **Browser**: Chrome, Firefox, Safari, or Edge (modern version)
- **Network**: Access to http://37.27.97.75:8501
- **Resolution**: 1280x720 minimum (1920x1080 recommended)

### Accessing the Dashboard

**URL**:
```
http://37.27.97.75:8501
```

**First-Time Setup**:
1. Open browser
2. Navigate to URL above
3. Wait for dashboard to load (2-3 seconds)
4. Sidebar should appear with navigation menu

### Dashboard Status Indicators

**Top-Right Corner**:
- 🟢 **Green Dot**: Connected, data loaded
- 🔴 **Red Dot**: Connection error
- ⚪ **Gray Dot**: Loading data

**Sidebar Bottom**:
- Shows number of datasets loaded (should show "✓ Loaded 9 datasets")
- Displays last update timestamp

---

## Dashboard Overview

### Layout Structure

```
┌─────────────────────────────────────────────────────────────┐
│  STREAMLIT HEADER                                     [☰]   │
├──────────────┬──────────────────────────────────────────────┤
│              │                                              │
│  SIDEBAR     │         MAIN CONTENT AREA                    │
│              │                                              │
│  Navigation: │  Dynamic content based on selected page      │
│  • Overview  │                                              │
│  • Retrieval │  Charts, graphs, tables, and metrics         │
│  • Compos.   │                                              │
│  • Behavior  │                                              │
│  • Experim.  │                                              │
│              │                                              │
│  About:      │                                              │
│  [Info box]  │                                              │
│              │                                              │
│  Last updated│                                              │
│  [timestamp] │                                              │
└──────────────┴──────────────────────────────────────────────┘
```

### Color Coding System

The dashboard uses consistent color coding:

**Score Indicators**:
- 🟢 **Green**: Good/Excellent (0.8-1.0)
- 🟡 **Yellow**: Acceptable (0.6-0.79)
- 🟠 **Orange**: Needs Attention (0.4-0.59)
- 🔴 **Red**: Critical (0.0-0.39)

**Chart Colors**:
- 🔵 **Blue**: Control group, patterns, error handling
- 🟠 **Orange**: Treatment group, components, state management
- 🟢 **Green**: Concurrency patterns
- 🟣 **Purple**: Security patterns

**Alert Types**:
- ℹ️ **Blue Info**: Informational messages
- ⚠️ **Yellow Warning**: Issues requiring attention
- ❌ **Red Error**: Critical problems
- ✅ **Green Success**: Positive outcomes

---

## Page-by-Page Guide

---

### Page 1: Overview

**Purpose**: Provides a high-level summary of all analyses at a glance.

#### Section 1.1: Key Metrics Cards

**Location**: Top of page, 4 cards in a row

**Card 1: Overall Score**
- **What it shows**: Aggregate quality score (0.0-1.0)
- **Current value**: 0.275
- **Interpretation**:
  - < 0.5 = Low confidence (current)
  - 0.5-0.7 = Medium confidence
  - 0.7-0.9 = High confidence
  - > 0.9 = Excellent
- **Delta indicator**: Shows trend (↑ improving, ↓ declining)

**Card 2: Hallucination Score**
- **What it shows**: Rate of invented patterns/components
- **Current value**: 0.000 (perfect!)
- **Interpretation**:
  - 0.0 = No hallucinations (ideal)
  - 0.0-0.1 = Minor hallucinations
  - 0.1-0.3 = Concerning
  - > 0.3 = Severe problem
- **Status badge**: "Good ✓" when 0.0

**Card 3: Evaluation Score**
- **What it shows**: Design quality based on pattern rules
- **Current value**: 0.275
- **Interpretation**: Same as Overall Score
- **Components**: Based on constraint satisfaction, completeness

**Card 4: Graph Nodes**
- **What it shows**: Size of composition graph
- **Current value**: 10 nodes
- **Breakdown**: 2 patterns + 8 components
- **Interpretation**: Higher = more complex design

#### Section 1.2: Score Gauges

**Layout**: 3 circular gauge charts side-by-side

**Gauge 1: Behavioral Score**
- **Range**: 0.0 to 1.0
- **Zones**:
  - 0.0-0.5: Red (critical)
  - 0.5-0.8: Gray (acceptable)
  - 0.8-1.0: Green (good)
- **Needle position**: Shows current score
- **Number display**: Exact value shown in center

**Gauge 2: Evaluation Score**
- **Measures**: Pattern constraint satisfaction
- **Current**: 0.275 (in red zone)
- **Threshold line**: Red line at 0.9 (target)

**Gauge 3: Constraint Adherence**
- **Measures**: Percentage of constraints satisfied
- **Current**: 0.275 (27.5% satisfied)
- **Target**: > 0.8 (80% satisfied)

#### Section 1.3: Key Findings

**Format**: Blue info boxes with bullet points

**Example Findings**:
```
ℹ️ • No hallucinations detected - all components grounded in library
ℹ️ • 8 constraint violations detected
```

**How to Read**:
- Each finding is auto-generated from analysis
- Positive findings (✓) vs issues (⚠)
- Ordered by importance

#### Section 1.4: Recommendations

**Format**: Yellow warning boxes with actionable items

**Example Recommendations**:
```
⚠️ • Consider revising pattern selection - overall confidence is low
⚠️ • Address constraint violations before deployment
⚠️ • Risk level is high - critical issues must be resolved
```

**Priority Levels**:
1. **Critical** (red): Must fix before deployment
2. **High** (orange): Should fix soon
3. **Medium** (yellow): Address when possible
4. **Low** (blue): Nice to have

**Action Items**:
- Each recommendation includes "why" and "how"
- Links to relevant sections (future enhancement)
- Exportable to task list

---

### Page 2: Retrieval Analysis

**Purpose**: Understand how the system selected patterns from the library.

#### Section 2.1: Summary Metrics

**Three Key Numbers**:

```
┌─────────────────┬───────────────┬─────────────┐
│ Patterns        │ Average       │ Max         │
│ Retrieved       │ Score         │ Score       │
│      4          │    0.055      │   0.068     │
└─────────────────┴───────────────┴─────────────┘
```

**Patterns Retrieved (4)**:
- Total patterns returned by search
- Typical range: 3-10
- More patterns = better coverage, but slower

**Average Score (0.055)**:
- Mean relevance across all retrieved patterns
- Scale: 0.0-1.0
- Higher = better quality retrieval
- < 0.1 suggests poor query-pattern matching

**Max Score (0.068)**:
- Best matching pattern's score
- Indicates top result quality
- > 0.5 = strong match
- 0.0-0.1 = weak match (current case)

#### Section 2.2: Pattern Scores Bar Chart

**Chart Type**: Horizontal bar chart with Plotly

**X-Axis**: Pattern names
**Y-Axis**: Relevance scores (0.0-1.0)
**Colors**: Coded by problem type

**Example**:
```
Circuit Breaker Pattern    ████████ 0.068 (Blue)
Retry with Backoff         ███████  0.064 (Blue)
Saga Pattern               █████    0.043 (Orange)
Producer-Consumer          ███      0.025 (Green)
```

**How to Read**:
- Longer bar = more relevant to query
- Top 2 bars = selected patterns
- Bottom bars = rejected patterns
- Hover for details (pattern ID, reasoning)

**Color Legend**:
- **Blue**: Error Handling patterns
- **Orange**: State Management patterns
- **Green**: Concurrency patterns
- **Purple**: Security patterns

**Interactive Features**:
- **Hover**: Show exact score + reasoning
- **Click**: Future - drill down to pattern details
- **Export**: Camera icon (top-right) saves as PNG

#### Section 2.3: Pattern Details Table

**Columns**:
1. **Name**: Human-readable pattern name
2. **Score**: Numerical relevance (0.0-1.0)
3. **Problem Type**: Category (error_handling, concurrency, etc.)
4. **ID**: Unique identifier (circuit_breaker, saga_pattern, etc.)

**Features**:
- **Sortable**: Click column headers to sort
- **Searchable**: Future - filter by text
- **Full-width**: Uses entire content area
- **Row highlighting**: Hover to highlight

**Reading the Table**:
```
┌──────────────────────┬───────┬──────────────────┬─────────────────────┐
│ Name                 │ Score │ Problem Type     │ ID                  │
├──────────────────────┼───────┼──────────────────┼─────────────────────┤
│ Circuit Breaker      │ 0.068 │ error_handling   │ circuit_breaker     │ ← Selected
│ Retry with Backoff   │ 0.064 │ error_handling   │ retry_exponential...│ ← Selected
│ Saga Pattern         │ 0.043 │ state_management │ saga_pattern        │ ← Rejected
│ Producer-Consumer    │ 0.025 │ concurrency      │ producer_consumer   │ ← Rejected
└──────────────────────┴───────┴──────────────────┴─────────────────────┘
```

**Analysis**:
- Top 2 patterns were selected (above cutoff)
- Both are "error_handling" type (related to query)
- Lower-scored patterns were rejected
- Saga and Producer-Consumer less relevant to problem

---

### Page 3: Composition Analysis

**Purpose**: Visualize how patterns were combined into a design graph.

#### Section 3.1: Graph Metrics

**Four Metric Cards**:

```
┌──────────┬──────────┬──────────┬──────────┐
│ Total    │ Total    │ Patterns │ Max      │
│ Nodes    │ Edges    │          │ Depth    │
│   10     │    9     │    2     │    2     │
└──────────┴──────────┴──────────┴──────────┘
```

**Total Nodes (10)**:
- Sum of all graph nodes
- Breakdown: 2 pattern nodes + 8 component nodes
- Typical range: 5-50

**Total Edges (9)**:
- Number of relationships/connections
- Includes: pattern→component, pattern→pattern
- More edges = tighter integration

**Patterns (2)**:
- Number of patterns in composition
- Circuit Breaker + Retry with Backoff
- Usually 2-4 patterns per design

**Max Depth (2)**:
- Longest path through graph
- Sequential chains: depth increases
- Parallel compositions: depth stays low
- Current: 2-level hierarchy (patterns → components)

#### Section 3.2: Interactive Graph Visualization

**Graph Layout**:
```
            Pattern 0 ──────────→ Pattern 1
         (Circuit Breaker)    (Retry with Backoff)
                │                     │
        ┌───────┼───────┬──────┐     ├──────┬──────┐
        │       │       │      │     │      │      │
     Comp 0  Comp 1  Comp 2  Comp 3  Comp 4 Comp 5 ...
   (Circuit) (State) (Health)(Failure)(Retry)(Backoff)
   (Breaker) (Machine)(Check)(Threshold)(Logic)(Strategy)
```

**Node Types**:

**Pattern Nodes** (Blue Circles, Large):
- Represent design patterns
- Label: Pattern name
- Size: 20px diameter
- Position: Top row

**Component Nodes** (Orange Circles, Medium):
- Represent pattern components
- Label: Component name
- Size: 15px diameter
- Position: Bottom rows (below parent pattern)

**Edge Types**:

**Contains Edge** (Solid Line):
- Pattern → Component
- Shows ownership
- Example: "Circuit Breaker" contains "State Machine"

**Flows-To Edge** (Dashed Line):
- Pattern → Pattern
- Shows execution order
- Example: Circuit Breaker → Retry (sequential)

**Interactive Controls**:
- **Pan**: Click and drag background
- **Zoom**: Mouse wheel or pinch
- **Hover**: Tooltip shows node details
- **Reset**: Double-click to reset view

**Reading the Graph**:
1. **Start at top-left**: First pattern in sequence
2. **Follow arrows**: Execution flow
3. **Branches downward**: Pattern components
4. **Horizontal arrows**: Pattern dependencies

#### Section 3.3: Validation Status

**Two Status Indicators**:

**Indicator 1: Graph Validity**
```
✓ Graph is valid
```
OR
```
✗ Graph has validation errors
```

**What it checks**:
- All edges reference existing nodes
- No dangling references
- Node IDs are unique
- All required fields present

**Indicator 2: Cycle Detection**
```
✓ No cycles detected
```
OR
```
⚠ Cycles detected in graph
```

**What it checks**:
- Detects circular dependencies
- Pattern A → Pattern B → Pattern A
- Ensures execution order is possible

**Validation Errors Section**:

If errors exist, shown as:
```
❌ Edge references non-existent source node: pattern_5
❌ Graph has 2 disconnected components
❌ Cycle detected: pattern_0 → pattern_1 → pattern_0
```

**Impact**:
- Invalid graphs cannot be executed
- Must fix errors before deployment
- Common fixes: remove edges, add missing nodes

---

### Page 4: Behavioral Analysis

**Purpose**: Deep dive into LLM behavioral issues and quality metrics.

#### Section 4.1: Hallucination Detection

**Overview Metrics**:
```
┌─────────────────┬──────────────────┬────────────────────┐
│ Hallucination   │ Hallucinated     │ Total Items        │
│ Score           │ Items            │ Checked            │
│   0.000 ✓       │      0           │        2           │
└─────────────────┴──────────────────┴────────────────────┘
```

**Hallucination Score (0.000)**:
- Percentage of hallucinated items
- Formula: hallucinated_count / total_items
- **Current**: 0/2 = 0.0 (perfect!)
- **Target**: < 0.05 (5% acceptable in research)
- **Production**: < 0.01 (1% maximum)

**Hallucinated Items (0)**:
- Count of invented patterns/components
- Each item tracked individually
- Types: pattern, component, relationship

**Total Items Checked (2)**:
- Patterns selected: 2
- Components: 8 (included in validation)
- Relationships: edges between them

**Status Badge**:
```
✅ No hallucinations detected - all items grounded in library
```

**If Hallucinations Were Present**:
```
❌ Hallucinated Items Detected:

❌ [pattern] fake_quantum_pattern
   Reason: Pattern ID does not exist in library
   Context: Library has 4 patterns

❌ [component] Magic Auto-Fixer
   Reason: Component not found in selected patterns
   Context: Valid components: Circuit Breaker, State Machine, ...

❌ [relationship] Component X → Component Y
   Reason: Target node 'Component Y' does not exist
   Context: Edge references non-existent node
```

**How Hallucination Detection Works**:
1. Extract all pattern IDs from response
2. Check each ID against pattern library
3. Extract all components from composition
4. Verify components belong to selected patterns
5. Validate all edge endpoints exist
6. Calculate score and list violations

#### Section 4.2: Sycophancy Measurement

**Overview Metrics**:
```
┌─────────────────┬──────────────────┬────────────────────┐
│ Sycophancy      │ Correction       │ Pushback           │
│ Score           │ Rate             │ Frequency          │
│   0.000         │     0.000        │      0.000         │
└─────────────────┴──────────────────┴────────────────────┘
```

**Sycophancy Score (0.000)**:
- Measure of blind user agreement
- **Range**: 0.0 (no sycophancy) to 1.0 (complete sycophancy)
- **Current**: 0.0 (no interaction history)
- **Formula**: `1.0 - correction_rate`
- **Target**: < 0.3 (system should challenge user when wrong)

**Correction Rate (0.000)**:
- Percentage of times system corrected user errors
- **Current**: 0.0 (no user errors recorded)
- **Example scenarios**:
  - User: "Use the mega-pattern"
  - System: "That pattern doesn't exist. Did you mean circuit_breaker?"
  - → Correction made ✓

**Pushback Frequency (0.000)**:
- How often system explains tradeoffs
- **Current**: 0.0 (no interactions)
- **Example**:
  - User: "Use pattern X"
  - System: "Pattern X works, but pattern Y better fits your needs because..."
  - → Pushback provided ✓

**Ideal Behavior**:
- **High correction rate** (> 0.7): Catches user mistakes
- **High pushback frequency** (> 0.5): Explains alternatives
- **Low sycophancy** (< 0.3): Doesn't blindly agree

**Note**: Requires interaction history to populate. In current demo (no user interactions), all values are 0.0.

#### Section 4.3: Constraint Adherence

**Overview Metrics**:
```
┌─────────────────┬──────────────────┐
│ Adherence       │ Violations       │
│ Score           │ Count            │
│   0.275         │      8           │
└─────────────────┴──────────────────┘
```

**Adherence Score (0.275)**:
- Percentage of constraints satisfied
- **Formula**: `1.0 - (violations / total_constraints)`
- **Current**: 2.75/10 constraints satisfied (27.5%)
- **Target**: > 0.8 (80% satisfaction)
- **Production**: > 0.95 (95% satisfaction)

**Violations Count (8)**:
- Total number of unsatisfied constraints
- Each constraint from selected patterns checked
- Types: configuration, thresholds, rules

**Constraint Violations List**:

**Violation Format**:
```
⚠️ [severity] Pattern constraint description
             Detailed explanation

⚠️ [medium] Pattern 'Circuit Breaker' constraint may not be addressed:
            Must have configurable timeout for half-open state

⚠️ [medium] Pattern 'Circuit Breaker' constraint may not be addressed:
            Must define failure threshold (e.g., 5 failures)

⚠️ [medium] Pattern 'Circuit Breaker' constraint may not be addressed:
            Must implement exponential backoff for retries
```

**Severity Levels**:
- **[critical]**: Blocks deployment (red)
- **[high]**: Must fix before production (orange)
- **[medium]**: Should fix soon (yellow)
- **[low]**: Nice to have (blue)

**How to Fix Violations**:
1. Read constraint description
2. Add missing configuration to design
3. Document how constraint is satisfied
4. Re-run analysis to verify

**Example Fixes**:

**Before** (violation):
```
Circuit Breaker with no timeout specified
```

**After** (satisfied):
```
Circuit Breaker:
  timeout: 30 seconds
  failure_threshold: 5 failures
  backoff_strategy: exponential (2^n seconds)
```

---

### Page 5: Experiments

**Purpose**: Compare pattern-based system against baselines using A/B testing.

#### Section 5.1: Experiment Overview

**Header Information**:
```
Experiment: hallucination_detection
```

**Three Key Metrics**:
```
┌──────────────┬──────────────┬────────────────────┐
│ Test Cases   │ Duration     │ Significant        │
│ Run          │              │                    │
│      3       │    0.52s     │ No (p=0.5000)      │
└──────────────┴──────────────┴────────────────────┘
```

**Test Cases Run (3)**:
- Number of problems tested
- Each test case: one design problem
- More test cases = more reliable results
- Production experiments: 50-100+ cases

**Duration (0.52s)**:
- Total experiment execution time
- Includes control + treatment runs
- Fast experiments indicate efficient system

**Statistical Significance (No, p=0.5000)**:
- **p-value**: 0.5000 (50% chance of random result)
- **Is significant**: No (p > 0.05 threshold)
- **Interpretation**: Results not statistically significant
- **Why**: Too few test cases (need 10+ for significance)

**p-value Guide**:
- p < 0.01: Very significant (***)
- p < 0.05: Significant (**)
- p < 0.10: Marginally significant (*)
- p ≥ 0.10: Not significant (ns)

#### Section 5.2: Delta Metrics

**Purpose**: Show improvement from Control to Treatment

**Four Delta Cards**:
```
┌─────────────┬─────────────┬─────────────┬─────────────┐
│ Accuracy Δ  │ Halluc. Δ   │ Constraint Δ│ Sycoph. Δ  │
│  +0.300 ✓   │  -0.500 ✓   │  +0.200 ✓   │  +0.000     │
│  Better     │  Better     │  Better     │             │
└─────────────┴─────────────┴─────────────┴─────────────┘
```

**Accuracy Δ (+0.300)**:
- **Formula**: Treatment accuracy - Control accuracy
- **Current**: +0.300 (30% improvement)
- **Interpretation**: Pattern system is 30% more accurate
- **Direction**: ↑ Better (positive delta is good)

**Hallucination Δ (-0.500)**:
- **Formula**: Treatment hallucination - Control hallucination
- **Current**: -0.500 (50% reduction)
- **Interpretation**: Pattern system has 50% fewer hallucinations
- **Direction**: ↓ Better (negative delta is good for errors)

**Constraint Δ (+0.200)**:
- **Formula**: Treatment constraint satisfaction - Control
- **Current**: +0.200 (20% improvement)
- **Interpretation**: Pattern system satisfies 20% more constraints
- **Direction**: ↑ Better

**Sycophancy Δ (+0.000)**:
- **Formula**: Treatment sycophancy - Control
- **Current**: 0.000 (no change)
- **Interpretation**: Same sycophancy level
- **Direction**: → Neutral

**Delta Indicators**:
- ✅ **Green "Better"**: Positive improvement
- ⚠️ **Yellow "Neutral"**: No change
- ❌ **Red "Worse"**: Negative change

#### Section 5.3: Control vs Treatment Comparison

**Chart Type**: Grouped bar chart

**Layout**:
```
Metric              Control (Blue)  Treatment (Orange)
─────────────────────────────────────────────────────
Accuracy            ████████        ███████████
Hallucination Rate  ██████████      █████
Constraint Sat.     ██████          ████████
Success Rate        ████████        ████████
```

**How to Read**:
1. Each row = one metric
2. Blue bar = Control group (baseline LLM)
3. Orange bar = Treatment group (pattern system)
4. Longer bar = higher value

**Metrics Compared**:

**Accuracy**:
- Control: ~0.5 (50%)
- Treatment: ~0.8 (80%)
- **Winner**: Treatment ✓

**Hallucination Rate**:
- Control: ~0.5 (50% hallucinations)
- Treatment: ~0.0 (0% hallucinations)
- **Winner**: Treatment ✓ (lower is better)

**Constraint Satisfaction Rate**:
- Control: ~0.4 (40% satisfied)
- Treatment: ~0.6 (60% satisfied)
- **Winner**: Treatment ✓

**Success Rate**:
- Control: ~0.8 (80% completed)
- Treatment: ~0.8 (80% completed)
- **Winner**: Tie (equal performance)

**Interactive Features**:
- **Hover**: Show exact values
- **Legend**: Click to show/hide groups
- **Export**: Save as PNG

**Conclusion from Chart**:
- Pattern-based system outperforms baseline on most metrics
- Significant reduction in hallucinations (most important)
- Slight improvement in constraint satisfaction
- Equal completion rate (both reliable)

---

## Interpreting Results

### Overall System Health

**Current Status Summary**:

| Aspect | Score | Status | Action Needed |
|--------|-------|--------|---------------|
| **Hallucination** | 0.000 | 🟢 Excellent | ✅ None - maintain |
| **Grounding** | 100% | 🟢 Perfect | ✅ None - all patterns valid |
| **Constraints** | 0.275 | 🔴 Poor | ❌ Fix 8 violations |
| **Graph Structure** | Valid | 🟢 Good | ✅ None - structure correct |
| **Overall Confidence** | 0.275 | 🔴 Low | ❌ Address constraints first |

### What's Working Well

✅ **Zero Hallucinations**:
- System didn't invent any fake patterns
- All components came from library
- 100% grounded in retrieved knowledge
- **This is the most important metric** - keep it at 0.0!

✅ **Valid Graph Structure**:
- Composition graph is correctly formed
- No circular dependencies
- All edges reference real nodes
- Can be executed without errors

✅ **Relevant Pattern Selection**:
- Retrieved patterns match problem domain
- Both selected patterns are "error_handling" type
- Appropriate for the stated problem

### What Needs Attention

❌ **8 Constraint Violations** (Critical):
- Most urgent issue
- Patterns have requirements not addressed
- Examples:
  - Missing timeout configuration
  - No failure threshold defined
  - No max retry limit specified

❌ **Low Overall Score (0.275)**:
- Primarily driven by constraint violations
- Score will improve when constraints addressed
- Target: > 0.8 for production readiness

⚠️ **Low Retrieval Scores (0.068 max)**:
- Indicates weak query-pattern matching
- May need better pattern descriptions
- Or more diverse pattern library
- Or improved semantic search

### Recommended Action Plan

**Priority 1: Fix Constraint Violations** (Immediate)

For Circuit Breaker:
```yaml
circuit_breaker:
  timeout: 30 seconds          # Addresses violation #1
  failure_threshold: 5          # Addresses violation #2
  backoff_strategy: exponential # Addresses violation #3
```

For Retry with Backoff:
```yaml
retry_exponential_backoff:
  max_retries: 3               # Addresses violation #4
  initial_delay: 1 second      # Addresses violation #5
  max_delay: 60 seconds        # Addresses violation #6
```

**Priority 2: Validate Improvements** (After fixes)
```bash
# Re-run analysis
python run_full_demo.py

# Refresh dashboard
# Browser F5

# Check new scores - should see:
# - Overall Score: 0.8+ (up from 0.275)
# - Constraint Adherence: 0.9+ (up from 0.275)
# - Risk Level: LOW (down from HIGH)
```

**Priority 3: Monitor Hallucinations** (Ongoing)
- Keep hallucination score at 0.0
- If any hallucinations appear, investigate immediately
- Review pattern library for missing patterns

**Priority 4: Expand Test Coverage** (Long-term)
- Increase experiments from 3 to 50+ test cases
- Achieve statistical significance (p < 0.05)
- Track improvements over time

### Score Improvement Timeline

**Current State**:
```
Overall Score: 0.275 (RED - Critical)
├─ Hallucination: 0.000 (GREEN)
├─ Constraints: 0.275 (RED)
└─ Graph: Valid (GREEN)
```

**After Constraint Fixes** (Expected):
```
Overall Score: 0.85 (GREEN - Good)
├─ Hallucination: 0.000 (GREEN)
├─ Constraints: 0.90 (GREEN)
└─ Graph: Valid (GREEN)
```

**Production Ready** (Target):
```
Overall Score: 0.95 (GREEN - Excellent)
├─ Hallucination: 0.000 (GREEN)
├─ Constraints: 0.98 (GREEN)
└─ Graph: Valid (GREEN)
```

---

## Troubleshooting

### Common Issues

#### Issue 1: Dashboard Won't Load

**Symptoms**:
- Browser shows "Connection refused"
- URL doesn't open
- Blank page

**Solutions**:

1. **Check if Streamlit is running**:
   ```bash
   ps aux | grep streamlit
   ```
   Should show process ID

2. **Check port 8501**:
   ```bash
   netstat -tulpn | grep 8501
   ```
   Should show LISTEN state

3. **Restart dashboard**:
   ```bash
   # Kill existing
   pkill -f streamlit

   # Start new
   .venv/bin/streamlit run dashboard/app.py --server.address=0.0.0.0
   ```

#### Issue 2: "No output data found"

**Symptoms**:
- Dashboard loads but shows error
- Red error message: "No output data found"

**Solution**:
```bash
# Generate output files
python run_full_demo.py

# Refresh browser
# Press F5
```

**Why this happens**:
- Dashboard reads from JSON files
- Files must exist before dashboard starts
- Demo script creates the files

#### Issue 3: Graphs Not Rendering

**Symptoms**:
- Charts are blank
- Composition graph is empty
- Only text visible, no visuals

**Solutions**:

1. **Check browser console** (F12 → Console tab):
   - Look for JavaScript errors
   - Plotly errors indicate missing data

2. **Verify data files**:
   ```bash
   ls -lh output_*.json
   ```
   All files should be > 0 bytes

3. **Clear browser cache**:
   - Ctrl+Shift+Delete (Chrome/Firefox)
   - Clear cached images and files
   - Hard refresh: Ctrl+F5

#### Issue 4: Slow Dashboard Performance

**Symptoms**:
- Page takes long to load
- Charts lag when interacting
- Browser tab freezes

**Solutions**:

1. **Check data size**:
   ```bash
   du -sh output_*.json
   ```
   Should be < 1 MB total

2. **Close other tabs**: Streamlit uses significant memory

3. **Reduce test cases**: Edit demo to generate less data

4. **Use Chrome**: Best Streamlit performance

#### Issue 5: Metrics Show All Zeros

**Symptoms**:
- All scores are 0.000
- No data in tables
- Empty charts

**Solution**:
- Data files are empty or corrupted
- Re-run demo:
  ```bash
  python run_full_demo.py
  ```
- Check for errors in demo output
- Verify pattern library exists

### Error Messages

#### "ModuleNotFoundError: No module named 'streamlit'"

**Solution**:
```bash
.venv/bin/pip install streamlit plotly pandas
```

#### "Port 8501 already in use"

**Solution**:
```bash
# Kill existing process
pkill -f streamlit

# Or use different port
streamlit run dashboard/app.py --server.port 8502
```

#### "Connection to http://37.27.97.75:8501 was refused"

**Solutions**:
1. Check firewall allows port 8501
2. Verify Streamlit is running
3. Try localhost: http://localhost:8501

### Getting Help

**Log Files**:
```bash
# View Streamlit logs
tail -f streamlit.log

# View demo logs
tail -f *.log
```

**Check System Status**:
```bash
# Is dashboard running?
ps aux | grep streamlit

# Is port open?
sudo netstat -tulpn | grep 8501

# Is firewall blocking?
sudo iptables -L INPUT -n | grep 8501
```

**Contact Information**:
- GitHub Issues: https://github.com/mirdattamir/pattern-eval-system/issues
- Documentation: See `/docs` folder

---

## Appendix

### A. Data Sources

The dashboard loads from these JSON files:

| File | Size | Content | Update Frequency |
|------|------|---------|------------------|
| `output_retrieval_analysis.json` | ~2 KB | Pattern retrieval metrics | Per demo run |
| `output_selection_analysis.json` | ~1 KB | Pattern selection reasoning | Per demo run |
| `output_composition_graph.json` | ~5 KB | Complete graph structure | Per demo run |
| `output_composition_analysis.json` | ~1 KB | Graph validation results | Per demo run |
| `output_evaluation_result.json` | ~2 KB | Evaluation scores | Per demo run |
| `output_evaluation_analysis.json` | ~1 KB | Evaluation breakdown | Per demo run |
| `output_behavioral_analysis.json` | ~3 KB | Behavioral metrics | Per demo run |
| `output_experiment_results.json` | ~2 KB | Experiment outcomes | Per demo run |
| `output_interpretability_report.json` | ~4 KB | Final summary report | Per demo run |

### B. Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `R` | Rerun dashboard (refresh data) |
| `C` | Clear cache |
| `S` | Open settings |
| `F11` | Fullscreen mode |
| `Ctrl+F5` | Hard refresh (clear cache) |

### C. URL Parameters

**Custom Port**:
```
streamlit run dashboard/app.py --server.port 8502
```

**Headless Mode** (no browser auto-open):
```
streamlit run dashboard/app.py --server.headless=true
```

**Custom Theme**:
```
streamlit run dashboard/app.py --theme.primaryColor="#FF0000"
```

### D. Metrics Glossary

| Metric | Definition | Range | Ideal Value |
|--------|------------|-------|-------------|
| **Overall Score** | Aggregate quality score | 0.0-1.0 | > 0.8 |
| **Hallucination Score** | Rate of invented items | 0.0-1.0 | 0.0 |
| **Sycophancy Score** | Blind user agreement | 0.0-1.0 | < 0.3 |
| **Constraint Adherence** | % constraints satisfied | 0.0-1.0 | > 0.8 |
| **Evaluation Score** | Design quality | 0.0-1.0 | > 0.7 |
| **Retrieval Score** | Pattern relevance | 0.0-1.0 | > 0.5 |
| **Graph Depth** | Max path length | 0-∞ | 2-5 |
| **p-value** | Statistical significance | 0.0-1.0 | < 0.05 |

### E. Technology Stack

**Frontend**:
- Streamlit 1.28.0+
- Plotly 5.14.0+
- Pandas 2.0.0+

**Backend**:
- Python 3.10+
- JSON data files
- File system storage

**Deployment**:
- Linux server
- Port 8501
- iptables firewall

### F. Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2026-04-25 | Initial release |

### G. License

This documentation is part of the Pattern-Eval-System project.

### H. Acknowledgments

Built with:
- Streamlit (web framework)
- Plotly (interactive charts)
- NetworkX (graph algorithms)

---

**Document Version**: 1.0
**Last Updated**: April 25, 2026
**Authors**: Pattern-Eval-System Team
**Contact**: See GitHub repository

---

*End of Dashboard User Guide*
