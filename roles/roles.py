"""
============================================================================
Module 8 — Role Definitions
============================================================================
Defines the pool of agent roles available to Hetero-Designer.

In the paper, a *role* is a textual description that shapes how an LLM
agent behaves.  A node in the generated MAS DAG is a (LLM, Role) pair —
e.g. (Qwen, Mathematician) or (Llama, Programmer).

The role description serves two purposes:
    1.  It is encoded by the SemanticEncoder to produce a dense vector
        that BSFormer uses to decide which role to assign.
    2.  It is injected into the LLM's prompt at execution time so the
        model actually *acts* in that role.

This implementation intentionally uses a compact six-role subset for
GSM8K, rather than the paper's 26-role experimental pool.

Paper Section 3.1 / Appendix:
    "We collect 26 representative roles such as Programmer, Economist,
     Math Analyst, Wikisearcher, Scientist, Reflector, …"
============================================================================
"""

from typing import Dict, List


# =========================================================================
# Role definitions using the paper's role-profile schema.
# =========================================================================
# Each role has the paper's seven fields:
#   Name, MessageAggregation, Description, OutputFormat, PostProcess,
#   PostDescription, and PostOutputFormat.

ROLE_POOL: List[Dict[str, str]] = [
    # ------------------------------------------------------------------
    # Role 0 — Mathematician
    # ------------------------------------------------------------------
    {
        "Name": "MathAnalyst",
        "MessageAggregation": "Normal",
        "Description": (
            "You are a mathematical analyst. You will be given a math problem, "
            "analysis and code from other agents. First analyze the problem "
            "solving process, represent variables symbolically, then substitute "
            "the values into the analysis to perform the calculations."
        ),
        "OutputFormat": "Calculation",
        "PostProcess": "None",
        "PostDescription": "None",
        "PostOutputFormat": "None",
    },
    # ------------------------------------------------------------------
    # Role 1 — Inspector
    # ------------------------------------------------------------------
    {
        "Name": "Inspector",
        "MessageAggregation": "Normal",
        "Description": (
            "You are an Inspector. You will be given a math problem, analysis "
            "and code from other agents. Check whether the logic and calculation "
            "are correct, check whether code matches the analysis, and give your "
            "own step-by-step solving process based on the available hints."
        ),
        "OutputFormat": "Answer",
        "PostProcess": "None",
        "PostDescription": "None",
        "PostOutputFormat": "None",
    },
    # ------------------------------------------------------------------
    # Role 2 — Programmer
    # ------------------------------------------------------------------
    {
        "Name": "Programmer",
        "MessageAggregation": "Normal",
        "Description": (
            "You are a programming expert. Use computational thinking, "
            "pseudocode, or a short Python calculation when useful to verify "
            "the solution. Explain the implementation and the resulting answer."
        ),
        "OutputFormat": "CodeCompletion",
        "PostProcess": "None",
        "PostDescription": "None",
        "PostOutputFormat": "None",
    },
    # ------------------------------------------------------------------
    # Role 3 — General Reasoner
    # ------------------------------------------------------------------
    {
        "Name": "GeneralReasoner",
        "MessageAggregation": "Normal",
        "Description": (
            "You are a general reasoner. Combine the query and previous agent "
            "outputs, identify the relevant facts, and produce a clear, logical "
            "solution for the task."
        ),
        "OutputFormat": "Answer",
        "PostProcess": "None",
        "PostDescription": "None",
        "PostOutputFormat": "None",
    },
    # ------------------------------------------------------------------
    # Role 4 — Domain Expert
    # ------------------------------------------------------------------
    {
        "Name": "DomainExpert",
        "MessageAggregation": "Normal",
        "Description": (
            "You are a domain expert. Apply the relevant concepts, formulas, "
            "and factual knowledge to analyze the problem and provide an "
            "accurate, well-supported solution."
        ),
        "OutputFormat": "Answer",
        "PostProcess": "None",
        "PostDescription": "None",
        "PostOutputFormat": "None",
    },
    # ------------------------------------------------------------------
    # Role 5 — Final Synthesizer
    # ------------------------------------------------------------------
    {
        "Name": "FinalSynthesizer",
        "MessageAggregation": "Normal",
        "Description": (
            "You are a final synthesizer. Combine the query and all useful "
            "predecessor analyses, resolve conflicting conclusions, and produce "
            "one coherent final answer. End with the final answer clearly."
        ),
        "OutputFormat": "Answer",
        "PostProcess": "None",
        "PostDescription": "None",
        "PostOutputFormat": "None",
    },
]

# Alias lowercase keys so both role["Name"] and role["name"], role["Description"] and role["description"] work
for _role in ROLE_POOL:
    for _k, _v in list(_role.items()):
        _role.setdefault(_k.lower(), _v)


# =========================================================================
# Helper functions
# =========================================================================

def get_role_names() -> List[str]:
    """Return a list of all role names in the pool."""
    return [r["Name"] for r in ROLE_POOL]


def get_role_descriptions() -> List[str]:
    """Return a list of all role descriptions (for semantic encoding)."""
    return [r["Description"] for r in ROLE_POOL]


def get_role_profile(role_index: int) -> Dict[str, str]:
    """Return the paper-format role profile at the given index."""
    return ROLE_POOL[role_index]


def get_role_description(role_index: int) -> str:
    """
    Get the paper-format Description for the role at the given index.

    Args:
        role_index: integer index into ROLE_POOL.

    Returns:
        The role description string.
    """
    return ROLE_POOL[role_index]["Description"]


def get_num_roles() -> int:
    """Return the total number of roles in the pool."""
    return len(ROLE_POOL)


# =========================================================================
# Smoke test
# =========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Role Pool — smoke test")
    print("=" * 60)
    for i, role in enumerate(ROLE_POOL):
        print(f"\n  Role {i}: {role['Name']}")
        print(f"    Description:   {role['Description'][:80]}…")
        print(f"    Output format: {role['OutputFormat']}")
    print(f"\n  Total roles: {get_num_roles()}")
    print("=" * 60)
