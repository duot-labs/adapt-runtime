"""
Script to generate realistic SWE-bench and GAIA multi-turn agent traces.
Contains realistic repository environments, system prompts, tool schemas,
and multi-turn tool interaction steps.
"""

import json
import os
import random

def generate_swebench_traces(output_path: str, num_sessions: int = 16):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    repositories = [
        {
            "name": "django/django",
            "lang": "Python",
            "env": "Python 3.10, PostgreSQL 14, git 2.39",
            "sys_context": (
                "You are an expert autonomous software engineering agent running inside the django/django repository workspace.\n"
                "Directory Structure:\n"
                "- django/db/models/ (query.py, sql/compiler.py, fields/)\n"
                "- django/core/handlers/ (base.py, wsgi.py, asgi.py)\n"
                "- django/contrib/admin/ (options.py, views.py)\n"
                "- tests/ (runtests.py, queries/, model_fields/)\n"
                "Execution Protocol: Adhere strictly to Django coding guidelines, use git diff for patch validation, and run pytest/runtests.py.\n"
                "Available Tool Schemas:\n"
                "1. view_file: {'path': 'string', 'start_line': 'int', 'end_line': 'int'}\n"
                "2. grep_search: {'query': 'string', 'path': 'string', 'is_regex': 'boolean'}\n"
                "3. execute_bash: {'command': 'string', 'timeout': 'int'}\n"
                "4. apply_patch: {'patch_content': 'string'}\n"
            ),
            "issues": [
                {
                    "id": "django_11099",
                    "title": "QuerySet.values() with extra() crashes with KeyError when selected fields are duplicated.",
                    "turns": [
                        ("grep_search for 'extra_select' in django/db/models/sql/query.py", "grep_search", 1.8),
                        ("view_file django/db/models/sql/query.py from line 210 to 255", "view_file", 1.2),
                        ("execute_bash 'python tests/runtests.py queries.test_extra --settings=test_sqlite'", "execute_bash", 3.4),
                        ("apply_patch deduplicating extra_select dictionary keys and re-running test suite", "apply_patch", 2.1),
                    ]
                },
                {
                    "id": "django_11133",
                    "title": "HttpResponse.delete_cookie() doesn't preserve samesite flag when set in settings.",
                    "turns": [
                        ("grep_search for 'delete_cookie' in django/http/response.py", "grep_search", 1.5),
                        ("view_file django/http/response.py from line 180 to 220", "view_file", 1.1),
                        ("execute_bash 'python tests/runtests.py responses.test_cookie'", "execute_bash", 2.8),
                        ("apply_patch to pass samesite attribute in delete_cookie and verify", "apply_patch", 1.9),
                    ]
                },
                {
                    "id": "django_11206",
                    "title": "decimal_validator produces invalid error message when max_digits is exceeded.",
                    "turns": [
                        ("grep_search for 'DecimalValidator' in django/core/validators.py", "grep_search", 1.4),
                        ("view_file django/core/validators.py from line 320 to 365", "view_file", 1.0),
                        ("execute_bash 'python tests/runtests.py validators.test_decimal'", "execute_bash", 2.6),
                        ("apply_patch correcting plural formatting in DecimalValidator message", "apply_patch", 1.7),
                    ]
                },
                {
                    "id": "django_11400",
                    "title": "Ordering by related reverse OneToOneField in admin changelist raises FieldDoesNotExist.",
                    "turns": [
                        ("grep_search for 'lookup_allowed' in django/contrib/admin/views/main.py", "grep_search", 1.9),
                        ("view_file django/contrib/admin/views/main.py from line 280 to 330", "view_file", 1.3),
                        ("execute_bash 'python tests/runtests.py admin_changelist.test_ordering'", "execute_bash", 3.5),
                        ("apply_patch resolving reverse OneToOneField relationship lookups in changelist", "apply_patch", 2.2),
                    ]
                }
            ]
        },
        {
            "name": "sympy/sympy",
            "lang": "Python",
            "env": "Python 3.11, mpmath 1.3, git 2.39",
            "sys_context": (
                "You are an expert mathematical software engineering agent running inside the sympy/sympy symbolic math repository.\n"
                "Directory Structure:\n"
                "- sympy/core/ (expr.py, basic.py, symbol.py, numbers.py)\n"
                "- sympy/solvers/ (solveset.py, ode.py, pde.py)\n"
                "- sympy/integrals/ (integrals.py, risch.py, transforms.py)\n"
                "- sympy/simplify/ (simplify.py, trigsimp.py)\n"
                "Execution Protocol: Ensure exact precision arithmetic, verify mathematical proofs, run sympy unit test suite via bin/test.\n"
                "Available Tool Schemas:\n"
                "1. view_file: {'path': 'string', 'start_line': 'int', 'end_line': 'int'}\n"
                "2. grep_search: {'query': 'string', 'path': 'string', 'is_regex': 'boolean'}\n"
                "3. execute_bash: {'command': 'string', 'timeout': 'int'}\n"
                "4. apply_patch: {'patch_content': 'string'}\n"
            ),
            "issues": [
                {
                    "id": "sympy_14774",
                    "title": "sieve.primerange() infinite loops when start is negative infinity or non-integer float.",
                    "turns": [
                        ("grep_search for 'def primerange' in sympy/ntheory/generate.py", "grep_search", 1.6),
                        ("view_file sympy/ntheory/generate.py from line 350 to 395", "view_file", 1.1),
                        ("execute_bash 'bin/test sympy/ntheory/tests/test_generate.py'", "execute_bash", 3.8),
                        ("apply_patch clamping primerange lower bounds to integers >= 2 and verify", "apply_patch", 2.0),
                    ]
                },
                {
                    "id": "sympy_14818",
                    "title": "Matrix.nullspace() returns incorrect basis for underdetermined symbolic systems.",
                    "turns": [
                        ("grep_search for 'def nullspace' in sympy/matrices/matrices.py", "grep_search", 1.7),
                        ("view_file sympy/matrices/matrices.py from line 1050 to 1110", "view_file", 1.4),
                        ("execute_bash 'bin/test sympy/matrices/tests/test_matrices.py -k nullspace'", "execute_bash", 4.1),
                        ("apply_patch restoring pivot normalization in nullspace rref reduction", "apply_patch", 2.3),
                    ]
                },
                {
                    "id": "sympy_15011",
                    "title": "lambdify fails with curly braces in MatrixSymbol names when using numba backend.",
                    "turns": [
                        ("grep_search for 'lambdify' in sympy/utilities/lambdify.py", "grep_search", 1.5),
                        ("view_file sympy/utilities/lambdify.py from line 420 to 475", "view_file", 1.2),
                        ("execute_bash 'bin/test sympy/utilities/tests/test_lambdify.py'", "execute_bash", 3.2),
                        ("apply_patch sanitizing symbol identifier names before numba JIT compilation", "apply_patch", 1.8),
                    ]
                },
                {
                    "id": "sympy_15345",
                    "title": "trigsimp() hangs on nested hyperbolic cosines with rational arguments.",
                    "turns": [
                        ("grep_search for 'def trigsimp' in sympy/simplify/trigsimp.py", "grep_search", 1.6),
                        ("view_file sympy/simplify/trigsimp.py from line 450 to 510", "view_file", 1.3),
                        ("execute_bash 'bin/test sympy/simplify/tests/test_trigsimp.py'", "execute_bash", 3.6),
                        ("apply_patch adding recursion depth limit in hyperbolic term simplification", "apply_patch", 2.1),
                    ]
                }
            ]
        }
    ]

    traces = []
    sess_idx = 0
    while len(traces) < num_sessions:
        repo = repositories[sess_idx % len(repositories)]
        issue = repo["issues"][(sess_idx // len(repositories)) % len(repo["issues"])]
        
        session_id = f"swebench_{issue['id']}_{sess_idx:02d}"
        sys_prompt = repo["sys_context"]
        turns = []
        for t_idx, (prompt, tool_name, delay) in enumerate(issue["turns"]):
            turns.append({
                "turn_index": t_idx,
                "user_prompt": f"Step {t_idx + 1}: {prompt}",
                "est_tool_name": tool_name,
                "est_tool_delay_sec": round(delay, 2)
            })

        traces.append({
            "session_id": session_id,
            "system_prompt": sys_prompt,
            "turns": turns,
            "priority_class": "HIGH" if (sess_idx % 3 == 0) else "NORMAL"
        })
        sess_idx += 1

    with open(output_path, "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t) + "\n")
    print(f"Generated {len(traces)} SWE-bench traces -> {output_path}")


def generate_gaia_traces(output_path: str, num_sessions: int = 16):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    gaia_system_prompt = (
        "You are GAIA (General AI Assistant), an advanced multimodal reasoning agent designed to answer complex, "
        "multi-step factual and analytical questions requiring real-world web browsing, document parsing, and Python calculation.\n"
        "Available Tool Schemas:\n"
        "1. web_search: {'query': 'string', 'max_results': 'int'}\n"
        "2. document_reader: {'url_or_path': 'string', 'extract_format': 'tables|text|json'}\n"
        "3. python_interpreter: {'code': 'string', 'timeout': 'int'}\n"
        "4. math_calculator: {'expression': 'string'}\n"
        "Guidelines:\n"
        "- Think step-by-step before calling each tool.\n"
        "- Provide concise final answers with verifiable citations.\n"
    )

    gaia_tasks = [
        {
            "id": "gaia_lvl2_001",
            "topic": "Financial SEC Analysis",
            "turns": [
                ("Search EDGAR database for Apple Inc (AAPL) FY2023 Form 10-K consolidated balance sheets.", "web_search", 1.8),
                ("Extract total current assets, inventories, and cash equivalents from AAPL 10-K document.", "document_reader", 2.2),
                ("Run Python interpreter to compute Quick Ratio and Working Capital changes.", "python_interpreter", 1.5),
                ("Verify financial calculations against analyst consensus and format output table.", "math_calculator", 1.0),
            ]
        },
        {
            "id": "gaia_lvl2_002",
            "topic": "Global Climate Trends",
            "turns": [
                ("Query NOAA Global Surface Temperature anomalies dataset for years 2010 to 2024.", "web_search", 2.0),
                ("Download and parse NetCDF / CSV surface temperature grid data.", "document_reader", 2.5),
                ("Execute Python script calculating moving average decadal rate of warming (deg C / decade).", "python_interpreter", 1.8),
                ("Cross-check anomalies with Copernicus ERA5 climate reanalysis summary.", "web_search", 1.5),
            ]
        },
        {
            "id": "gaia_lvl3_003",
            "topic": "Semiconductor Fab Logistics",
            "turns": [
                ("Search TSMC N3E node wafer pricing estimates and 3nm transistor density roadmaps.", "web_search", 1.9),
                ("Extract wafer defect density and die size metrics from IEEE ISSCC technical report.", "document_reader", 2.4),
                ("Run Python Monte Carlo model calculating die yield per 300mm wafer using Murphy yield model.", "python_interpreter", 2.1),
                ("Summarize effective cost per good die across varying die sizes (100mm2 to 400mm2).", "math_calculator", 1.2),
            ]
        },
        {
            "id": "gaia_lvl3_004",
            "topic": "Biomedical Literature Synthesis",
            "turns": [
                ("Search PubMed Central for recent clinical trials on GLP-1 receptor agonists in neurodegeneration.", "web_search", 2.2),
                ("Parse abstract tables and hazard ratios from published Phase 2 randomised trial papers.", "document_reader", 2.6),
                ("Run Python script to aggregate pooled odds ratio and calculate 95% confidence intervals.", "python_interpreter", 1.7),
                ("Synthesize adverse event profile comparisons and clinical efficacy conclusion.", "document_reader", 1.4),
            ]
        }
    ]

    traces = []
    sess_idx = 0
    while len(traces) < num_sessions:
        task = gaia_tasks[sess_idx % len(gaia_tasks)]
        session_id = f"gaia_{task['id']}_{sess_idx:02d}"
        
        turns = []
        for t_idx, (prompt, tool_name, delay) in enumerate(task["turns"]):
            turns.append({
                "turn_index": t_idx,
                "user_prompt": f"Task Step {t_idx + 1}: {prompt}",
                "est_tool_name": tool_name,
                "est_tool_delay_sec": round(delay, 2)
            })

        traces.append({
            "session_id": session_id,
            "system_prompt": gaia_system_prompt,
            "turns": turns,
            "priority_class": "HIGH" if (sess_idx % 2 == 0) else "NORMAL"
        })
        sess_idx += 1

    with open(output_path, "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t) + "\n")
    print(f"Generated {len(traces)} GAIA traces -> {output_path}")

if __name__ == "__main__":
    generate_swebench_traces("data/traces/swebench_traces.jsonl", num_sessions=24)
    generate_gaia_traces("data/traces/gaia_traces.jsonl", num_sessions=24)
