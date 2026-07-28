#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Time-bounded Python execution for generated code and assertion tests."""
import ast
import astunparse
from typing import List

from topoevo.tools.coding.executor_utils import function_with_timeout
from topoevo.tools.coding.executor_types import ExecuteResult, Executor
import timeout_decorator

def get_call_str(assert_statement: str) -> str:
    """Extract the called expression from an assertion AST."""
    ast_parsed = ast.parse(assert_statement)
    try:
        call_str = ast_parsed.body[0].test.left # type: ignore
    except:
        call_str = ast_parsed.body[0].test # type: ignore

    return astunparse.unparse(call_str).strip()

def get_output(func: str, assert_statement: str, timeout: int = 5) -> str:
    """Execute definitions and evaluate the assertion's call expression."""
    try:
        exec(f"from typing import *\n{func}", globals())
        func_call = get_call_str(assert_statement)
        output = function_with_timeout(eval, (func_call, globals()), timeout)
        return output
    except TimeoutError:
        return "TIMEOUT"
    except Exception as e:
        return str(e)

@timeout_decorator.timeout(5, timeout_exception=StopIteration)
def execute_code_get_return(code: str):
    """Execute code and return the local ``answer`` value when present."""
    local_vars = {}
    try:
        exec(code, {}, local_vars)
        if 'answer' in local_vars:
            return local_vars['answer']
        else:
            return None
    except StopIteration:
        return None  # Return None on timeout.
    except Exception as e:
        return f"Error occurred: {e}"

class PyExecutor(Executor):
    """Execute code and assertion tests with a timeout."""

    def execute(self, func: str, tests: List[str], timeout: int = 5, verbose: bool = True) -> ExecuteResult:
        """Run assertions against one implementation and return pass status and feedback."""
        # Combine function code and assert statement
        imports = 'from typing import *'
        func_test_list = [f'{imports}\n{func}\n{test}' for test in tests]

        # Run the tests and collect the results
        success_tests = []
        failed_tests = []
        is_passing = True
        num_tests = len(func_test_list)
        for i in range(num_tests):
            try:
                function_with_timeout(exec, (func_test_list[i], globals()), timeout)
                success_tests.append(tests[i])
            except Exception:
                output = get_output(func, tests[i], timeout=timeout)
                failed_tests.append(f"{tests[i]} # output: {output}")
                is_passing = False

        state = [test in success_tests for test in tests]

        feedback = "Tests passed:\n" + "\n".join(success_tests) + "\n\nTests failed:"
        feedback += "\n" + "\n".join(failed_tests)
        return is_passing, feedback, tuple(state)

    def evaluate(self, name: str, func: str, test: str, timeout: int = 5) -> bool:
        """Run a simplified HumanEval-style unit-test evaluation."""
        code = f"""{func}

{test}

check({name})
    """
        try:
            function_with_timeout(exec, (code, globals()), timeout)
            return True
        except Exception:
            return False
        
