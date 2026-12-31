"""Saved execution cleanup must preserve the public notebook schema and evidence."""

from copy import deepcopy
from pathlib import Path

import nbformat

from infrastructure.extension.build import ROOT, strip_environment_noise


def test_execution_cleanup_keeps_markdown_valid_and_code_evidence():
    markdown = nbformat.v4.new_markdown_cell('A visible worked result')
    code = nbformat.v4.new_code_cell(
        'print(3)',
        execution_count=1,
        outputs=[
            nbformat.v4.new_output('stream', name='stdout', text='3\n'),
            nbformat.v4.new_output('stream', name='stderr', text='A genuine warning remains\n'),
        ],
    )
    notebook = nbformat.v4.new_notebook(cells=[markdown, code])
    expected_markdown = deepcopy(markdown)
    expected_code = deepcopy(code)
    strip_environment_noise(notebook)
    nbformat.validate(notebook)
    assert notebook.cells[0] == expected_markdown
    assert notebook.cells[1] == expected_code


def test_known_environment_warning_does_not_erase_a_real_warning():
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell('Read first'),
            nbformat.v4.new_code_cell(
                'pass',
                execution_count=2,
                outputs=[
                    nbformat.v4.new_output(
                        'stream',
                        name='stderr',
                        text='[transformers] `torch_dtype` is deprecated.\nImportant model mismatch\n',
                    ),
                    nbformat.v4.new_output('stream', name='stdout', text='kept result\n'),
                ],
            ),
        ]
    )
    strip_environment_noise(notebook)
    nbformat.validate(notebook)
    assert notebook.cells[1].execution_count == 2
    assert notebook.cells[1].outputs[0].text == 'Important model mismatch\n'
    assert notebook.cells[1].outputs[1].text == 'kept result\n'


def test_saved_outputs_do_not_name_the_machine_they_ran_on():
    warning = f"{ROOT}/.venv/lib/quant_api.py:1558: SyntaxWarning: invalid escape\n"
    cached = f"loading {Path.home()}/.cache/model\n"
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(
                "pass",
                execution_count=1,
                outputs=[
                    nbformat.v4.new_output("stream", name="stderr", text=warning),
                    nbformat.v4.new_output("stream", name="stdout", text=cached),
                ],
            )
        ]
    )
    strip_environment_noise(notebook)
    nbformat.validate(notebook)
    assert [out.text for out in notebook.cells[0].outputs] == [
        ".venv/lib/quant_api.py:1558: SyntaxWarning: invalid escape\n",
        "loading ~/.cache/model\n",
    ]


def test_external_virtualenv_is_portable_and_keeps_diagnostics(monkeypatch, tmp_path):
    import sys

    env = tmp_path / "run-specific-name"
    monkeypatch.setattr(sys, "prefix", str(env))
    diagnostic = "lib/python3.14/site-packages/example.py:2: SyntaxWarning: invalid escape"
    cell = nbformat.v4.new_code_cell(
        "pass",
        execution_count=1,
        outputs=[
            nbformat.v4.new_output("stream", name="stderr", text=f"{env}/{diagnostic}\n"),
            nbformat.v4.new_output("stream", name="stdout", text=f"{env}-other/result.txt\n"),
        ],
    )
    notebook = nbformat.v4.new_notebook(cells=[cell])
    strip_environment_noise(notebook)
    strip_environment_noise(notebook)
    nbformat.validate(notebook)
    assert notebook.cells[0].outputs[0].text == f".venv/{diagnostic}\n"
    assert "run-specific-name-other" in notebook.cells[0].outputs[1].text
