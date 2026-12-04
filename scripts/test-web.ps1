$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
Push-Location $projectRoot
try {
    $tests = @(
        'tests/test_public_showcase.py',
        'tests/test_report_qa.py', 'tests/test_report_qa_api.py',
        'tests/test_report_qa_eval.py', 'tests/test_report_qa_real_core.py',
        'tests/test_report_qa_review.py',
        'tests/test_advice_context.py', 'tests/test_advice_context_lifecycle.py',
        'tests/test_advice_knowledge.py', 'tests/test_advice_editorial_review.py',
        'tests/test_advice_report.py', 'tests/test_advice_report_api.py',
        'tests/test_local_mock_api.py', 'tests/test_live_web_api.py', 'tests/test_live_web_race.py'
    )
    & $python -B -m pytest -p no:cacheprovider @tests -q
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
