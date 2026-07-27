from pathlib import Path
import ast
import io
import re
import tokenize

root = Path(__file__).resolve().parents[1]

forbidden_literals = [
    "/Users/" + "arash/",
    "github_" + "pat_",
    "g" + "hp_",
    "-----BEGIN " + "PRIVATE KEY-----",
    "chat" + "gpt",
    "open" + "ai",
    "anthro" + "pic",
    "clau" + "de",
    "gem" + "ini",
    "co" + "pilot",
    "sandbox:" + "/mnt/data",
    "file" + "cite",
    "ask_" + "user_input",
    "python_" + "user_visible",
    "caas_" + "jupyter",
]

forbidden_workflow_literals = [
    "REQUEST_EXPLICIT_" + "APPROVAL",
    "AFTER_EXPLICIT_" + "APPROVAL",
]

case_pattern = re.compile(r"\bCASE_[0-9a-f]{12}\b")
conversational_comment_pattern = re.compile(
    r"(?i)\b("
    r"as requested|you can|you should|please run|copy the following|"
    r"run the following|tell me|send me|upload it|download it|"
    r"user asked|the user|assistant|conversation|message above|"
    r"this response|here is|below is|thank you|thanks"
    r")\b"
)

text_suffixes = {
    ".py", ".sh", ".md", ".txt", ".toml", ".yaml", ".yml",
    ".json", ".cff", ".csv",
}

violations = []

for path in root.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in text_suffixes:
        continue

    text = path.read_text(encoding="utf-8", errors="replace")
    lowered = text.lower()

    for literal in forbidden_literals:
        if literal.lower() in lowered:
            violations.append(
                f"{path.relative_to(root)}: forbidden external-tool or secret literal"
            )

    for literal in forbidden_workflow_literals:
        if literal in text:
            violations.append(
                f"{path.relative_to(root)}: interactive workflow wording"
            )

    if case_pattern.search(text):
        violations.append(
            f"{path.relative_to(root)}: project pseudonymous case key"
        )

    if path.suffix.lower() != ".py":
        continue

    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        for token in tokens:
            if (
                token.type == tokenize.COMMENT
                and conversational_comment_pattern.search(token.string)
            ):
                violations.append(
                    f"{path.relative_to(root)}:{token.start[0]}: conversational comment"
                )
    except (tokenize.TokenError, IndentationError) as exc:
        violations.append(
            f"{path.relative_to(root)}: tokenization failed: {exc}"
        )

    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if not isinstance(
                node,
                (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                continue
            docstring = ast.get_docstring(node, clean=False)
            if docstring and conversational_comment_pattern.search(docstring):
                line = node.body[0].lineno if getattr(node, "body", None) else 1
                violations.append(
                    f"{path.relative_to(root)}:{line}: conversational docstring"
                )
    except SyntaxError as exc:
        violations.append(
            f"{path.relative_to(root)}: AST parsing failed: {exc}"
        )

if violations:
    raise SystemExit("\n".join(violations))

print("REPOSITORY_SAFETY_TEST_PASSED")
