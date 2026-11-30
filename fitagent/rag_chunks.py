"""Split the same Markdown corpus into fixed windows and Markdown blocks."""

import ast
import json
import re
import tokenize
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from hashlib import sha256

from markdown_it import MarkdownIt

CHUNK_SIZE = 1200
OVERLAP = 150
STRATEGY_VERSIONS = {"fixed": 1, "markdown": 4}
STRATEGIES = tuple(STRATEGY_VERSIONS)
MARKDOWN = MarkdownIt("commonmark", {"inline_definitions": True}).enable("table")
SENTENCE_END = re.compile(r"""[.!?…][»”"')\]]*(?:\s+|$)""")
LIST_MARKERS = re.compile(
    r"^[ \t]*(?:(?:[-+*]|[0-9]{1,9}[.)])(?=\s|$)\s*)+(?:\[[ xX]\](?=\s|$)\s*)?",
    re.MULTILINE,
)


@dataclass(frozen=True)
class DocumentationChunk:
    id: str
    source: str
    headings: tuple
    first_line: int
    last_line: int
    text: str

    def embedding_text(self):
        context = "\n".join(" → ".join(path) for path in self.headings if path)
        return f"{context}\n\n{self.text}" if context else self.text


def read_documentation(root):
    readme = root / "README.md"
    package = root / "fitagent"
    try:
        if (
            not readme.is_file()
            or readme.is_symlink()
            or not package.is_dir()
            or package.is_symlink()
        ):
            raise ValueError(
                "Запустите команду из корня FitAgent, где лежат README.md и fitagent/."
            )
        class_docs = _read_class_documentation(package)
        if not class_docs:
            raise ValueError(
                "Не найдена документация классов. Проверьте Markdown-файлы в fitagent/."
            )
        documents = {readme: readme.read_text(encoding="utf-8")}
        documents.update(sorted(class_docs.items()))
        return {path.relative_to(root).as_posix(): text for path, text in documents.items()}
    except SyntaxError:
        raise ValueError(
            "Не удалось проверить классы в fitagent/. Проверьте исходные Python-файлы."
        ) from None
    except (OSError, UnicodeError):
        raise ValueError(
            "Не удалось прочитать документацию. Проверьте доступ и кодировку UTF-8."
        ) from None


def _read_class_documentation(package):
    candidates = {
        path for path in package.rglob("*.md") if not path.is_symlink() and path.is_file()
    }
    documents = {}
    for folder in {path.parent for path in candidates}:
        for source in folder.glob("*.py"):
            if source.is_symlink() or not source.is_file():
                continue
            with tokenize.open(source) as stream:
                # Inspect class declarations without importing application modules.
                tree = ast.parse(stream.read())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                path = source.with_name(f"{node.name}.md")
                if path not in candidates:
                    continue
                text = path.read_text(encoding="utf-8")
                lines = text.splitlines()
                if f"# {node.name}" in lines and f"- Исходный файл: `{source.name}`" in lines:
                    documents[path] = text
    return documents


def corpus_digest(documents):
    payload = json.dumps(documents, ensure_ascii=False, sort_keys=True)
    return sha256(payload.encode("utf-8")).hexdigest()


def split_document(source, text, strategies=STRATEGIES):
    line_offsets = [0, *(match.end() for match in re.finditer("\n", text))]
    if line_offsets[-1] != len(text):
        line_offsets.append(len(text))
    heading_offsets = [0]
    heading_paths = [()]
    heading_stack = []
    markdown_spans = []
    tokens = MARKDOWN.parse(text)
    for index, token in enumerate(tokens):
        if token.level != 0 or token.map is None:
            continue
        start, end = (line_offsets[line] for line in token.map)
        if token.type == "heading_open":
            level = int(token.tag[1:])
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, tokens[index + 1].content.strip()))
            heading_offsets.append(start)
            heading_paths.append(tuple(title for _, title in heading_stack))
        elif "markdown" in strategies:
            for block_start, block_end in _split_block(
                text, start, end, tokens, index, line_offsets
            ):
                markdown_spans.append((block_start, block_end, (heading_paths[-1],)))

    results = {}
    if "fixed" in strategies:
        spans = []
        for start in range(0, len(text), CHUNK_SIZE - OVERLAP):
            end = min(start + CHUNK_SIZE, len(text))
            first = bisect_right(heading_offsets, start) - 1
            last = bisect_right(heading_offsets, end - 1)
            paths = tuple(dict.fromkeys(heading_paths[first:last]))
            spans.append((start, end, paths))
            if end == len(text):
                break
        results["fixed"] = _make_chunks("fixed", source, text, line_offsets, spans)
    if "markdown" in strategies:
        results["markdown"] = _make_chunks("markdown", source, text, line_offsets, markdown_spans)
    return results


def _split_block(text, start, end, tokens, index, line_offsets):
    raw = text[start:end]
    # Trim block separators while keeping indentation and source offsets.
    end = start + len(raw.rstrip())
    if end - start <= CHUNK_SIZE:
        yield start, end
        return

    token = tokens[index]
    block = text[start:end]
    line_boundaries = [start + match.end() for match in re.finditer("\n", block)]
    word_boundaries = [start + match.end() for match in re.finditer(r"\s+", block)]
    if token.type in {"bullet_list_open", "ordered_list_open"}:
        item_boundaries = []
        for child in tokens[index + 1 :]:
            if child.level == 0:
                break
            if child.type == "list_item_open" and child.level == 1:
                item_boundaries.append(line_offsets[child.map[0]])
        # A boundary in the whitespace after a marker would leave it separated from its item.
        marker_cuts = set()
        for marker in LIST_MARKERS.finditer(block):
            for separator in (r"\s+", "\n"):
                marker_cuts.update(
                    start + marker.start() + whitespace.end()
                    for whitespace in re.finditer(separator, marker.group())
                )
        priorities = (
            item_boundaries,
            [boundary for boundary in line_boundaries if boundary not in marker_cuts],
            [boundary for boundary in word_boundaries if boundary not in marker_cuts],
        )
    elif token.type in {"code_block", "fence", "table_open"}:
        priorities = (line_boundaries, word_boundaries)
    else:
        sentences = [start + match.end() for match in SENTENCE_END.finditer(block)]
        priorities = (sentences, word_boundaries)

    fresh_start = start
    previous_fresh_size = 0
    while fresh_start < end:
        overlap = min(OVERLAP, previous_fresh_size // 8)
        full_limit = fresh_start + CHUNK_SIZE
        cut = end
        if end > full_limit:
            preferred_limit = full_limit - overlap
            cut = preferred_limit
            for boundaries in priorities:
                position = bisect_right(boundaries, preferred_limit)
                if position and boundaries[position - 1] > fresh_start:
                    cut = boundaries[position - 1]
                    break
                if position < len(boundaries) and boundaries[position] <= full_limit:
                    cut = boundaries[position]
                    break

        # Preserve the selected new text first; repeat only what fits around it.
        start = fresh_start - min(overlap, full_limit - cut)
        for boundaries in priorities:
            position = bisect_left(boundaries, start)
            if position < len(boundaries) and boundaries[position] < fresh_start:
                start = boundaries[position]
                break
        yield start, cut
        previous_fresh_size = cut - fresh_start
        fresh_start = cut


def _make_chunks(strategy, source, text, line_offsets, spans):
    chunks = []
    for start, end, headings in spans:
        body = text[start:end]
        if not body.strip():
            continue
        identity = json.dumps((strategy, source, start, end, headings, body), ensure_ascii=False)
        chunks.append(
            DocumentationChunk(
                id=sha256(identity.encode("utf-8")).hexdigest(),
                source=source,
                headings=tuple(path for path in headings if path),
                first_line=bisect_right(line_offsets, start),
                last_line=bisect_right(line_offsets, end - 1),
                text=body,
            )
        )
    return chunks
