"""Convert the project's manuscript Markdown to IEEEtran LaTeX source."""
import re

from scripts.run_experiments import ROOT

RESEARCH = ROOT / "research"
SPECIAL = {
    "\\": r"\textbackslash{}", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$",
    "_": r"\_", "{": r"\{", "}": r"\}", "–": "--", "—": "---",
    "“": "“", "”": "”", "×": r"\(\times\)", "≤": r"\(\leq\)", "≥": r"\(\geq\)",
    "α": r"\(\alpha\)", "γ": r"\(\gamma\)", "⁻": "", "⁶": "",
}


def escape(value):
    return "".join(SPECIAL.get(character, character) for character in value.replace("10⁻⁶", "0.000001"))


def paragraph(line, cited):
    pattern = r"(\*\*.*?\*\*|\[\d+\](?:–\[\d+\])?)"
    parts = []
    for part in re.split(pattern, line):
        if part.startswith("**") and part.endswith("**"):
            parts.append(r"\textbf{" + escape(part[2:-2]) + "}")
        elif re.fullmatch(r"\[\d+\](?:–\[\d+\])?", part):
            endpoints = list(map(int, re.findall(r"\d+", part)))
            numbers = list(range(endpoints[0], endpoints[-1] + 1))
            for number in numbers:
                if number not in cited:
                    cited.append(number)
            parts.append(r"\cite{" + ",".join(f"ref{number}" for number in numbers) + "}")
        else:
            parts.append(escape(part))
    return "".join(parts)


def main():
    prose, bibliography = (RESEARCH / "MANUSCRIPT.md").read_text(encoding="utf-8").split("## References")
    references = {}
    for line in bibliography.splitlines():
        match = re.fullmatch(r"\[(\d+)\] (.*), “\[(.*)\]\((https?://.*)\),” (.*)\.", line)
        if match:
            number, authors, title, url, year = match.groups()
            references[int(number)] = (
                escape(authors) + ", ”" + escape(title) + ",” " + escape(year) +
                r". [Online]. Available: \url{" + url + "}"
            )
    lines = [line.strip() for line in prose.splitlines() if line.strip()]
    result = [
        r"\documentclass[conference]{IEEEtran}", r"\usepackage{graphicx,booktabs,cite,url}",
        r"\title{" + escape(lines[0][2:]) + "}", r"\author{}",
        r"\begin{document}", r"\maketitle",
    ]
    cited = []
    index = 1
    while index < len(lines):
        line = lines[index]
        index += 1
        if line.startswith(("**Abstract—**", "**Index Terms—**")):
            name = "abstract" if "Abstract" in line else "IEEEkeywords"
            result += [rf"\begin{{{name}}}", escape(line.split("**", 2)[2].strip()), rf"\end{{{name}}}"]
        elif line.startswith("## "):
            result.append(r"\section{" + escape(line.split(". ", 1)[1]) + "}")
        elif line.startswith("!["):
            image = re.search(r"\(([^)]+)\)$", line)[1]
            caption = re.sub(r"^Fig\. \d+\.\s*", "", lines[index])
            index += 1
            result += [r"\begin{figure*}[t]", r"\centering",
                       rf"\includegraphics[width=.88\textwidth]{{{image}}}",
                       r"\caption{" + escape(caption) + "}", r"\end{figure*}"]
        elif line.startswith("**Table "):
            label = re.sub(r"^\*\*Table [IVX]+\.\s*|\*\*$", "", line)
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                row = [cell.strip() for cell in lines[index].strip("|").split("|")]
                if not all(re.fullmatch(r"[-:]+", cell) for cell in row):
                    rows.append(row)
                index += 1
            result += [r"\begin{table*}[t]", r"\centering",
                       r"\caption{" + escape(label) + "}",
                       r"\resizebox{\textwidth}{!}{\begin{tabular}{" +
                       "l" + "c" * (len(rows[0]) - 1) + "}", r"\toprule"]
            for i, row in enumerate(rows):
                result.append(" & ".join(map(escape, row)) + r" \\")
                if i == 0:
                    result.append(r"\midrule")
            result += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
        else:
            result += [paragraph(line, cited), ""]
    result.append(r"\begin{thebibliography}{99}")
    for number in cited:
        result.append(rf"\bibitem{{ref{number}}} " + references[number])
    result += [r"\end{thebibliography}", r"\end{document}", ""]
    (RESEARCH / "MANUSCRIPT.tex").write_text("\n".join(result), encoding="utf-8")


if __name__ == "__main__":
    main()
