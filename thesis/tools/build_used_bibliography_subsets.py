#!/usr/bin/env python3
"""Build the two working bibliography files from citations actually used by main.tex.

Source/archive bibliography:
  thesis/endnote_formal.bib        (never modified)

Working bibliographies loaded by main.tex:
  thesis/references_endnote.bib
  thesis/references_supplemental.bib

The active TeX set is resolved recursively from thesis/main.tex through \input and
\include, so only citations that are part of the compiled thesis are counted.
"""

from __future__ import annotations

import re
from pathlib import Path


THESIS_DIR = Path(__file__).resolve().parents[1]
MAIN_TEX = THESIS_DIR / "main.tex"
ENDNOTE_SOURCE = THESIS_DIR / "endnote_formal.bib"
ENDNOTE_OUTPUT = THESIS_DIR / "references_endnote.bib"
SUPPLEMENTAL_BIB = THESIS_DIR / "references_supplemental.bib"

CITE_RE = re.compile(
    r"\\(?:[A-Za-z]*cite[A-Za-z]*|nocite)\*?"
    r"(?:\s*\[[^\]]*\]){0,2}\s*\{([^{}]+)\}",
    re.DOTALL,
)
INCLUDE_RE = re.compile(r"\\(?:input|include)\s*\{([^{}]+)\}")
ENDNOTE_KEY_RE = re.compile(r"enl\d+\Z")
ENTRY_START_RE = re.compile(r"(?m)^@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,")

# Verified, non-destructive corrections for bibliography-export errors discovered
# during the citation audit.  The archived endnote_formal.bib is intentionally
# left untouched; these replacements affect only the working bibliography files.
ENTRY_OVERRIDES: dict[str, str] = {
    "enl55": """@article{enl55,
  author       = {Yu, Xi and Zhang, Jiahao and Wang, Jundi and Wu, Hao and Wang, Wantian and Meng, Jin},
  title        = {An Adaptive Threshold Reward Function for Radar Anti-Jamming Decision-Making},
  journaltitle = {IEEE Signal Processing Letters},
  year         = {2026},
  volume       = {33},
  pages        = {883--887},
  doi          = {10.1109/LSP.2026.3656752},
}""",
    "enl62": """@article{enl62,
  author       = {Xia, Liqun and Wang, Lulu and Xie, Zhidong and Gao, Xin},
  title        = {GA-Dueling DQN Jamming Decision-Making Method for Intra-Pulse Frequency Agile Radar},
  journaltitle = {Sensors},
  year         = {2024},
  volume       = {24},
  number       = {4},
  pages        = {1325},
  doi          = {10.3390/s24041325},
}""",
    "enl115": """@article{enl115,
  author       = {Feng, Lu-Wei and Liu, Song-Tao and Xu, Hua-Zhi},
  title        = {Multifunctional Radar Cognitive Jamming Decision Based on Dueling Double Deep Q-Network},
  journaltitle = {IEEE Access},
  year         = {2022},
  volume       = {10},
  pages        = {112150--112157},
  doi          = {10.1109/ACCESS.2022.3214842},
}""",
    "enl125": """@inproceedings{enl125,
  author       = {Qian, Jialong and Shi, Shasha and Zhou, Qingsong and Li, Zhihui and Chen, Qinxian and Xu, Zhenjia and Wu, Minglin},
  title        = {Research on Cognitive Jamming Decision Making Method of Multifunctional Radar Based on PPO},
  booktitle    = {Fourth International Conference on Sensors and Information Technology (ICSI 2024)},
  year         = {2024},
  volume       = {13107},
  pages        = {131072M},
  doi          = {10.1117/12.3029110},
}""",
    "enl140": """@article{enl140,
  author       = {Thornton, Charles E. and Kozy, Mark A. and Buehrer, R. Michael and Martone, Anthony F. and Sherbondy, Kelly D.},
  title        = {Deep Reinforcement Learning Control for Radar Detection and Tracking in Congested Spectral Environments},
  journaltitle = {IEEE Transactions on Cognitive Communications and Networking},
  year         = {2020},
  volume       = {6},
  number       = {4},
  pages        = {1335--1349},
  doi          = {10.1109/TCCN.2020.3019605},
}""",
    "enl153": """@inproceedings{enl153,
  author       = {Thornton, Charles E. and Buehrer, R. Michael},
  title        = {When Is Cognitive Radar Beneficial? Insights from Dynamic Spectrum Access},
  booktitle    = {2023 IEEE Radar Conference (RadarConf23)},
  year         = {2023},
  pages        = {1--6},
  doi          = {10.1109/RADARCONF2351548.2023.10149461},
}""",
    "wang2008": """@article{wang2008,
  author  = {Wang, Alex and Krishnamurthy, Vikram},
  title   = {Signal Interpretation of Multifunction Radars: Modeling and Statistical Signal Processing With Stochastic Context-Free Grammar},
  journal = {IEEE Transactions on Signal Processing},
  year    = {2008},
  volume  = {56},
  number  = {3},
  pages   = {1106--1119},
  doi     = {10.1109/TSP.2007.908949}
}""",
    "jiang2017pomdp": """@inproceedings{jiang2017pomdp,
  author    = {Jiang, Xiaofeng and Zhou, Feng and Yang, Jian and Xi, Hongsheng},
  title     = {An Optimal POMDP-Based Anti-Jamming Policy for Cognitive Radar},
  booktitle = {2017 13th IEEE Conference on Automation Science and Engineering (CASE)},
  year      = {2017},
  pages     = {938--943},
  doi       = {10.1109/COASE.2017.8256224}
}""",
    "wang2025gameinference": """@article{wang2025gameinference,
  author  = {Wang, Yunzhu and Fu, Xiongjun and Dong, Jian and Zhao, Zhichun},
  title   = {Radar Intelligent Game Anti-Jamming Strategy Optimisation Based on Jamming Behaviour Inference and Active Induction},
  journal = {IET Radar, Sonar \\& Navigation},
  year    = {2025},
  volume  = {19},
  number  = {1},
  pages   = {e70021},
  doi     = {10.1049/rsn2.70021}
}""",
    "yang2026orbmappo": """@article{yang2026orbmappo,
  author  = {杨博阳 and 李康 and 纠博 and 姜汶岐 and 王英华 and 刘宏伟},
  title   = {基于离线奖励回填机制的智能协同干扰策略学习方法},
  journal = {雷达学报(中英文)},
  year    = {2026},
  note    = {优先出版},
  doi     = {10.12000/JR26061}
}""",
}


def strip_tex_comments(text: str) -> str:
    """Remove unescaped LaTeX comments while preserving escaped percent signs."""
    cleaned: list[str] = []
    for line in text.splitlines():
        cut = len(line)
        for idx, char in enumerate(line):
            if char != "%":
                continue
            backslashes = 0
            j = idx - 1
            while j >= 0 and line[j] == "\\":
                backslashes += 1
                j -= 1
            if backslashes % 2 == 0:
                cut = idx
                break
        cleaned.append(line[:cut])
    return "\n".join(cleaned)


def resolve_tex_target(parent: Path, raw_target: str) -> Path:
    target = raw_target.strip()
    path = Path(target)
    if not path.suffix:
        path = path.with_suffix(".tex")
    if path.is_absolute():
        raise RuntimeError(f"Absolute TeX include is not supported: {raw_target}")

    candidate = (parent.parent / path).resolve()
    if not candidate.exists():
        candidate = (THESIS_DIR / path).resolve()
    if not candidate.exists():
        raise RuntimeError(f"Cannot resolve TeX include {raw_target!r} from {parent}")
    if THESIS_DIR.resolve() not in candidate.parents and candidate != THESIS_DIR.resolve():
        raise RuntimeError(f"TeX include escapes thesis directory: {candidate}")
    return candidate


def collect_active_tex_files() -> list[Path]:
    """Follow the actual main.tex input/include graph in deterministic order."""
    ordered: list[Path] = []
    visited: set[Path] = set()

    def visit(path: Path) -> None:
        path = path.resolve()
        if path in visited:
            return
        visited.add(path)
        ordered.append(path)
        text = strip_tex_comments(path.read_text(encoding="utf-8"))
        for match in INCLUDE_RE.finditer(text):
            visit(resolve_tex_target(path, match.group(1)))

    visit(MAIN_TEX)
    return ordered


def collect_citation_keys(tex_files: list[Path]) -> set[str]:
    keys: set[str] = set()
    for tex_path in tex_files:
        text = strip_tex_comments(tex_path.read_text(encoding="utf-8"))
        for match in CITE_RE.finditer(text):
            for raw_key in match.group(1).split(","):
                key = raw_key.strip()
                if key and key != "*":
                    keys.add(key)
    return keys


def parse_bib_entries(text: str) -> tuple[list[str], dict[str, str]]:
    """Return bibliography entries in source order and exact key -> entry mapping."""
    ordered_keys: list[str] = []
    entries: dict[str, str] = {}

    for match in ENTRY_START_RE.finditer(text):
        key = match.group(2).strip()
        open_brace = text.find("{", match.start(), match.end())
        if open_brace < 0:
            raise RuntimeError(f"Cannot locate opening brace for bibliography entry {key}")

        depth = 0
        end = None
        i = open_brace
        while i < len(text):
            char = text[i]
            escaped = i > 0 and text[i - 1] == "\\"
            if not escaped:
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            i += 1

        if end is None:
            raise RuntimeError(f"Unbalanced braces in bibliography entry {key}")
        if key in entries:
            raise RuntimeError(f"Duplicate bibliography key in source: {key}")

        entries[key] = text[match.start() : end].rstrip()
        ordered_keys.append(key)

    return ordered_keys, entries


def apply_verified_overrides(entries: dict[str, str]) -> None:
    """Apply only overrides whose keys are present in the parsed bibliography."""
    for key, replacement in ENTRY_OVERRIDES.items():
        if key in entries:
            entries[key] = replacement.rstrip()


def write_subset(path: Path, header: str, ordered_keys: list[str], entries: dict[str, str]) -> None:
    body = "\n\n".join(entries[key] for key in ordered_keys)
    path.write_text(header + body + ("\n" if body else ""), encoding="utf-8")


def main() -> None:
    tex_files = collect_active_tex_files()
    cited_keys = collect_citation_keys(tex_files)

    endnote_text = ENDNOTE_SOURCE.read_text(encoding="utf-8")
    endnote_order, endnote_entries = parse_bib_entries(endnote_text)

    supplemental_text = SUPPLEMENTAL_BIB.read_text(encoding="utf-8")
    supplemental_order, supplemental_entries = parse_bib_entries(supplemental_text)

    apply_verified_overrides(endnote_entries)
    apply_verified_overrides(supplemental_entries)

    duplicate_keys = sorted(endnote_entries.keys() & supplemental_entries.keys())
    if duplicate_keys:
        raise SystemExit(
            "Citation keys duplicated between EndNote and supplemental bibliographies: "
            + ", ".join(duplicate_keys)
        )

    cited_endnote = {key for key in cited_keys if ENDNOTE_KEY_RE.fullmatch(key)}
    missing_endnote = sorted(cited_endnote - endnote_entries.keys())
    if missing_endnote:
        raise SystemExit(
            "EndNote citation keys used by the thesis are missing from "
            f"{ENDNOTE_SOURCE.name}: {', '.join(missing_endnote)}"
        )

    cited_supplemental = cited_keys - cited_endnote
    missing_supplemental = sorted(cited_supplemental - supplemental_entries.keys())
    if missing_supplemental:
        raise SystemExit(
            "Supplemental citation keys used by the thesis are missing from "
            f"{SUPPLEMENTAL_BIB.name}: {', '.join(missing_supplemental)}"
        )

    selected_endnote = [key for key in endnote_order if key in cited_endnote]
    selected_supplemental = [key for key in supplemental_order if key in cited_supplemental]

    endnote_header = (
        "% Auto-generated working subset of endnote_formal.bib.\n"
        f"% Active entries: {len(selected_endnote)} / source entries: {len(endnote_order)}.\n"
        "% Contains only EndNote records actually cited by the active main.tex include graph.\n"
        "% Verified export-error corrections are applied non-destructively by the generator.\n"
        "% Do not hand-edit; run thesis/tools/build_used_bibliography_subsets.py instead.\n"
        "% The source endnote_formal.bib remains unchanged.\n\n"
    )
    supplemental_header = (
        "% references_supplemental.bib\n"
        f"% Active entries: {len(selected_supplemental)}.\n"
        "% EndNote 之外、且被当前 main.tex 实际引用的补充参考文献。\n"
        "% 由 thesis/tools/build_used_bibliography_subsets.py 按主文档引用自动瘦身并应用已核实的元数据修正。\n"
        "% UTF-8; processed by BibLaTeX/Biber with GB/T 7714—2015.\n\n"
    )

    write_subset(ENDNOTE_OUTPUT, endnote_header, selected_endnote, endnote_entries)
    write_subset(SUPPLEMENTAL_BIB, supplemental_header, selected_supplemental, supplemental_entries)

    print(f"Active TeX files: {len(tex_files)}")
    print(f"Unique cited keys: {len(cited_keys)}")
    print(f"EndNote source entries: {len(endnote_order)}")
    print(f"Cited EndNote entries: {len(selected_endnote)}")
    print(f"Supplemental source entries before pruning: {len(supplemental_order)}")
    print(f"Cited supplemental entries: {len(selected_supplemental)}")
    print("Cited EndNote keys: " + ", ".join(selected_endnote))
    print("Cited supplemental keys: " + ", ".join(selected_supplemental))


if __name__ == "__main__":
    main()
