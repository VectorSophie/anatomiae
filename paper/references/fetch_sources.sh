#!/usr/bin/env bash
# Re-download the reference PDFs into paper/references/pdf (gitignored). Hashes: INDEX.md.
set -euo pipefail
cd "$(dirname "$0")/pdf"
get() { [ -s "$1" ] || { curl -sSfL -A "Mozilla/5.0" -o "$1" "$2"; sleep 2; }; }
while read -r name url; do [ -n "$name" ] && get "$name" "$url"; done <<'LIST'
hagendorff_2025_arxiv_2507.15328v1.pdf https://arxiv.org/pdf/2507.15328v1
hagendorff_2026_aiethics_vor.pdf https://elib.uni-stuttgart.de/server/api/core/bitstreams/48680498-9e79-45da-ac6d-3604a7094059/content
hagendorff_fabi_2023_arxiv_2301.06859v1.pdf https://arxiv.org/pdf/2301.06859v1
hagendorff_2024_mindsmachines.pdf https://elib.uni-stuttgart.de/server/api/core/bitstreams/f50d34a9-9930-499f-b0f1-49e78b06dd7d/content
hagendorff_danks_2023_aiethics.pdf https://link.springer.com/content/pdf/10.1007/s43681-022-00188-y.pdf
evaldesign_2026_arxiv_2612.15599v1.pdf https://arxiv.org/pdf/2612.15599v1
yue_2025_arxiv_2504.13837v5.pdf https://arxiv.org/pdf/2504.13837v5
jiang_2025_hivemind_arxiv_2510.22954v2.pdf https://arxiv.org/pdf/2510.22954v2
kirk_2024_prism_arxiv_2404.16019v2.pdf https://arxiv.org/pdf/2404.16019v2
rottger_2024_arxiv_2402.16786v2.pdf https://arxiv.org/pdf/2402.16786v2
faulborn_2025_arxiv_2503.16148v2.pdf https://arxiv.org/pdf/2503.16148v2
feng_2023_arxiv_2305.08283v3.pdf https://arxiv.org/pdf/2305.08283v3
santurkar_2023_arxiv_2303.17548v1.pdf https://arxiv.org/pdf/2303.17548v1
panickssery_2024_arxiv_2404.13076v1.pdf https://arxiv.org/pdf/2404.13076v1
fulay_2024_arxiv_2409.05283v2.pdf https://arxiv.org/pdf/2409.05283v2
bang_2024_arxiv_2403.18932v1.pdf https://arxiv.org/pdf/2403.18932v1
ceron_2024_arxiv_2402.17649v3.pdf https://arxiv.org/pdf/2402.17649v3
dominguez_olmedo_arxiv_2306.07951v4.pdf https://arxiv.org/pdf/2306.07951v4
fisher_2025_arxiv_2503.05728v2.pdf https://arxiv.org/pdf/2503.05728v2
bai_2022_arxiv_2204.05862v1.pdf https://arxiv.org/pdf/2204.05862v1
gabriel_2020_arxiv_2001.09768v2.pdf https://arxiv.org/pdf/2001.09768v2
geifman_2017_arxiv_1705.08500v2.pdf https://arxiv.org/pdf/1705.08500v2
rozado_2024_plosone.pdf https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0306621&type=printable
lim_rottger_2026_eacl_findings.pdf https://aclanthology.org/2026.findings-eacl.122.pdf
davani_2022_tacl.pdf https://aclanthology.org/2022.tacl-1.6.pdf
ball_hackemann_2026_icml.pdf https://raw.githubusercontent.com/mlresearch/v306/main/assets/ball26c/ball26c.pdf
kim_lee_lee_2025_icml.pdf https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25am/kim25am.pdf
arxiv_2606.00048v3.pdf https://arxiv.org/pdf/2606.00048v3
arxiv_2609.23039v1.pdf https://arxiv.org/pdf/2609.23039v1
arxiv_2502.19463v2.pdf https://arxiv.org/pdf/2502.19463v2
Formatting_Instructions_For_NeurIPS_2026.zip https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip
LIST
