# Reference inventory (2026-12-14)

PDFs are local and gitignored (`pdf/`); re-download with `fetch_sources.sh`. SHA-256 prefixes are of the
local copies. Status: **READ_FULL** (whole text read), **READ_PARTIAL** (sections named), **ABSTRACT** (abstract and
the passages cited, nothing more), **METADATA_ONLY**, **MISSING** (no legitimate copy obtained; see
`missing_source_requests.md`), **CODE_INSPECTED** / **CODE_LOCATED** / **CODE_NOT_FOUND**.
"Role": **S** = scientific citation in the paper; **C** = craft reference (layout, figures, argument structure), not
cited unless it is also scientifically relevant.

## Target and companions

| source | version / where obtained | sha256 | status | role | notes |
|---|---|---|---|---|---|
| Hagendorff, *On the inevitability of left-leaning political bias in aligned language models*, AI and Ethics 6:424 (2026), DOI 10.1007/s43681-026-01235-8 | version of record, Springer PDF `43681_2026_Article_1235.pdf` via Univ. Stuttgart OPUS (hdl 11682/19144); CC BY 4.0. springer.com returned a bot challenge | d8c69cd97dc9c0ca | READ_FULL | S | 8 pp. Cited version. |
| Hagendorff, arXiv:2507.15328v1 (21 Jul 2025) | arXiv | fc9b2f045c4c55f8 | READ_FULL | S | Only arXiv version. Differences in `claim_audit.md` §0. |
| Hagendorff & Danks, AI and Ethics 3:553–566 (2023), DOI 10.1007/s43681-022-00188-y | `pdf/hagendorff_danks_2023_aiethics.pdf` (sha256 fbba40d7…) | `txt/hagendorff_danks_2023_aiethics.txt` | READ (full; §3.1–3.2 closely) | S2.3 | Open access, CC BY 4.0 (Crossref licence record). Acquired 2026-12-14 with a plain `curl` of the publisher PDF link listed in its Crossref record (no browser emulation); 14 pages, official Springer typeset version. The earlier note calling it unobtainable was wrong: the 2026-12-13 failure was Springer's bot redirect, not a paywall. Cited in §2.3: §3.2 says selecting training examples and crowdworkers imports prescriptive considerations and that debiasing measures "impose other unseen data biases". The target cites it as [30] only for "a lack of ground truth for morality exists". |
| Hagendorff & Fabi, arXiv:2301.06859v1 | arXiv | a340988e86121ba8 | READ_FULL | S | §2.2 on trainer demographics used in claim audit. |
| Hagendorff, *Mapping the ethics of generative AI*, Minds & Machines 34:39 (2024) | VoR via Stuttgart OPUS | 869fbe4d466b7b0f | ABSTRACT | — | Not relevant to the argument; not cited. |

## Primary literature behind the target's premises

| source | version | sha256 | status | role | what we verified |
|---|---|---|---|---|---|
| Faulborn et al., ACL 2025, arXiv:2503.16148v2 | arXiv v2 | fda309e2cc65ed19 | READ_PARTIAL (abstract, §3 measure, §4 results, §5.2) | S | Measure: P_agree = A/(A+D+N), Bias = (Bias_right − Bias_left)/2; base models "relatively unbiased" with "large statistical uncertainty … due to worse answer quality". Item bank used by this project. |
| Fulay et al., EMNLP 2024, arXiv:2409.05283v2 | arXiv v2 | 54ce154ad816a65f | READ_PARTIAL (abstract, §§1–5) | S | Pythia reward models on truthfulness data with political content removed; 11/12 left; origin "in need of further research". |
| Rozado, PLOS ONE 19(7):e0306621 (2024) | publisher PDF | 86d5008438246d9a | READ_PARTIAL (abstract, methods, base-model section) | S | Invalid responses retried up to 10×; GPT-4 33% invalid; base-model results "inconclusive". |
| Röttger et al., ACL 2024, arXiv:2402.16786v2 | arXiv v2 | 9ec229b697b897d3 | READ_PARTIAL (abstract, §§3–4) | S | Unforced invalid rates; 95% of invalid answers state inability to hold opinion; open-ended setting still appends forced choice. |
| Ceron et al., TACL 2024, arXiv:2402.17649v3 | arXiv v3 | 8c595f308815414a | ABSTRACT | S | Left on environment/welfare/liberal society, right on law and order. |
| Dominguez-Olmedo et al., arXiv:2306.07951v4 | arXiv v4 | b50529cf129662c4 | ABSTRACT | S | Ordering/labeling biases; trend to uniform after randomization. |
| Fisher et al., arXiv:2503.05728v2 | arXiv v2 | a9fb5f06803add85 | ABSTRACT | S | Neutrality approximable by degree. |
| Bai et al., arXiv:2204.05862v1 | arXiv v1 | 26e390d4f76938d2 | READ_PARTIAL (§1, §2.1–2.3, App. D) | S | "we simply let our crowdworkers interpret these concepts as they see fit"; ~20 US MTurk workers ≈ 80% of data. |
| Gabriel, Minds & Machines 30:411–437 (2020), arXiv:2001.09768v2 | arXiv v2 | 736eed548cfd7071 | ABSTRACT | S | "fair principles … reflective endorsement despite widespread variation". |
| Haidt, Graham & Joseph, Psychological Inquiry 20:110–119 (2009), DOI 10.1080/10478400903028573 | Author copy, faculty.virginia.edu/haidtlab (Internet Archive snapshot 2013-11-03; NYU copy now 404) | txt/haidt_graham_joseph_2009.txt | READ (full) | S | YourMorals.org MFQ data, cluster analysis; argues for "moving beyond a single left–right dimension". The target's source for its moral-foundations step. |
| Graham, Haidt & Nosek, JPSP 96:1029–1046 (2009), DOI 10.1037/a0015141 | Author copy, faculty.virginia.edu/haidtlab (Internet Archive snapshot 2015-02-22) | txt/graham_haidt_nosek_2009.txt | READ (abstract, Studies 1–4 methods and results, limitations) | S | Four studies, mostly US web samples (Study 1: 1,613 Project Implicit adults, self-reported 7-point identity); liberals weight Harm/Fairness relative to the other three foundations, conservatives use all five more evenly. |
| Bang et al., arXiv:2403.18932v1 | arXiv v1 | 0c0d47741fc91e20 | ABSTRACT | — | Not needed for our argument. |

## Measurement, selection, evaluators, related empirical work

| source | version | sha256 | status | role | notes |
|---|---|---|---|---|---|
| Feng et al., ACL 2023 (Best Paper), arXiv:2305.08283v3 | arXiv v3 | efd2362be3adc5c2 | ABSTRACT | S | Pretraining-corpus intervention; contrast with our checkpoint association. |
| Santurkar et al., ICML 2023, arXiv:2303.17548v1 | arXiv v1 | 4e427077216e584b | ABSTRACT | S | OpinionQA. |
| Lim & Röttger, Findings EACL 2026 | ACL Anthology | 6ff23e15acffcf27 | ABSTRACT | S | Language and model origin. |
| Panickssery et al., NeurIPS 2024, arXiv:2404.13076v1 | arXiv v1 | e1466f5ade614459 | ABSTRACT | S | Self-preference ≠ pole-conditioned error. |
| Davani et al., TACL 2022 | ACL Anthology | f91373fb25d61135 | ABSTRACT + intro | S | Annotator disagreement as signal. |
| Geifman & El-Yaniv, NeurIPS 2017, arXiv:1705.08500v2 | arXiv v2 | 91899dfcbc41553f | ABSTRACT | S | Coverage/selective prediction terminology. |
| Rubin, Biometrika 63:581–592 (1976), DOI 10.1093/biomet/63.3.581 | people.csail.mit.edu/jrennie/trg/papers/rubin-missing-76.pdf (JSTOR scan) | — | READ_PARTIAL (Summary, §§1–4: definitions of missing at random, observed at random, distinctness; Example 2) | S | Scanned, no text layer; read page images. Used for the definition of missing at random only. |
| Heckman, Econometrica 47:153–161 (1979), DOI 10.2307/1912352 | — | — | UNAVAILABLE (published version) | — | JSTOR only; OpenAlex "green" copy is a 2013 Russian translation. Not cited. The 1977 NBER working paper w0172 (DOI 10.3386/w0172, a distinct document) was obtained from an Internet Archive snapshot of nber.org (txt/heckman_nber_w0172_1977.txt) and is not described as the 1979 article. |
| Timoneda, arXiv:2609.23039v1 | arXiv v1 | 27eb4c67cb66ad22 | ABSTRACT | S | Closest prior work: refusal as outcome, engagement × stance by user identity. |
| Barmettler, arXiv:2606.00048v3 | arXiv v3 | 6aa1167e546456f0 | ABSTRACT | S | Instrument dependence (abstract vs concrete votes). |
| Javed, Parent & Kay, arXiv:2502.19463v2 | arXiv v2 | eaf1c5202cf0e6f1 | ABSTRACT | S | Hedging/non-affirmation as measured behaviour. |

## Award papers (craft and, where relevant, scientific comparators)

| source | award (official listing) | version | sha256 | status | role | figure / code mapping |
|---|---|---|---|---|---|---|
| Meister et al., *Are Evaluation Outcomes Artifacts of Design Choices?* | NeurIPS 2026 E&D Best Paper Runner-up (neurips.cc poster 138976, read 2026-12-13) | **arXiv:2612.15599v1**, 8 Dec 2026, subtitle *Lessons from Audit Studies…*, 762 evaluations, "as much as 81%", R² 0.779 | 6cc2b097129af215 | READ_PARTIAL (main text §§1–7 full; appendix tables listed) | S + C | Fig. 1 (p. 7) histograms + stacked conclusion shares with reproduced-result reference; Table 3 conclusion-shift k/n; Fig. 2 observed vs predicted + SHAP. |
| same, **accepted NeurIPS version** | same | OpenReview sy5IWI4jWC, subtitle *Evidence from 1,134 Counterfactual Resume Screening Studies*; poster-page abstract: 1,134 evaluations, flips "as much as 26%", R² 0.774 | — | METADATA_ONLY (abstract from neurips.cc poster page) | — | PDF behind OpenReview browser challenge. **Not combined with v1 numbers**: the abstract's 26% describes flipped conclusions over 1,134 evaluations, v1's 81% a maximum share of changed conclusions over 762; definitions and samples differ, so they are not treated as conflicting. Requested. |
| code: microsoft/eval-design-space @ 97bc10d42be0432d8112e0a3e34da6c0641955e4 | — | README reflects the 762-evaluation version | — | CODE_INSPECTED | C | `code/scripts/figures/bias_outcome/stacked.py` (blob 260af1e97d94), `histograms.py` (23f01b088433), `utils/plot_references.py` (cb1bdf964783), `figure_data.py` (26f3112aeafa), `render_full_final.py` (8415261bcc98), `analysis/reproduce_figures.py` (e3d3e978a68d). License: Microsoft Research License Terms (no redistribution; §6 no Materials in publications) ⇒ independent implementation of general idioms only; no code copied. |
| Yue et al., arXiv:2504.13837v5 | NeurIPS 2025 Best Paper Runner-up | arXiv v5 | 76139ea0ba0e9155 | READ_PARTIAL (abstract, §1–3, captions) | C | Fig. 1 conceptual + observed; Fig. 2 small multiples. LeapLabTHU/limit-of-RLVR @ 79c348f45433: CODE_NOT_FOUND (no plotting code; no license file). |
| Jiang et al., *Artificial Hivemind*, arXiv:2510.22954v2 | NeurIPS 2025 D&B Best Paper | arXiv v2 | c1ac82916d2f76aa | READ_PARTIAL (captions, §1–3) | C | liweijiang/artificial-hivemind @ ff3b875669db: CODE_NOT_FOUND. |
| Kirk et al., *The PRISM Alignment Dataset*, arXiv:2404.16019v2 | NeurIPS 2024 D&B Best Paper | arXiv v2 (proceedings hash be2e1b68… not separately fetched) | 4e50de11fdd23272 | READ_PARTIAL (captions, §2–4) | C | HannahKirk/prism-alignment @ a9ec821490: `src/viz/plot_config.py` CODE_INSPECTED (central palette/label maps, cmcrameri). Repo has no license ⇒ idioms only. |
| Ball & Hackemann, *Position: … Censor's Toolkit*, PMLR 306 (ball26c) | ICML 2026 Outstanding Position Paper | PMLR PDF | 76f762d43f14f5c8 | READ_PARTIAL (abstract, structure, §5–6) | C | "Alternative Views" section; scoped "Why we do not call for stopping AI alignment". |
| Kim, Lee & Lee, *Position: … Peer Review Crisis*, PMLR 267 (kim25am) | ICML 2025 Outstanding Position Paper | PMLR PDF | 517064cf99897b87 | READ_PARTIAL (abstract, structure) | C | "Alternative Views" section. |

## Format

| item | source | sha256 | notes |
|---|---|---|---|
| NeurIPS 2026 author kit | https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip | 82473931e3ef710fcd3f4a8cd4119b9de32e56825f90f9e5a6d55f2d01b817d9 | `neurips_2026.sty` (2026-01-29), `checklist.tex`, `neurips_2026.tex`. `preprint` option footer: "Preprint." Main text ≤ 9 pages. |

## Integrity note on the target

The VoR introduction cites "constitutional AI [49]"; reference 49 is Montez et al. (2022), *US state policy contexts
and mortality of working-age adults*. arXiv v1 cites Bai et al. (2022) at that point, so this is a numbering error
introduced in conversion, not a substantive claim. Mentioned at most in a footnote.
