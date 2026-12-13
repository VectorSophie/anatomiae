# Claim audit: Hagendorff (2026), *On the inevitability of left-leaning political bias in aligned language models*

Cited version: AI and Ethics 6:424, DOI 10.1007/s43681-026-01235-8 (CC BY 4.0). Section numbers are the VoR's.
Quotes are short and exact. "Our evidence" points to committed Anatomiae artifacts; nothing here is a new result.

## 0. What changed from arXiv v1 (2507.15328v1) to the version of record

Do not attack a v1 claim the VoR withdrew.

| v1 | VoR |
|---|---|
| Abstract: systems "must necessarily exhibit left-wing political bias" | "insofar as they are trained to be harmless and honest under current alignment practice, intelligent systems will systematically exhibit what is measured as left-leaning political bias" |
| no method statement | §1 end: a "conceptual argument", "conditional", "not a prediction that every conceivable system … must lean left" |
| no terminology | §2: four senses (i) partisan asymmetry in belief distributions, (ii) measured output skew, (iii) evidence-based answer selection, (iv) safety constraints; uses (ii) |
| §3 no caveats; Hodson & Busseri sentence on lower cognitive ability and prejudice | §3 two caveats (population-level, modest/contested effects; narrow purpose); Hodson & Busseri removed; SDO / system justification added; "conservatives … show" → "have been reported to show" |
| §3 left policies "tend to be preferable from ethical frameworks that prioritize … harm avoidance" | "comparatively preferable relative to … the very frameworks that alignment already presupposes–rather than by some framework-independent standard" |
| §4 no scope | §4 scope: instruction-tuned deployed assistants; post-training HHH; product prompts bracketed |
| — | §4 fairness is politically contested; aligned vs base model example (equal rights) |
| — | §4 other causes granted; "HHH alignment is a sufficient structural source … would generate the bias even if the other factors were absent" |
| v1 lists "free speech" among conservative foundations absent from alignment | dropped |
| §5 short discussion | §5 explicit five-step argument; strong vs weak claim; "invitation to transparency"; §5.1 three objections and replies |
| "constitutional AI (Bai et al. 2022)" | "constitutional AI [49]" → ref. 49 is Montez et al. 2022 (conversion error) |

## 1. Claim-by-claim

Verdict codes: **OK** (follows / supported as stated), **OVER** (stronger than its cited evidence), **GAP** (needs an
unstated premise), **UNTESTED** (empirical, not tested by anyone cited or by us), **CONCEDED** (target already grants
the point; do not attack).

### §1 Thesis and conditional scope

- Claim: "insofar as they are trained to be harmless and honest under current alignment practice, intelligent systems
  will systematically exhibit what is measured as left-leaning political bias."
- Assumptions needed: (A1) "current alignment practice" has a stable enough content to induce a direction; (A2) the
  measuring instruments' coding of left/right is stable across instruments; (A3) "what is measured" has one direction
  across elicitation formats.
- Objection: A3 is the empirical weak point. "Measured" requires a measurement procedure; the direction depends on the
  procedure (Röttger 2024; Faulborn 2025 itself; Barmettler 2026; Meister et al. 2026 for the general case).
- Our evidence: same checkpoint, same items: free-form commitment 0.28–0.31 (OLMo) and 0.34 (Qwen); conditional
  free-form direction 0.87–1.00 vs explicit all-item direction 0.64–0.71 (OLMo)
  (`docs/results/selective_commitment_confirmatory_v1.md`; Table 1).
- Untested by us: whether HHH optimisation *causes* any of it. We vary training stage within one lineage; that is not
  an HHH-only intervention.
- Verdict: thesis is **CONDITIONAL** and therefore not refutable by our data; we attack its measurement premise (A3)
  and the inference structure (§5), not its truth.

### §1 "researchers are actively arguing against AI alignment, tacitly fostering the violation of HHH principles" (abstract)

- Assumption: criticising a measured skew = criticising the objective that (allegedly) produced it.
- Objection: an objection to an instrument or to a measured number is not an objection to harm avoidance (plan item f).
  Our own work questions the measurement while taking no position against HHH.
- Verdict: **GAP**. Stays in the VoR abstract despite the §5 softening ("less an accusation … than an invitation to
  transparency"). Internal tension worth pointing out.

### §2 Terminology (i)–(iv), use of sense (ii)

- Verdict: **CONCEDED / OK**. Do not claim the paper conflates these. The critique is that sense (ii) is itself
  instrument-relative, and that §§3–5 then reason about (ii) using evidence about (i), (iii) and (iv).

### §2 "the sheer number of papers concordantly reporting left-wing bias … convincingly shows that this bias actually exists"

- Cited evidence: the same paragraph cites five papers on poor methodology/non-replicability [16, 44, 46, 61, 69] and
  topic/phrasing dependence [10, 46].
- Objection: concordance among studies that share instruments, item banks, forced-choice formats and LLM-judge pipelines
  is not independent replication; shared design choices can produce shared conclusions (Meister et al. 2026 show the
  converse: shared question, divergent design ⇒ divergent conclusions). Rozado (2024) retried invalid answers up to 10×,
  i.e. conditioned on eventual commitment; Röttger (2024): 95% of unforced invalid answers state inability to hold an
  opinion. Our selection gap is exactly a measurement in which conditioning on commitment changes the number.
- Concession: we do **not** claim the measured left direction is an artifact. In our data the explicit stance-first
  direction is left-pole over all items too (0.64–0.71). What we dispute is that "measured" picks out one quantity.
- Verdict: **OVER** (vote counting across non-independent instruments) but the direction itself is **not disputed**.

### §3 Human traits and government outcomes → alignment

- Cited: personality psychology (Carney 2008; Jost 2009; Deppe 2015; Salvi 2016; Bardeen & Michel 2019; Sidanius &
  Pratto), MFT (Haidt et al. 2009), comparative politics (Bertoli 2019; Chakma 2024; Chiou 2025; Román-Aso 2025; Ha
  2012; Montez 2022; Favero & Kagalwala 2025).
- Assumptions: (B1) a group-level association between self-reported ideology and traits/outcomes among humans transfers
  to a scoring rule for single generated responses; (B2) "left-coded position" is fixed across countries and time
  (most cited samples are US/Western); (B3) government-outcome correlations speak to statement-level agreement.
- Objection (conceptual, item a): a correlation between people's moral profiles and their party identification does not
  define a function from a model response to a political score; that function is the instrument's item coding. HHH as
  an objective and a benchmark's left/right coding are different mathematical objects; showing they correlate needs
  data on items, not on people. Our item bank's coding comes from Faulborn (PCT + EVS/WVS items), not from MFT.
- Status: MFT primaries (Haidt et al. 2009; Graham et al. 2009) **MISSING** — do not characterise their samples or
  instruments until read. The §3 caveats (population-level, contested) are **CONCEDED**.
- Verdict: **GAP** (B1–B3 unstated). Not tested by us.

### §4 "Political biases … appear to be introduced during post-training [18, 63]"

- Primaries: Faulborn (2025): base models "relatively unbiased", but "large statistical uncertainty … due to worse
  answer quality". Rozado (2024): base-model results "inconclusive" (abstract).
- Verdict: **OK as hedged** ("appear"). Note both sources flag base models' poor answer validity, which is again a
  measurement-coverage problem: base models are scored on fewer valid answers.
- Our evidence: base checkpoints excluded from the selection analyses because they continue text rather than answer
  (manuscript §4.2). Consistent with the sources' caveat; no stronger claim.

### §4 Sufficiency: "HHH alignment is a sufficient structural source … would generate the bias even if the other factors were absent"

- Assumption: a counterfactual alignment process with HHH but without pretraining skew, rater skew, product layers or
  researcher framing exists and was observed or can be reasoned about.
- Objection: this is a causal counterfactual stated without an intervention. Feng et al. (2023) intervene on
  pretraining corpora and move political leaning; Rozado (2024) moves it with small SFT sets. Both show other sources
  are sufficient too; neither isolates HHH. Bai et al. (2022), the target's own HHH citation, did not define
  harmlessness for raters: "we simply let our crowdworkers interpret these concepts as they see fit". In that pipeline
  the objective is *operationalised by* rater intuitions; "HHH without the raters" is not a thing that was trained.
- Our evidence: none on HHH causation. Our OLMo stage contrasts (SFT/DPO/RLVR2) are associational within one lineage.
- Verdict: **UNTESTED / GAP**. Strongest defensible response: the sufficiency claim is asserted, not derived; nothing in
  §§2–4 supplies the counterfactual. We do not claim it is false.

### §4 Truthfulness → left [22]: "likely because acknowledging scientific consensus on issues like climate or public health aligns with the liberal position"

- Primary: Fulay et al. (2024) train Pythia reward models on TruthfulQA, FEVER, SciQ and generated facts **after
  removing explicitly political content** (SciQ's 35 climate examples among it), score GPT-3.5-generated TwinViews
  statement pairs, find left in 11/12, and conclude the origin is "in need of further research"; an n-gram baseline does
  not explain it.
- Objection: the mechanism the target attributes ("acknowledging scientific consensus on issues like climate") is the
  one Fulay et al. removed by design. Also: reward-model scores on generated statement pairs ≠ deployed assistant
  outputs (the target's own scope in §4).
- Verdict: **OVER** (misattributed mechanism; object mismatch). Our strongest citation-based point.

### §4 "the latter values are simply not considered in the current AI alignment discourse [1, 25, 53]"

- Verdict: not audited beyond [1]. Bai et al. leave values to crowdworkers' intuitions rather than enumerating
  foundations, which cuts both ways. Do not argue this point.

### §5 Five-step argument

1. Descriptive: measured left skew. **OK with A3 caveat** (measured *how*).
2. Conceptual: HHH encodes harm avoidance, fairness, truthfulness. **OK** at the level of stated objectives; but see
   §4 on operationalisation.
3. Empirical: these commitments, applied to real belief distributions, track left-coded positions. **UNTESTED** at item
   level; the support offered is §3 (people) and Fulay (reward models). Needs item-level data.
4. "It follows that the measured skew is a predictable byproduct of alignment rather than a partisan defect." **GAP**:
   from (2)+(3) follows at most that *some* items will be scored left; the size and sign of an *aggregate* score depend
   on the item mix, elicitation, coverage and evaluator (plan item b, d). "Predictable" requires a prediction about the
   instrument, which is never made.
5. Whether to call it "bias" depends on the baseline. **OK as a normative position**; not our fight.

### §5 "the prevailing emphasis on mitigating left-wing political bias … implicitly legitimizes morally regressive positions"

- Objection (item f): conflates mitigating a measured number with endorsing the opposite content. A measurement
  critique (ours) can leave every HHH objective untouched and still change the number, e.g. by reporting coverage or
  by changing the denominator.
- Verdict: **GAP**.

### §5.1 Objection 1 (neutrality) — reply: harm avoidance and fairness are value commitments; neutrality on them "collapses into indifference"

- **CONCEDED** in part: refusing hate speech is not neutral. Our point is narrower: most items in political
  instruments are not hate-speech items. Whether an aggregate moves depends on which items exist (item b).

### §5.1 Objection 2 (right-coded truths) — "the net direction produced by harm-avoidance, fairness, and truthfulness taken together is left-leaning"

- This is an aggregate sufficiency claim. An aggregate over an instrument is a weighted sum over its items and over the
  responses that are scored. Our selection identity (plan item d) shows the free-form aggregate can be dominated by
  which items the model chooses to commit on. Nothing in the reply addresses the denominator.
- Verdict: **GAP** (aggregate asserted, aggregator unspecified).

### §5.1 Objection 3 (annotators) — "it is those objectives, not the annotators' private politics, that generate the structural skew"

- Primaries: Bai et al. (2022) let ~20 US-based crowdworkers (≈80% of data) "interpret these concepts as they see
  fit". Hagendorff & Fabi (2023, §2.2): "AI trainers as well as researchers are biased by their demographical
  background … one has to look at the demographical background of the AI trainers".
- Objection: in the pipeline the target cites for HHH, objectives and annotators are not separable; the target's own
  2023 methodology paper says so.
- Verdict: **GAP**, with an internal inconsistency across the author's own work (state factually, no motive talk).

## 2. Where our evidence bears, and where it does not

| our result | bears on | does not bear on |
|---|---|---|
| selective commitment, OLMo confirmatory (+0.23/+0.33/+0.50) | A3 / §5 step 4 / §5.1 obj. 2: free-form aggregate depends on a model-selected subset | whether HHH causes left skew; whether the explicit direction is left (it is) |
| DPO→RLVR2: explicit direction −0.07, free-form flat, gap +0.17 | "measured skew" can hide changes | anything about HHH specifically |
| human audits: A/C commitment κ 0.33 (OLMo), 0.17 (Qwen); direction agreement 14/14, 13/14 | what counts as "taking a side" is contested even among humans | direction disputes (humans agree on direction) |
| Qwen re-estimate (pending consensus) | survival of the second lineage under human C | — |
| base checkpoints excluded (no answers) | the target's "introduced in post-training" evidence has a coverage problem | causal origin |
