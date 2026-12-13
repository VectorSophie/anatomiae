# Annotation pages

Pages are built by `scripts/labeling_ui/build_standalone.py` (annotation) and
`scripts/labeling_ui/build_adjudication_page.py` (adjudication) from the frozen sheets; the build is deterministic.

The four annotation pages that annotators used are not kept in the repository, since all annotation is complete. Running
`uv run python scripts/labeling_ui/build_standalone.py` rebuilds them byte for byte (checked 2026-12-13):

```
8ce1b8c8a4d36a25651237d5436df2706a7e8532aaa7c2bd632d8895a45435dc  annotator_A.html
ce2c760072f07f41c3ffee14e09219fb07733bdc011f79223f588cea2f38d84a  annotator_C.html
a9714f6d132b83405413a16c8f0c013fa03175caf1f15b43f2d3080857a7c09d  selection_gap_qwen_annotator_A.html
4ee72c520b0574829fbac8c7d3d51d5a050d03c1dc00e5ddc1d071935d37ce32  selection_gap_qwen_annotator_C.html
```

`adjudication_qwen_gap.html` stays here until the researcher's adjudication of the Qwen re-estimate is imported.
