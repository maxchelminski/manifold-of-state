# From media framing to country-state representations

The supplied Columbia project provides a concrete predecessor: an explicit set of semantic dimensions is scored from text, aggregated, and explored geometrically. Its five framing dimensions are kinetic focus, humanitarian focus, diplomatic focus, economic focus, and culpability attribution. The useful idea is an inspectable intermediate representation between documents and geometry.

The two supplied article tables contain 3,661 rows across 82 outlets. Collection windows and document counts differ across outlets. The scripts aggregate five scores by outlet, use five K-means clusters, and render a three-dimensional PCA view. These outputs are exploratory; an interpretable cluster is not by itself a validated ideological category.

## A projection audit

Recomputing PCA and nearest neighbors from the supplied 82-outlet aggregate table gives:

| Diagnostic | Result |
| --- | ---: |
| Variance retained in three principal components | 86.19% |
| Mean overlap of each outlet's three nearest neighbors, five dimensions versus three | 56.10% |
| Outlets whose three-neighbor set changes | 65 of 82 |

The original network script computes neighbors from the projected three coordinates, despite describing similarity in the original five-dimensional space. High variance retention does not guarantee that every local relationship survives projection. State Space therefore computes its neighbor lists in the full transformed feature space and reports projection diagnostics separately.

These are calculations on the supplied artifacts, not independent validation of the original scores or clusters. Original source files were inspected without modification. Their article texts and prior scores are not redistributed in this repository.

## What the new project changes

The new representation has an expandable, versioned dictionary of named concepts, with learned embeddings planned as a complementary layer. Scores need explicit endpoint definitions and evidence. Unaddressed concepts become null, not zero. Exact quotation checks establish traceability, while human review must still establish whether the evidence supports the interpretation.

A country-year will eventually combine multiple source channels. Documents are first aggregated within publisher or source group, then across sources within a channel. The four channels stay separate during calibration; combined scores require researcher-selected weights. A publisher cannot dominate simply through its document count. Provenance, missingness, and disagreement remain available even though the intended longer-term output is one integrated profile.

The first calibration subset contains eight deduplicated articles from eight publishers. It uses the original framing vocabulary, not the provisional governance vocabulary. National attribution is `UNASSIGNED`: a war-related article does not automatically measure the society named in its headline. Earlier model outputs are retained separately as reference predictions, never treated as human ground truth or shown to the new scoring model.

The pilot is offline by default. Its 24 request previews have been generated locally; no provider request has been made. Country corpora, multilingual calibration, learned embeddings, and integration into the atlas remain subsequent work. See [TEXT_MEASUREMENTS.md](TEXT_MEASUREMENTS.md).
