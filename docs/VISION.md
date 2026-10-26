# Research direction: a manifold of societal states

## The question

Can a rich representation of a country at a particular time reveal useful similarities between societies, describe their historical trajectories, and improve predictions of governance transitions?

The long-term hypothesis is that social change has discoverable structure in a high-dimensional state space. The first implementation tests representations and prediction, rather than assuming a universal law of history, a smooth low-dimensional manifold, stable attractors, or a deterministic simulator.

The unit of the interface is **one integrated national profile at a time**, with a historical trail. The requested period starts in 1945. The global atlas highlights the United States, China, Russia, India, Japan, South Korea, Brazil, Turkey, Rwanda, Poland, Ukraine, Syria, and Israel. Historical country identities and changing territory require explicit treatment; modern names cannot quietly establish continuity.

The first country-text comparison will focus on **China, Rwanda, Ukraine, and India**. The motivating question concerns pragmatic governance and the performance of political systems facing difficulty. The researcher prioritizes material outcomes, adaptation, policy implementation capacity, trust, and related outcomes. Performance must be operationalized independently of regime type: an institution's position on a democracy measure cannot by itself establish better service delivery, adaptability, legitimacy, or welfare. Precise variables, horizons, and survey comparisons remain research-design choices.

## What counts as a state

The intended profile combines measured institutions and material conditions with much richer observations of values, identity, legitimacy, trust, elite cohesion, political participation, and cultural expression. It should remain expandable as useful constructs are discovered and evaluated.

The text direction is inspired by the author's Columbia media-framing project: a language model scored documents along five named semantic axes, which were aggregated into outlet profiles and visualized using PCA. Here, a large set of named, LLM-scored concepts can form an interpretable semantic representation. Learned document embeddings can complement those named concepts without requiring every useful distinction to be chosen in advance.

Three quantities must remain distinct:

- **Measured features:** observations or estimates attached to a country-period.
- **Latent dimensions:** compressed representations used for modeling or display.
- **Model parameters:** learned weights inside an extraction, embedding, or forecasting model.

A model with millions of parameters does not provide millions of independently measured properties of a society. The first atlas is intentionally a smaller, inspectable foundation; a larger representation earns its place by improving validity, robustness, or held-out prediction.

The confirmed target is **thousands of total features: many named concepts plus large learned embeddings**. A 3,072-dimensional embedding within each source channel can provide that scale alongside the named measurements. Keeping channel representations separate during calibration does not require averaging their meanings or assigning a joint distance before weights have been selected. The software must distinguish configured vector capacity from actual generated, calibrated observations.

## One profile, inspectable sources

The eventual country profile integrates domestic news, official documents, social discourse, and cultural expression such as art and literature. No source category is assumed neutral. Country reports should not become an unexamined arbiter of reality. A news source's agenda is itself potentially informative, but it must not be confused with representative public belief.

The aggregation should prevent prolific sources from overwhelming the result:

1. Preserve publication date, represented period, language, source, country attribution, document identity, and retrieval time.
2. Deduplicate repeated or syndicated content, and cap documents per source-period.
3. Aggregate within sources before combining sources within channels.
4. Combine channels using explicit weights, retaining available-source counts, missing channels, variation, and sensitivity to alternative weights.
5. Show one integrated profile, while allowing users to inspect the evidence and contribution of each channel.

Equal source weights are a transparent starting assumption, not proof of representativeness. Social platforms have participation, moderation, bot, and access biases. Cultural works have genre, audience, circulation, and interpretation biases. Official texts express institutional positions or aspirations, which can differ from practice. Sources can disagree without any one observation being a software error.

**Current calibration decision:** keep news, official, social, and cultural channel results separate. Channel weights are unset and will be chosen by the researcher later. The intended integrated national profile remains the longer-term output; the pilot must not silently impose equal channel weights or present a combined score during calibration.

## A measured path toward the vision

**Stage 1 — real-data observatory.** Build a reproducible institutional baseline from a pinned V-Dem release. Provide PCA and UMAP views, fixed coordinates across time, source coverage, real feature inspection, and high-dimensional neighbors. The 3D scene is a projection; it does not show the entire social state.

**Stage 2 — semantic measurement pilot.** Define a versioned concept rubric. Extract evidence-linked observations from a small, source-balanced corpus. Keep unknown values distinct from zero. Compare repeated calls, prompt versions, models, languages, and human ratings. Evaluate whether scores refer to textual framing, claimed conditions, or population attitudes before aggregating them.

**Stage 3 — integrated representation.** Add validated text concepts and document embeddings, survey attitudes, and material conditions through explicit country-year crosswalks and block weights. Compare institutional-only, text-only, and combined representations on the same covered states. Test sensitivity to source removal and domain weights. Do not let a large embedding block dominate merely because it has more columns.

**Stage 4 — event prediction.** Start with source-defined regime-category changes, then define conflict and protest outcomes independently. Compare current-state models with models using past change, using calendar-time holdouts, matured labels, and simple baselines. Historical revisions mean a single modern dataset supports retrospective reconstruction tests, not exact real-time backtests.

**Stage 5 — stronger scientific claims.** Only after reliable measurement and prediction should the project test dynamical-system assumptions, generalization to unseen societies, causal mechanisms, or intervention claims. Neural ODEs and Lyapunov analysis are optional later tools, not commitments or prerequisites.

## Useful failure results

The project should make these visible rather than explain them away:

- Apparent clusters change substantially under reasonable source or feature choices.
- The 3D view loses important neighbors or global distances.
- Text features primarily encode the source, language, or topic rather than the intended construct.
- A country's apparent movement reflects changing coverage or borders.
- Historical trajectories do not improve prediction over a current-state model.
- A simple regime base rate outperforms a richer model.

Each result narrows what the representation means and what evidence is needed next. A visually compelling atlas is useful for exploration; the research contribution depends on measurement and evaluation that survive these checks.

## Questions still worth deciding together

- What should anchor each abstract scale, and which concepts should remain distributions rather than averages?
- How should sources represent minority views, censorship, diaspora discourse, rural/urban differences, and language communities within one national profile?
- What makes an artistic work informative about a period: its creation, publication, reception, or circulation?
- What historical identity rules should apply to successor states and changing borders?
- How should the model distinguish change in underlying conditions from change in rhetoric about them?
- What evidence would count against the manifold hypothesis or justify a more complex representation?

The source and mathematical details are in [DATA_SOURCES.md](DATA_SOURCES.md) and [METHODOLOGY.md](METHODOLOGY.md).
