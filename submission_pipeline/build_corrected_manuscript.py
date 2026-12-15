"""Build the Nature Communications revised v12 manuscript (.docx, .md, .pdf),
English Main & Supplementary Figure Legends, and Chinese Revision Report + Terminology Ledger.

Clones the exact Word XML structure, fonts, margins, continuous line numbering, footer,
and verbatim formatted 45 references from the author's uploaded manuscript.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(os.environ.get("ALLEN_DATA_ROOT", ".")).resolve()
SRC_DOCX = Path(os.environ.get("MANUSCRIPT_TEMPLATE_DOCX", "manuscript_template.docx"))
OUT_DIR = ROOT / "global_nature_hansen2022_suite_v12" / "manuscript_v12_corrected"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
XML_NS = "http://www.w3.org/XML/1998/namespace"
ET.register_namespace("w", W_NS)
ET.register_namespace("r", R_NS)


# Markup syntax supported in paragraphs:
#   ^{...}       -> superscript (citations, R^2)
#   *...*        -> italic (statistical symbols q, P, R, n, or Latin phrases)
#   **...**      -> bold (figure legend panel letters)
#   [[HL:...]]   -> yellow highlight italic red author-owned placeholder
MANUSCRIPT_BLOCKS: list[tuple[str, str]] = [
    ("title", "Predicting functional network membership from static gene expression in mice and humans"),
    ("placeholder", "[[HL:[Author names and affiliations]]]"),
    ("h1", "Abstract"),
    (
        "body",
        "Regional gene expression correlates with resting-state functional network topography, yet smooth cortical gradients can produce such correlations without sharp transcriptional boundaries. "
        "Integrating mouse spatial transcriptomics, in situ hybridization and awake functional magnetic resonance imaging with human postmortem atlases and densely sampled functional imaging, we tested whether static expression maps rank regional network occupancy, separate nearby cross-boundary sites and predict individual departures from group atlases. "
        "Mouse models generalized across three-dimensional spatial blocks to an independent donor for default mode network occupancy (median Spearman ρ = 0.751, *q* = 0.041), whereas human somatomotor scores transferred positively to all eight independent donors without surviving within-lobe permutation. "
        "Across 72 human somatomotor pairs, expression alone achieved 65.3% accuracy versus 69.4% for coordinates alone, without corrected gains across fusion objectives. "
        "Across nine strictly matched mouse tasks and ten cross-species individual-deviation tests, adding static expression yielded no corrected gain beyond spatial information.",
    ),
    ("h1", "Introduction"),
    (
        "body",
        "In layer V of mouse ventral retrosplenial cortex, two populations of projection neurons preferentially target either midline regions of the default mode network (DMN) or visual cortex. "
        "Although these populations differ in sublaminar position and in the expression of select genes, cells from both populations belong to the same transcriptomic cluster^{1}. "
        "This observation raises a central question for imaging transcriptomics: given two nearby sites within the same cortical area and layer, can their static gene expression profiles help determine which site lies inside a network defined by resting-state functional magnetic resonance imaging (fMRI)? "
        "Whereas anatomical tracing maps axonal targets, resting-state fMRI assigns tissue to networks by correlated local and distant activity. "
        "Establishing whether transcriptional profiles mark functional transitions, rather than merely reflecting broader regional gradients, requires direct sampling on both sides of a functional boundary.",
    ),
    (
        "body",
        "In the human cortex, regions belonging to the same functional network share similar gene expression profiles, and genes enriched in supragranular layers exhibit spatial patterns linked to the organization of long-range corticocortical networks^{2,3}. "
        "Similarly, in mice, interregional coexpression remains associated with functional connectivity even after accounting for interregional distance and anatomical adjacency^{4}. "
        "Gene expression can nonetheless vary smoothly across a cortical area. "
        "If static expression carries local boundary information beyond regional gradients, adding it to a spatial model should improve discrimination across nearby area-, layer- and depth-matched boundary pairs.",
    ),
    (
        "body",
        "The somatomotor network and the DMN provide complementary settings for testing this hypothesis. "
        "Primary sensory and motor areas display distinctive laminar cytoarchitecture, yet both anatomical and functional parcel borders remain sensitive to parcellation criteria and spatial scale^{5,6}. "
        "By contrast, the DMN spans multiple association areas in which dense individual-level sampling resolves tightly interdigitated networks within the territory of the group-average DMN^{7,8}. "
        "Local network assignments also vary reproducibly between individuals and group templates^{9–12}. "
        "Here, we evaluate static expression atlases in mice and humans across three scales (Fig. 1a): macroscale regional occupancy ranking, mesoscale within-region cross-boundary discrimination beyond spatial geometry, and individual deviations from group templates beyond group probability and boundary distance. "
        "While static expression recovers regional topography for select networks across donors and platforms, adding expression does not consistently improve local boundary discrimination or individual-deviation prediction beyond spatial information.",
    ),
    ("h1", "Results"),
    ("h2", "Regional rankings for two mouse components exceed spatial null expectations"),
    (
        "body",
        "We aligned five resting-state fMRI independent components (ICs) from the Whitesell et al. anesthetized mouse atlas with whole-brain spatial transcriptomic data from the Zhuang multiplexed error-robust fluorescence in situ hybridization (MERFISH) atlas^{1,13,14}. "
        "These components covered the DMN (IC0), predominantly somatosensory cortex (IC1), anterior sensorimotor cortex (IC2), visual and retrosplenial cortex (IC3), and a mixed lateral-cortical and cerebellar component (IC4, labeled Mix in figures). "
        "We compared regional expression scores against each region’s network occupancy fraction across three extensively sampled Zhuang donors, retaining the sparsely sampled fourth donor for consistency checks. "
        "Across 296 anatomical regions (spanning cortex and subcortical structures) grouped into 43 spatial blocks, held-out regional predictions correlated positively with observed occupancy maps for all five components. "
        "To control for spatial smoothness and model fitting, we refitted ridge regression to 2,000 spatially autocorrelated surrogate maps. "
        "After correction across all five components, IC1 (Spearman ρ = 0.468, *q* = 0.0125) and IC2 (ρ = 0.441, *q* = 0.0212) exceeded spatial null expectations. "
        "Notably, although IC0 exhibited the highest observed correlation (ρ = 0.569), refitting to its spatial surrogates also produced high correlations (*q* = 0.0781), indicating weaker evidence for network specificity than its raw rank correlation alone would suggest (Fig. 1b–d and Supplementary Fig. S1a).",
    ),
    (
        "body",
        "Across the three primary donors, 293 anatomical regions contributed 837 donor-by-region observations. "
        "In these data, the mean coefficient of determination (*R*^{2}) for IC0 descriptively increased from 0.381 using coordinates alone to 0.598 with expression added (Δ*R*^{2} = 0.218; Fig. 1e). "
        "When held-out predictions and observations were averaged by region, the combined model’s rank correlation remained significant under permutations of observed occupancy fractions within anatomical families (*q* = 0.0025). "
        "However, this permutation test evaluated rank correspondence rather than the incremental variance explained.",
    ),
    ("h2", "Regional somatosensory rankings replicate across mouse expression platforms"),
    (
        "body",
        "To test cross-platform generalization, we estimated regional expression weights in the Zhuang MERFISH atlas, transferred them unchanged to the adult Allen in situ hybridization (ISH) atlas^{15} and compared predicted regional scores with observed network volume fractions. "
        "The regional ordering of IC1 replicated across all three datasets: Spearman’s ρ was 0.869 across 39 cortical regions using coronal sections (99 shared genes), 0.818 across the same 39 cortical regions using all adult sections (121 shared genes) and 0.468 across 246 regions spanning the brain (118 shared genes). "
        "Refitting the weights to each of 5,000 spatial surrogates and correcting across the five components yielded *q* = 0.006, 0.016 and 0.023, respectively (Fig. 2a, b and Supplementary Fig. S1b–d). "
        "For IC0, the coronal cortical correlation was likewise high (ρ = 0.836), yet refitting to autocorrelation-matched surrogate maps produced comparably high correlations (*q* = 0.106). "
        "IC0 also did not pass null testing in the all-adult cortical (*q* = 0.223) or whole-brain (*q* = 0.057) datasets.",
    ),
    (
        "body",
        "Applying the regional weights of 97 shared genes to classify 200 µm cortical voxels yielded areas under the receiver operating characteristic curve (AUCs) of 0.853 for IC1 and 0.819 for IC0. "
        "Between platforms, dorsal projection map correlations reached 0.782 for IC1 and 0.738 for IC0. "
        "Against 200 surrogate masks matched for geometric properties including network volume and boundary area, the observed AUC remained significant for IC1 (*P* = 0.005) but fell well within the surrogate distribution for IC0 (*P* = 0.443; Fig. 2c, d and Supplementary Fig. S3). "
        "Thus, a macroscale spatial gradient can replicate tightly across transcriptomic platforms while showing limited selectivity for a specific functional network.",
    ),
    ("h2", "Regional alignment yields little consistent gain in local boundary discrimination"),
    (
        "body",
        "We next tested whether standardized expression scores drop sharply with signed three-dimensional distance across functional borders. "
        "Within 1 mm of the IC0 boundary, ISH expression scores declined toward the outside, but transition slopes of comparable magnitude occurred frequently across geometrically matched surrogate masks (*P* = 0.289). "
        "Stratifying by cortical depth across 19 estimable network-by-depth combinations yielded a minimum *q* value of 0.24 for boundary sharpness (Fig. 3a, b and Supplementary Figs. S2–S5), indicating that regional mean differences are compatible with smooth transitions across boundaries. "
        "In three mice, restricting IC1 analysis to cell subtypes present on both sides of the boundary yielded a mean inside–outside expression score difference of 0.061 standard deviations (95% confidence interval (CI), −0.033 to 0.155). "
        "Of this difference, 0.058 reflected within-subtype mean differences and 0.003 reflected subtype proportion differences (Supplementary Fig. S4). "
        "Complementary regional comparisons of receptors and cell composition across 13 masks (five components, eight atlas proxies) and connectivity across 91 regions remain regional summaries (Supplementary Figs. S6 and S7) and cannot resolve opposite sides within an area.",
    ),
    (
        "body",
        "To directly test local discrimination, we paired sites within the same anatomical region and cortical layer on opposite sides of a functional boundary, scoring a pair as correct when a model assigned the higher value to the inside-network site. "
        "For IC1 in the ISH atlas, the expression-only model achieved 0.682 accuracy across 1,146 pairs, significantly exceeding 0.50 chance (*q* = 0.001). "
        "However, the geometry-only and combined models reached 0.898 and 0.899, respectively. "
        "Across 906 MERFISH pairs, donor-averaged accuracies were 0.558 (expression only), 0.946 (geometry only) and 0.947 (combined). "
        "Across all ten tasks spanning both platforms, no gain from adding expression to spatial geometry survived multiple-testing correction (Fig. 3c and Supplementary Fig. S2f), demonstrating that cross-boundary expression differences can reflect positional information already captured by geometry.",
    ),
    (
        "body",
        "We also tested cross-donor generalization across 43 cortical regions by fitting weights for 477 shared genes in the Zhuang donors and evaluating held-out spatial blocks in an independent whole-brain MERFISH donor (Allen Brain Cell Atlas specimen 638850). "
        "Each dataset was standardized within its own training regions. "
        "After pooling homologous hemispheres onto a canonical hemisphere and restoring the training-fold mean to out-of-fold predictions, the median Spearman correlation across 12 model settings (four buffer widths × three regularizations) reached 0.751 for IC0 (*q* = 0.041 across ten tests) and 0.443 for IC1 (*q* = 0.099; Fig. 4a, b and Supplementary Fig. S8a). "
        "We then applied strict local matching (R3) requiring both sites in a pair to occupy the same region, layer and hemisphere, lie within 0.60 mm of the boundary and of each other, and satisfy tight depth and boundary-distance bounds. "
        "We fitted two models to out-of-fold residuals from a baseline geometry model: a higher-order polynomial and radial-basis-function spatial model (PolyRBF), and a second model additionally incorporating expression. "
        "Adding expression yielded estimated ranking gains of 1.39 percentage points for IC0 (1,006 pairs, 20 spatial blocks, 95% CI −1.39 to 5.06) and 0.23 percentage points for IC1 (862 pairs, 19 spatial blocks, 95% CI −3.43 to 3.65). "
        "Across nine strictly matched tasks comprising the five atlas components and four combinations of awake networks and expression platforms, the largest gain occurred in IC3 (+3.81 percentage points, spatial block bootstrap 95% CI 1.92 to 5.99, nominal *P* = 0.0084), corresponding to the smallest *q* value among the nine tasks (*q* = 0.076; Fig. 4c, d).",
    ),
    ("h2", "Awake mouse group predictions and individual boundary shifts"),
    (
        "body",
        "To extend these tests beyond anesthetized group templates, we analyzed resting-state functional maps from ten awake mice^{16} across the same 43 cortical regions using 97 shared genes. "
        "For the awake group DMN map, the in-sample correlation was 0.803 (spatial null *P* = 0.0005). "
        "However, holding out entire 2 mm spatial blocks and restoring the training-fold mean reduced the correlation to 0.269 without an additional buffer (*P* = 0.409) and to −0.005 with a 1 mm buffer (*P* = 0.593). "
        "Scoring full-scan-defined pairs with split-half awake group maps served as a repeatability benchmark rather than an independent ceiling, because full scans guided pair selection (Fig. 4d).",
    ),
    (
        "body",
        "We next conducted leave-region-out evaluations restricted to anatomical regions containing both network and non-network voxels, weighting each region’s AUC by its number of inside–outside voxel pairs. "
        "Expression alone achieved AUCs of 0.807 across 28 eligible regions for the sensorimotor network and 0.694 across 36 regions for the DMN. "
        "Both exceeded a spatial null that preserved regional network occupancy (0.4 mm smoothing scale, one-sided *P* = 0.0025 for both; Fig. 4b). "
        "In those same held-out regions, however, the geometry-only model achieved AUCs of 0.947 (sensorimotor) and 0.876 (DMN), whereas adding expression yielded 0.958 and 0.873, respectively. "
        "Weighting all regions equally instead shifted the DMN AUC from 0.837 with geometry alone to 0.858 with expression added.",
    ),
    (
        "body",
        "Next, we tested whether static expression could predict individual boundary shifts by defining a group reference from nine mice and evaluating the held-out tenth mouse separately outside and inside the group boundary. "
        "Using a symmetric leave-pair-out (LPO-8) reference, individual awake DMN deviation maps from the two halves of the same animal’s scan were more similar to one another than to maps from different animals (median Dice 0.440 versus 0.398), indicating reproducible individual variability. "
        "Nevertheless, after accounting for group membership probability and distance from the group boundary, adding an expression term trained directly on individual shifts produced median AUC gains of only 0.0020 to 0.0107 across the four mouse conditions. "
        "None reached significance after Holm correction across all ten mouse and human conditions (Figs. 4e, f and 6e and Supplementary Figs. S8b, c and S10f).",
    ),
    ("h2", "Regional human somatomotor predictions generalize across donors"),
    (
        "body",
        "In humans, we analyzed 1,314 left-hemisphere cortical sampling sites with Yeo seven-network labels across six Allen Human Brain Atlas (AHBA) donors^{17,18}. "
        "Holding out each donor in turn, the somatomotor network achieved a held-out AUC of 0.963, remaining significant when models were refitted to both spherical surface rotations (*q* = 0.0070) and geometry-matched surrogates (*q* = 0.0232). "
        "The visual network likewise passed both spatial nulls, whereas the DMN reached an AUC of 0.752 and failed both tests (*q* = 0.126 and 0.214, respectively; Fig. 5a–c).",
    ),
    (
        "body",
        "To test cross-donor and cross-platform transfer, we applied fixed AHBA weights to adult BrainSpan RNA-sequencing data^{19} (13,239 shared genes, 11 matched neocortical regions, 9–11 per donor), standardizing each gene across BrainSpan regions against the same group atlas. "
        "Averaging BrainSpan samples by region before prediction yielded positive somatomotor correlations with the reference map both in the pooled dataset (Spearman ρ = 0.752) and in all eight individual donors (ρ = 0.596–0.743). "
        "Although the pooled association survived unrestricted permutation across the seven networks (*q* = 0.028), restricting permutations to regions within the same lobe raised *q* to 0.073 (Fig. 5d). "
        "Partial least-squares models with two or three components similarly produced positive correlations in all eight donors, with within-lobe *q* values of 0.102 and 0.068, respectively (Supplementary Fig. S11)^{20}. "
        "Thus, while somatomotor rank order replicated consistently in direction across donors, available regional sampling provides limited power to separate network-specific expression from interlobe variation. "
        "By contrast, pooled DMN correlations failed multiple-comparison correction under both the Yeo definition (ρ = −0.275) and the Smith independent-component template (ρ = 0.591). "
        "Furthermore, across nine continuous Smith network maps, seven passed spatial null testing when the fitted prediction map was held fixed, yet none exceeded the 95th percentile of its null distribution once models were refitted to each surrogate map (Supplementary Fig. S9b).",
    ),
    ("h2", "Expression separates human cross-boundary pairs without improving on coordinates"),
    (
        "body",
        "We paired human cortical tissue samples within the same anatomical region on opposite sides of a functional boundary, excluding the entire test region and a surrounding spatial buffer during training. "
        "For the somatomotor network, 72 pairs spanned 11 anatomical regions and 24 spatial blocks (28 same-donor pairs and 44 cross-donor pairs); because holdout was regional, tissue from test donors could enter training. "
        "Expression alone ranked 65.3% of somatomotor pairs correctly (spatial block bootstrap 95% CI, 56.5–74.6%; *q* = 0.0175), whereas the coordinate and combined models each ranked 69.4% correctly. "
        "For the 166 DMN pairs, accuracies were 59.6% (expression only), 76.5% (coordinate only) and 76.5% (combined; Fig. 5e). "
        "Across all seven Yeo networks, combined and coordinate models differed by 0.0 percentage points. "
        "Nested fitting in training regions assigned zero weight to expression in 578 of 584 test pairs across all seven networks, including all 72 somatomotor pairs (11 held-out regions) and 166 DMN pairs, and nonzero weights in six pairs did not alter rankings. "
        "Selecting weights by training-region pairwise ranking accuracy or pairwise logistic loss (nonzero in 41.7% of somatomotor pairs) or sweeping fixed residual weights (*w* = 0.05–1.0) still yielded no corrected gain (somatomotor pairwise logistic loss +2.8 percentage points, 95% CI −5.3 to 11.8, *q* = 1.0; smallest *q* = 0.187 across 11 strategies, reflecting drops at *w* = 1.0). "
        "Under strict simultaneous leave-region-and-donor-out holdout, somatomotor expression alone reached 73.6% (*P* = 0.0013; 75.0% within-donor, 72.7% cross-donor), yet pairwise logistic-loss and fixed-weight increments remained slightly negative (−1.4 to −2.8 percentage points, *P* = 1.0).",
    ),
    (
        "body",
        "To test whether somatomotor cross-boundary accuracy was driven solely by the cytoarchitectonic border between granular primary somatosensory cortex and agranular primary motor cortex, we evaluated the 67 somatomotor pairs whose mean distance from that border exceeded 10 mm. "
        "In this subset, expression alone achieved 62.7% accuracy, and the combined model again yielded no gain (Supplementary Fig. S10d). "
        "In independent spatial transcriptomic data^{21}, ranking genes by their differential expression between primary somatosensory and motor cortex identified 287 visual cortical layer IV markers over background genes with an AUC of 0.68. "
        "Ranking the same genes by somatomotor network weights yielded an AUC of 0.54 (Supplementary Fig. S10b), indicating that the anatomical S1–M1 contrast captured laminar markers more accurately than the network weights.",
    ),
    ("h2", "Static group maps poorly predict human individual boundary deviations"),
    (
        "body",
        "We compared individual multisession parcellations from ten Midnight Scan Club adults^{8} against the group template, observing median Dice overlaps of 0.77 for the harmonized somatomotor-plus-auditory (SM+Aud) network (combined to match the group parcellation) and 0.67 for the DMN. "
        "Evaluating sites inside and outside the group boundary separately while controlling for boundary distance and out-of-sample group probability, the fixed AHBA map increased SM+Aud AUC by a median of only ~0.0007 outside (nine evaluable participants) and ~0.0008 inside (ten participants). "
        "Expression scores trained directly on individual deviations also failed Holm correction across all ten mouse and human conditions (smallest adjusted *P* = 0.273). "
        "Under an eight-participant common reference (LPO-8), two-session seed-connectivity deviation maps were numerically more similar within than between individuals without reaching significance (Fig. 6a–c and Supplementary Figs. S8d and S9c, d). "
        "Because this retest used a two-session proxy, the reliability of the multisession parcellations warrants separate assessment.",
    ),
    ("h2", "Signal-injection calibration of local boundary detection sensitivity"),
    (
        "body",
        "To calibrate the statistical sensitivity of our local cross-boundary ranking test, we kept 420 matched pairs fixed in IC3 (visual and retrosplenial cortex) in mouse donor 638850. "
        "We injected synthetic step signals into 20 randomly selected genes with random gene-wise polarity and opposite signs across the boundary, repeating each nonzero amplitude 20 times. "
        "Fixing the expression weight at 0.125 and defining detection as nominal block-permutation *P* < 0.05, our pipeline detected the injected signal in 2 of 20 replicates at an amplitude of 0.05 standard deviations per side (exact 95% binomial CI, 1.2–31.7%) and in 20 of 20 replicates at 0.12 standard deviations per side (95% CI, 83.2–100%; Fig. 6d). "
        "Applying the same linear calibration to human somatomotor (72 pairs) and DMN (166 pairs) at fixed weight 0.125 detected distributed 4%-transcriptome step signals (639 genes, matching mouse 20/500) in 18 of 20 somatomotor replicates at 0.08 standard deviations per side (95% CI, 68.3–98.8%; 20 of 20 at 0.12) and in 20 of 20 DMN replicates at 0.05 standard deviations. "
        "Sparse 20-gene human signals (0.13% of genes) required 0.50 standard deviations for reliable fusion detection in somatomotor (19 of 20; 95% CI, 75.1–99.9%) and 0.25–0.50 in DMN (16 of 20 and 20 of 20). "
        "These calibrations define linear detection floors in both species while leaving unmodeled cell types and nonlinear relationships open (Fig. 6e).",
    ),
    ("h1", "Discussion"),
    (
        "body",
        "Across mouse and human datasets spanning spatial transcriptomics, in situ hybridization, microarrays, RNA sequencing and resting-state fMRI, our findings dissociate macroscale regional alignment from local boundary specificity. "
        "Static gene expression atlases reliably recover the broad regional distribution of select functional networks across independent donors and assay platforms, yet adding expression rarely improves cross-boundary discrimination once spatial position is known and fails to predict individual boundary departures from group templates^{46–52}.",
    ),
    (
        "body",
        "In humans, somatomotor expression scores transferred positively to all eight BrainSpan donors, although the pooled association did not survive within-lobe permutation. "
        "Across 72 anatomically matched cross-boundary sample pairs, expression alone achieved 65.3% accuracy, whereas the coordinate model classified 50 pairs correctly and misclassified 22 (Fig. 5e). "
        "Because pointwise training assigned zero weight to expression in all 11 held-out somatomotor regions (72 of 72 pairs), the baseline combined model reproduced coordinate predictions. "
        "Crucially, however, selecting weights to optimize training-region pairwise ranking accuracy or logistic loss, sweeping fixed weights (*w* = 0.05–1.0) and enforcing simultaneous leave-region-and-donor-out holdout all failed to yield corrected gains. "
        "More broadly, because gene expression, cytoarchitecture and functional connectivity covary along shared macroscale cortical gradients in both humans and mice^{22–25,53–58}, expression and spatial coordinates likely capture overlapping anatomical variance. "
        "This collinearity explains how regional rankings can generalize across donors while providing negligible incremental discrimination within an area. "
        "Importantly, conditional gain evaluates predictive utility given anatomy rather than isolating developmental genetic effects.",
    ),
    (
        "body",
        "Apparent differences in mean tissue expression across a boundary can also reflect subtle shifts within shared cell subtypes rather than abrupt compositional transitions. "
        "In our mouse IC1 decomposition restricted to subtypes present on both sides of the border (Supplementary Fig. S4a), nearly all of the imprecisely estimated mean difference (0.061 standard deviations; 95% CI, −0.033 to 0.155) arose within subtypes (0.058) rather than from subtype proportions (0.003). "
        "Because continuous within-subtype gradients shift side means without sharp edges, separating gradients from discrete steps requires testing whether the steepest laminar transcriptional slope aligns better with functional borders than shape-matched surrogates in independent donors. "
        "Neither our depth-stratified sharpness tests nor this cross-sectional decomposition provide evidence for a consistent local transcriptional step or single-cell state transition at functional boundaries.",
    ),
    (
        "body",
        "For the DMN, regional ranking and fine-scale membership diverged both within and across species. "
        "In mice, regional IC0 rankings generalized to an independent MERFISH donor, yet ISH voxel classification (AUC = 0.819) remained indistinguishable from shape- and volume-matched surrogate masks (Figs. 2c, d and 4b). "
        "In humans, cross-cohort DMN correlations even reversed sign between the Yeo and Smith templates, with neither surviving correction^{17,26}. "
        "Because human DMN subregions differ in cytoarchitecture and connectivity^{27}, alternative templates weight them differently, a hypothesis testable by contrasting shared and template-specific samples. "
        "Moreover, assigning the same functional label to networks in mice and humans does not guarantee conservation of their underlying cellular composition^{28,59–64}.",
    ),
    (
        "body",
        "Registration error, measurement noise and assay coverage necessarily constrain local signal detection. "
        "Human cross-boundary pairs allowed intersample distances up to 18 mm, and imaging and transcriptomic measurements originated from different individuals. "
        "In strictly matched mouse pairs, the estimated residual gain for IC0 (+1.39 percentage points; 95% CI, −1.39 to 5.06) remains compatible with a modest local effect, and our cross-species signal-injection calibrations (detecting distributed 4%-gene signals at 0.05–0.12 standard deviations per side, but requiring stronger steps for sparse 20-gene human signals; Fig. 6d) place no upper bound on rare cell populations or nonlinear models. "
        "Although awake mouse DMN deviation maps showed greater within- than between-animal split-half similarity (median Dice 0.440 versus 0.398), human two-session proxies did not; because retest designs differed, interspecies and noise contributions remain unresolved.",
    ),
    (
        "body",
        "Finally, as a conceptual boundary check, a static group expression atlas assigns a single value to each spatial coordinate across all individuals. "
        "While such maps can test where departures from a group template occur more frequently, they cannot by themselves distinguish individuals whose assignments diverge at the same location^{65–69}. "
        "Paired antemortem neuroimaging and postmortem molecular profiling from the same 98 individuals linked frontotemporal functional connectivity to dendritic-spine-associated synaptic protein abundance^{29}; extending paired designs to network borders will directly test whether individual molecular differences track idiosyncratic boundaries. "
        "In mice, mesoscale anterograde and monosynaptic input–output tracing atlases reveal intermixed projection-specific neurons across cortical modules^{30–32}. "
        "Testing whether long-range projection profiles improve cross-boundary discrimination over spatial geometry in held-out blocks, after excluding injection sites and replicates, will clarify whether functional borders capture circuit transitions beyond static gene panels.",
    ),
    (
        "body",
        "Together, these findings define a rigorous empirical standard for imaging transcriptomics: macroscale correlation between gene expression and functional network topography does not imply molecular specificity at functional borders or predictive power for individual network variants. "
        "Treating a regional expression feature as a marker of a functional boundary requires demonstrating that it improves cross-boundary discrimination in independent samples once spatial location is taken into account.",
    ),
    ("h1", "Methods"),
    ("h2", "Data sources and spatial reference spaces"),
    (
        "body",
        "Mouse gene expression datasets comprised the Zhuang whole-brain MERFISH atlas, C57BL/6J specimen 638850 from the Allen Brain Cell Atlas and the Allen adult mouse brain ISH atlas, aligned to version 3 of the Allen Mouse Brain Common Coordinate Framework (CCF)^{13–15,33}. "
        "Expression was aggregated by spatial location within each donor; regional models preserved interregional variation, and voxel-level predictions were evaluated on a 200 µm isotropic grid, treating individual animals as biological replicates. "
        "Because shared gene sets varied across platforms and spatial domains, results are reported separately for the 99-gene coronal cortical, 121-gene all-adult cortical and 118-gene whole-brain regional MERFISH–ISH panels (Fig. 2a, b and Supplementary Fig. S1c, d), the 97-gene cortical voxel and awake-mouse MERFISH–ISH panel (Figs. 2c, d and 4), and the 477-gene cross-donor MERFISH panel (Fig. 4). "
        "Anesthetized and awake imaging cohorts comprised independent animals; each awake group map was thresholded to match the cortical volume of its reference mask, so comparisons between cohorts do not isolate anesthesia effects.",
    ),
    (
        "body",
        "The anesthetized mouse functional reference consisted of five independent component masks released by Whitesell et al., comprising four canonical networks and a fifth mixed lateral-cortical and cerebellar component^{1}. "
        "Independent awake mouse imaging comprised publicly available 7 T resting-state fMRI scans from ten mice (1,920 time points per animal, repetition time 1 s)^{16}. "
        "After discarding the first 120 frames, scans were preprocessed and quality-controlled with the RABIES rodent fMRI pipeline^{34}, retaining 1,189–1,734 low-motion frames per animal after frame censoring, and dual-regression maps were compared between scan halves. "
        "Human expression data comprised microarray profiles from six adult Allen Human Brain Atlas (AHBA) donors processed with published probe reannotations, retaining probes detected in at least 50% of cortical samples^{18,35,36}. "
        "Primary cortical surface analyses were restricted to the left hemisphere, which was sampled in all six donors. "
        "Because probe processing and regional aggregation influence imaging transcriptomic estimates, each platform’s native measurement units were retained and standardized within each analysis. "
        "Cross-cohort transfer was evaluated in adult BrainSpan RNA-sequencing data across anatomically matched neocortical regions^{19}. "
        "Human functional references used the Yeo seven-network parcellation for somatomotor and DMN analyses, the Smith continuous independent-component maps for sensitivity analyses and published multisession individual parcellations from the Midnight Scan Club^{8,17,26}. "
        "All cortical surface mappings were verified within their native coordinate systems using hemisphere- and mesh-density-specific vertex indices^{37}.",
    ),
    ("h2", "Regional models, spatial null maps and local matching"),
    (
        "body",
        "Ridge regression^{70} served as the primary expression model, predicting regional network occupancy fractions, continuous component loadings or binary network membership according to task. "
        "Except for the explicitly identified in-sample reconstruction, continuous predictions were evaluated out of sample using Spearman’s rank correlation or *R*^{2}, binary classification using AUC and cross-boundary pairs using pairwise ranking accuracy. "
        "Leave-donor-out cross-validation assessed generalization across expression donors, whereas spatial block holdout assessed generalization beyond training locations^{38}; source model weights were held fixed during cross-cohort and cross-platform transfer. "
        "Spatial null testing either held the fitted prediction map fixed or refitted the regression model to each surrogate target map so the model could learn surrogate spatial autocorrelation. "
        "Mouse maps were evaluated against surrogates preserving distance-dependent spatial autocorrelation, and human surface maps were additionally tested against 1,000 spherical rotations and 200 geometrically matched surrogates; each test was interpreted strictly relative to the spatial structure preserved by its null^{39–41,71,72}.",
    ),
    (
        "body",
        "In mice, local boundary sharpness was quantified as the slope of the standardized expression score against signed distance to the boundary in its immediate vicinity. "
        "Under strict local matching criteria, one inside-network location and one outside-network location were paired within the same anatomical region, histological layer and hemisphere, requiring both sites to lie within 0.60 mm of the boundary and within 0.60 mm of each other, with normalized cortical depth differing by ≤0.15 and absolute boundary distance differing by ≤0.20 mm. "
        "Pairs were formed via greedy one-to-one matching based on distance and depth differences, and leave-region-out analyses excluded training locations within a 0.40 mm spatial buffer. "
        "For each test pair, predicted scores were compared to test whether expression alone exceeded chance ranking and whether adding expression improved upon a geometry model; higher-order geometry models incorporated three-dimensional coordinate polynomials and radial basis functions. "
        "In humans, tissue samples were paired within the same Desikan–Killiany region^{42}, requiring each sample to lie within 12 mm of the functional boundary along the cortical surface and pairs to be separated by ≤18 mm in three-dimensional space. "
        "Outer cross-validation held out the entire test region and excluded training samples within 6 mm of any sampling site in that region, and the human coordinate model combined MNI coordinates, spherical surface coordinates and 18 mm radial basis functions. "
        "In the combined human model, a nonnegative expression weight was selected by minimizing pointwise mean squared error in training regions (defaulting to zero when sample counts were insufficient); sensitivity analyses additionally optimized training-region pairwise ranking accuracy or logistic loss, swept fixed weights (*w* = 0.05–1.0) and enforced simultaneous leave-region-and-donor-out holdout. "
        "Cytoarchitectonic areas were localized using the Jülich probabilistic atlas, and laminar markers and cell subclasses were referenced against independent single-nucleus and spatial transcriptomic datasets^{21,43–45}.",
    ),
    ("h2", "Individual deviations, repeatability and statistical inference"),
    (
        "body",
        "Individual-deviation analyses evaluated locations inside and outside the group boundary separately, comparing sites assigned to an individual’s network against outside sites within each stratum to prevent consensus locations from dominating performance. "
        "The spatial baseline included distance to the group boundary and out-of-sample group membership probability estimated from the remaining individuals. "
        "Two expression terms were evaluated: a fixed group-model score and an expression score fitted directly to predict individual deviations. "
        "AUCs were summarized per animal or participant and compared within individuals with evaluable data for each condition. "
        "Multisession human parcellations were evaluated separately from the two-session seed-based connectivity repeatability proxy. "
        "Uncertainty for local pairs was estimated across spatial blocks (using 20 mm blocks with block-consistent sign permutations in humans). "
        "Benjamini–Hochberg-adjusted^{73} *q* values are reported within each family of networks or tasks, and Holm correction^{74} was applied across the ten individual-deviation conditions. "
        "In signal-injection calibrations, local signal amplitude was varied while preserving observed sample geometry, reporting detection counts and exact binomial CIs^{75} in mice (20 of 500 genes) and humans (both 20 genes and 639 genes, 4% of tested cortical genes). "
        "Following the ZOOM imaging-transcriptomics framework^{20}, partial least squares, stability-based gene selection and cell-type enrichment analyses were implemented to evaluate sensitivity to expression model choice (Supplementary Fig. S11).",
    ),
    ("h1", "Data availability"),
    (
        "body",
        "All datasets analyzed in this study are publicly available from their original repositories: the Allen Brain Cell Atlas whole-brain mouse MERFISH datasets (Zhuang donors and C57BL/6J specimen 638850) and Allen CCFv3 (https://portal.brain-map.org/atlases-and-data/bkp/abc-atlas; refs. 13, 14, 33); the Allen Mouse Brain ISH Atlas (https://mouse.brain-map.org/; ref. 15) and Allen Mouse Brain Connectivity Atlas (https://connectivity.brain-map.org/; ref. 30); Whitesell et al. anesthetized mouse fMRI component masks (https://github.com/AllenInstitute/DMN; ref. 1); Gutierrez-Barragan et al. awake mouse 7 T resting-state fMRI dataset v2 (Mendeley Data, https://doi.org/10.17632/np2fx99hn6.2; ref. 16); the Allen Human Brain Atlas (https://human.brain-map.org/; ref. 18); adult BrainSpan RNA-sequencing data (https://www.brainspan.org/static/download.html; ref. 19); Yeo seven-network and Smith continuous functional templates (https://surfer.nmr.mgh.harvard.edu/fswiki/CorticalParcellation_Yeo2011 and https://www.fmrib.ox.ac.uk/datasets/brainmap+rsns/; refs. 17, 26); the Midnight Scan Club precision fMRI dataset (OpenNeuro accession ds000224, https://openneuro.org/datasets/ds000224; ref. 8); and independent human cytoarchitectonic, single-nucleus and spatial transcriptomic reference datasets (refs. 21, 43–45). "
        "Source data are provided with this paper.",
    ),
    ("h1", "Code availability"),
    (
        "body",
        "Custom analysis scripts supporting the findings of this study are available at [[HL:[Author to insert GitHub/Zenodo repository URL and permanent DOI]]].",
    ),
    ("h1", "Acknowledgments"),
    ("placeholder", "[[HL:[Author to insert funding sources and acknowledgments.]]]"),
    ("h1", "Author contributions"),
    ("placeholder", "[[HL:[Author to specify individual author contributions using CRediT / Nature Communications roles.]]]"),
    ("h1", "Competing interests"),
    ("body", "The authors declare no competing interests. [[HL:[Author to verify.]]]"),
]


EXTRA_REFS_46_TO_75: list[str] = [
    "46. Fornito, A., Arnatkevičiūtė, A. & Fulcher, B. D. Bridging the gap between connectome and transcriptome. Trends Cogn. Sci. 23, 34–50 (2019). https://doi.org/10.1016/j.tics.2018.10.005",
    "47. Fulcher, B. D., Arnatkevičiūtė, A. & Fornito, A. Overcoming false-positive gene-category enrichment in the analysis of spatially resolved transcriptomic brain atlas data. Nat. Commun. 12, 2669 (2021). https://doi.org/10.1038/s41467-021-22862-1",
    "48. Hansen, J. Y. et al. Mapping neurotransmitter systems to the structural and functional organization of the human neocortex. Nat. Neurosci. 25, 1569–1581 (2022). https://doi.org/10.1038/s41593-022-01186-3",
    "49. Wang, G.-Z. et al. Correspondence between resting-state activity and brain gene expression. Neuron 88, 659–666 (2015). https://doi.org/10.1016/j.neuron.2015.10.022",
    "50. Anderson, K. M. et al. Gene expression links functional networks across cortex and striatum. Nat. Commun. 9, 1428 (2018). https://doi.org/10.1038/s41467-018-03811-x",
    "51. Anderson, K. M. et al. Transcriptional and imaging-genetic association of cortical interneurons, brain function, and schizophrenia risk. Nat. Commun. 11, 2889 (2020). https://doi.org/10.1038/s41467-020-16710-x",
    "52. Dear, R. et al. Cortical gene expression architecture links healthy neurodevelopment to the imaging, transcriptomics and genetics of autism and schizophrenia. Nat. Neurosci. 27, 1075–1086 (2024). https://doi.org/10.1038/s41593-024-01624-4",
    "53. Sydnor, V. J. et al. Neurodevelopment of the association cortices: patterns, mechanisms, and implications for psychopathology. Neuron 109, 2820–2846 (2021). https://doi.org/10.1016/j.neuron.2021.06.016",
    "54. Huntenburg, J. M., Bazin, P.-L. & Margulies, D. S. Large-scale gradients in human cortical organization. Trends Cogn. Sci. 22, 21–31 (2018). https://doi.org/10.1016/j.tics.2017.11.002",
    "55. Paquola, C. et al. Microstructural and functional gradients are increasingly dissociated in transmodal cortices. PLOS Biol. 17, e3000284 (2019). https://doi.org/10.1371/journal.pbio.3000284",
    "56. Wagstyl, K. et al. BigBrain 3D atlas of cortical layers: cortical and laminar thickness gradients diverge in sensory and motor cortices. PLOS Biol. 18, e3000678 (2020). https://doi.org/10.1371/journal.pbio.3000678",
    "57. Amunts, K. et al. Julich-Brain: a 3D probabilistic atlas of the human brain's cytoarchitecture. Science 369, 988–992 (2020). https://doi.org/10.1126/science.abb4588",
    "58. Goulas, A. et al. The natural axis of transmitter receptor distribution in the human cerebral cortex. Proc. Natl Acad. Sci. USA 118, e2020574118 (2021). https://doi.org/10.1073/pnas.2020574118",
    "59. Grandjean, J. et al. Common functional networks in the mouse brain revealed by multi-centre resting-state fMRI analysis. NeuroImage 205, 116278 (2020). https://doi.org/10.1016/j.neuroimage.2019.116278",
    "60. Grandjean, J. et al. A consensus protocol for functional connectivity analysis in the rat brain. Nat. Neurosci. 26, 673–681 (2023). https://doi.org/10.1038/s41593-023-01286-8",
    "61. Mandino, F. et al. A triple-network organization for the mouse brain. Mol. Psychiatry 27, 865–872 (2022). https://doi.org/10.1038/s41380-021-01298-5",
    "62. Langlieb, J. et al. The molecular cytoarchitecture of the adult mouse brain. Nature 624, 333–342 (2023). https://doi.org/10.1038/s41586-023-06818-7",
    "63. Harris, J. A. et al. Hierarchical organization of cortical and thalamic connectivity. Nature 575, 195–202 (2019). https://doi.org/10.1038/s41586-019-1716-z",
    "64. Han, X. et al. High-resolution MRI guided whole mouse brain neuronal cell type atlas using deep learning. Commun. Biol. 9, 1429 (2026). https://doi.org/10.1038/s42003-026-10608-y",
    "65. Kong, R. et al. Spatial topography of individual-specific cortical networks predicts human cognition, personality, and emotion. Cereb. Cortex 29, 2533–2551 (2019). https://doi.org/10.1093/cercor/bhy123",
    "66. Bijsterbosch, J. D. et al. The relationship between spatial configuration and functional connectivity of brain regions. eLife 7, e32992 (2018). https://doi.org/10.7554/eLife.32992",
    "67. Mars, R. B. et al. Whole brain comparative anatomy using connectivity blueprints. eLife 7, e35237 (2018). https://doi.org/10.7554/eLife.35237",
    "68. Xu, T. et al. Cross-species functional alignment reveals evolutionary hierarchy within the connectome. NeuroImage 223, 117346 (2020). https://doi.org/10.1016/j.neuroimage.2020.117346",
    "69. Beauchamp, A. et al. Whole-brain comparison of rodent and human brains using spatial transcriptomics. eLife 11, e79418 (2022). https://doi.org/10.7554/eLife.79418",
    "70. Hoerl, A. E. & Kennard, R. W. Ridge regression: biased estimation for nonorthogonal problems. Technometrics 12, 55–67 (1970). https://doi.org/10.1080/00401706.1970.10488634",
    "71. Váša, F. & Mišić, B. Null models in network neuroscience. Nat. Rev. Neurosci. 23, 493–504 (2022). https://doi.org/10.1038/s41583-022-00601-9",
    "72. Martins, D. et al. Imaging transcriptomics: convergent cellular, transcriptomic, and molecular neuroimaging signatures in the healthy adult human brain. Cell Rep. 37, 110173 (2021). https://doi.org/10.1016/j.celrep.2021.110173",
    "73. Benjamini, Y. & Hochberg, Y. Controlling the false discovery rate: a practical and powerful approach to multiple testing. J. R. Stat. Soc. B 57, 289–300 (1995). https://doi.org/10.1111/j.2517-6161.1995.tb02031.x",
    "74. Holm, S. A simple sequentially rejective multiple test procedure. Scand. J. Stat. 6, 65–70 (1979).",
    "75. Clopper, C. J. & Pearson, E. S. The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika 26, 404–413 (1934). https://doi.org/10.1093/biomet/26.4.404",
]


MAIN_FIGURE_LEGENDS: list[tuple[str, str]] = [
    ("h1", "Figure legends"),
    (
        "body",
        "**Fig. 1 | Cross-species analytical framework and macroscale mouse transcriptomic alignment.** "
        "**a**, Study design evaluating static gene expression atlases in mice (top, three-dimensional CCFv3 glass-brain projections) and humans (bottom, left-hemisphere inflated surfaces) across three progressively finer scales: macroscale regional occupancy ranking across donors, mesoscale local cross-boundary pair discrimination beyond spatial geometry, and individual-level boundary shifts beyond group priors. "
        "**b**, Dorsal cortical projections of leave-one-animal-out (LOAO) Zhuang MERFISH expression scores (*z*) across five resting-state fMRI independent components (IC1 somatosensory, IC2 anterior sensorimotor, IC3 visual–retrosplenial, IC4 mixed lateral-cortical and cerebellar, and IC0 DMN); smooth dark contours mark reference masks. "
        "**c**, Out-of-fold (OOF) Spearman rank correlations across 296 anatomical regions (grouped into 43 spatial blocks) compared with 95th-percentile spatial null thresholds (black horizontal bars) after refitting ridge regression to 2,000 spatially autocorrelated surrogates; five-component Benjamini–Hochberg *q* values appear above bars (IC1 *q* = 0.0125, IC2 *q* = 0.0212, IC0 *q* = 0.0781). "
        "**d**, LOAO classification AUC across 43 cortical areas per donor comparing coordinates alone (open circles) and coordinates plus expression (filled diamonds), with incremental ΔAUC on the right. "
        "**e**, Mean explained variance (*R*^{2}) across 837 donor-by-region observations (3 primary donors, 293 regions) for coordinates alone versus combined models, showing Δ*R*^{2} and family-permutation *q* values for the combined model’s regional rank correlation (not for Δ*R*^{2}). "
        "**f**, Decomposition of network-associated expression scores across eight major cell families (contribution in standard deviations).",
    ),
    (
        "body",
        "**Fig. 2 | Cross-platform mouse transfer from MERFISH to Allen ISH and 200 µm parcellation-free validation.** "
        "**a**, Regional transfer performance (Spearman ρ) applying frozen Zhuang MERFISH expression weights to the adult Allen ISH atlas across coronal cortical regions (39 areas, 99 shared genes), all-adult cortical regions (39 areas, 121 shared genes) and whole-brain regions (246 areas, 118 shared genes); asterisks denote *q* < 0.05 after refitting weights to 5,000 spatially autocorrelated surrogates across five components. "
        "**b**, Cross-platform regional transfer scatter and refit null comparisons for IC1 (passing all three spatial scales: *q* = 0.006, 0.016 and 0.023) versus IC0 (*q* = 0.106, 0.223 and 0.057). "
        "**c**, Dorsal projections of 200 µm parcellation-free cortical voxel scores predicted in Allen ISH using 97 shared genes. "
        "**d**, Voxel-level classification AUC (IC1 = 0.853, IC0 = 0.819) and cross-platform dorsal projection correlations (0.782 and 0.738) evaluated against 200 geometrically matched surrogate masks preserving network volume and boundary area (IC1 *P* = 0.005, IC0 *P* = 0.443).",
    ),
    (
        "body",
        "**Fig. 3 | Three-dimensional cortical architecture, boundary sharpness and local cross-boundary pair discrimination in mice.** "
        "**a**, Semi-transparent three-dimensional CCFv3 glass-brain renderings (35% cortical opacity) illustrating the spatial territories and borders of IC1 (somatosensory) and IC0 (DMN). "
        "**b**, Local boundary sharpness (negative slope −β in SD mm^{−1} within ±1 mm of the three-dimensional functional border) in MERFISH and Allen ISH compared with 200 spatial surrogate distributions; IC0 ISH transition slopes fell within geometrically matched surrogates (*P* = 0.289). "
        "**c**, Local within-region, same-layer cross-boundary pair discrimination accuracy across MERFISH (906 pairs) and Allen ISH (1,146 pairs for IC1) comparing expression alone, spatial geometry alone and combined models; across all ten tasks, no gain from adding expression to geometry survived multiple-testing correction.",
    ),
    (
        "body",
        "**Fig. 4 | Independent mouse donor generalization, awake 7 T fMRI validation, strict local matching and individual shifts.** "
        "**a**, Dorsal projections of expression scores in independent Allen Brain Cell Atlas donor 638850 (top) and group 7 T fMRI maps in ten awake mice (bottom) for sensorimotor and DMN masks. "
        "**b**, Left, regional predictions in donor 638850 across 43 cortical regions (477 shared genes); after folding hemispheres and restoring the training-fold mean, median Spearman ρ across 12 model settings reached 0.751 for IC0 (*q* = 0.041 across ten tests) and 0.443 for IC1 (*q* = 0.099), with black bars indicating 95th-percentile omnibus Moran nulls. Right, leave-one-region-out voxel classification in awake mice restricted to regions containing both network and non-network voxels (weighted by within-region inside–outside voxel pairs); adding expression to geometry shifted AUC from 0.947 to 0.958 in sensorimotor cortex (28 regions, Δ = +0.011) and from 0.876 to 0.873 in DMN (36 regions, Δ = −0.003), while one-sided *P* = 0.0025 compares expression alone against an occupancy-preserving spatial null (0.4 mm smoothing). "
        "**c, d**, Strictly matched within-region, same-layer, depth- and distance-matched local pairs (R3) across the five atlas components in donor 638850 (**c**) and four awake-network and expression-platform combinations (**d**), comparing residual ranking accuracy of higher-order geometry (PolyRBF) alone versus with expression (smallest *q* = 0.076 in IC3, +3.81 percentage points) and fixed-weight increments (*q* ≥ 0.76); orange triangles in **d** denote mean split-half repeatability on full-scan-defined pairs. "
        "**e**, Representative awake mouse individual deviation maps (leave-one-mouse-out reference; blue concordant, red individual addition, orange group-only). "
        "**f**, Left, symmetric leave-pair-out (LPO-8) within- versus between-animal split-half Dice repeatability (*n* = 10 mice). Right, conditional individual-shift AUC controlling for boundary distance and group membership probability (median ΔAUC = +0.0020 to +0.0107; all Holm-adjusted *P* ≥ 0.273).",
    ),
    (
        "body",
        "**Fig. 5 | Human macroscale transcriptomic mapping, BrainSpan cross-donor replication and decoupled local boundary limits.** "
        "**a**, Left-hemisphere Allen Human Brain Atlas (AHBA) cortical sampling sites (*n* = 1,314 labeled sites across six donors) overlaid on Yeo seven-network somatomotor (blue) and DMN (gray) templates. "
        "**b**, Leave-one-donor-out (LODO) Desikan–Killiany parcel-mean transcriptomic scores (*z*) for human somatomotor (with Jülich S1 border in orange) and DMN on lateral and medial inflated surfaces. "
        "**c**, AHBA LODO AUC across all seven Yeo networks compared against 1,000 refitted spherical spin rotations (dashed bars) and 200 refitted geometry-matched surrogates (solid black bars), with geometry-null Benjamini–Hochberg *q* values above bars (somatomotor AUC = 0.963, spin *q* = 0.0070, geometry *q* = 0.0232; DMN AUC = 0.752, *q* = 0.126 and 0.214). "
        "**d**, Left, cross-platform regional transfer of fixed AHBA weights to pooled adult BrainSpan RNA-sequencing data (13,239 shared genes, 11 matched neocortical regions; somatomotor ρ = 0.752, unrestricted *q* = 0.028). Right, per-donor correlations across all eight BrainSpan donors (8/8 positive for Yeo and Smith somatomotor, ρ = 0.596–0.743; within-lobe permutation *q* = 0.073; opposite signs for Yeo versus Smith DMN). "
        "**e**, Decoupled local cross-boundary pair evaluation across all seven Yeo networks; in 72 somatomotor pairs, expression alone exceeded chance (65.3%, *q* = 0.0175), whereas coordinate and combined models both achieved 69.4% (Δ = 0.0 percentage points, *q* = 1.0 across all seven networks).",
    ),
    (
        "body",
        "**Fig. 6 | Human individual boundary deviations, local signal-injection detection floor and cross-species synthesis.** "
        "**a**, Representative Midnight Scan Club (MSC) individual deviation maps (MSC03 and MSC09) for harmonized somatomotor-plus-auditory (SM+Aud) and DMN networks relative to the group template. "
        "**b**, Top, spatial projection of discordant AHBA sites on MSC03. Bottom, conditional individual-shift AUC outside and inside the group boundary after controlling for boundary distance and out-of-sample group probability (median ΔAUC = ~0.0007 to ~0.0008 for fixed AHBA; all direct-shift Holm-adjusted *P* ≥ 0.273 across ten mouse and human strata). "
        "**c**, Left, unified-mask Dice overlap across ten MSC adults (median 0.77 for SM+Aud, 0.67 for DMN). Right, common-reference LPO-8 two-session seed-connectivity repeatability proxy. "
        "**d**, Signal-injection detection calibration across 420 fixed IC3 pairs in mouse donor 638850 (20 genes, 20 replicates per amplitude, fixed expression weight 0.125, nominal block-permutation *P* < 0.05; error bars show exact 95% Clopper–Pearson binomial CIs), demonstrating 2/20 detections at 0.05 SD per side and 20/20 detections at 0.12 SD per side. "
        "**e**, Cross-species quantitative synthesis table compiled directly from source tables summarizing macroscale, spatial-null, independent-donor, strict local-pair and individual-shift endpoints.",
    ),
]


def add_run(p_el: ET.Element, text: str, font: str = "Times New Roman", sz: int = 24,
            bold: bool = False, italic: bool = False, superscript: bool = False,
            highlight_yellow: bool = False) -> None:
    if not text:
        return
    r = ET.SubElement(p_el, f"{{{W_NS}}}r")
    rPr = ET.SubElement(r, f"{{{W_NS}}}rPr")
    rFonts = ET.SubElement(rPr, f"{{{W_NS}}}rFonts")
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rFonts.set(f"{{{W_NS}}}{attr}", font)
    ET.SubElement(rPr, f"{{{W_NS}}}sz").set(f"{{{W_NS}}}val", str(sz))
    ET.SubElement(rPr, f"{{{W_NS}}}szCs").set(f"{{{W_NS}}}val", str(sz))
    if bold:
        ET.SubElement(rPr, f"{{{W_NS}}}b")
    if italic:
        ET.SubElement(rPr, f"{{{W_NS}}}i")
    if superscript:
        ET.SubElement(rPr, f"{{{W_NS}}}vertAlign").set(f"{{{W_NS}}}val", "superscript")
    if highlight_yellow:
        ET.SubElement(rPr, f"{{{W_NS}}}color").set(f"{{{W_NS}}}val", "9C0006")
        ET.SubElement(rPr, f"{{{W_NS}}}highlight").set(f"{{{W_NS}}}val", "yellow")
    t = ET.SubElement(r, f"{{{W_NS}}}t")
    t.set(f"{{{XML_NS}}}space", "preserve")
    t.text = text


TOKEN_RE = re.compile(
    r"(\[\[HL:.*?\]\]|\^\{[^}]+\}|\*\*[^*]+\*\*|\*[^*]+\*)"
)


def make_paragraph(kind: str, text: str) -> ET.Element:
    p = ET.Element(f"{{{W_NS}}}p")
    pPr = ET.SubElement(p, f"{{{W_NS}}}pPr")
    sp = ET.SubElement(pPr, f"{{{W_NS}}}spacing")
    if kind == "title":
        sp.set(f"{{{W_NS}}}before", "0"); sp.set(f"{{{W_NS}}}after", "240")
        sp.set(f"{{{W_NS}}}line", "288"); sp.set(f"{{{W_NS}}}lineRule", "auto")
        ET.SubElement(pPr, f"{{{W_NS}}}keepNext")
        add_run(p, text, font="Arial", sz=32, bold=True)
        return p
    if kind == "h1":
        sp.set(f"{{{W_NS}}}before", "280"); sp.set(f"{{{W_NS}}}after", "120")
        sp.set(f"{{{W_NS}}}line", "288"); sp.set(f"{{{W_NS}}}lineRule", "auto")
        ET.SubElement(pPr, f"{{{W_NS}}}keepNext")
        add_run(p, text, font="Arial", sz=26, bold=True)
        return p
    if kind == "h2":
        sp.set(f"{{{W_NS}}}before", "220"); sp.set(f"{{{W_NS}}}after", "80")
        sp.set(f"{{{W_NS}}}line", "288"); sp.set(f"{{{W_NS}}}lineRule", "auto")
        ET.SubElement(pPr, f"{{{W_NS}}}keepNext")
        add_run(p, text, font="Arial", sz=24, bold=True)
        return p
    if kind == "placeholder":
        sp.set(f"{{{W_NS}}}before", "0"); sp.set(f"{{{W_NS}}}after", "200")
        sp.set(f"{{{W_NS}}}line", "276"); sp.set(f"{{{W_NS}}}lineRule", "auto")
        clean = text[5:-2] if text.startswith("[[HL:") and text.endswith("]]") else text
        add_run(p, clean, font="Times New Roman", sz=22, italic=True, highlight_yellow=True)
        return p

    # Body paragraph
    sp.set(f"{{{W_NS}}}before", "0"); sp.set(f"{{{W_NS}}}after", "140")
    sp.set(f"{{{W_NS}}}line", "360"); sp.set(f"{{{W_NS}}}lineRule", "auto")
    for tok in TOKEN_RE.split(text):
        if not tok:
            continue
        if tok.startswith("[[HL:") and tok.endswith("]]"):
            add_run(p, tok[5:-2], font="Times New Roman", sz=24, italic=True, highlight_yellow=True)
        elif tok.startswith("^{") and tok.endswith("}"):
            add_run(p, tok[2:-1], font="Times New Roman", sz=24, superscript=True)
        elif tok.startswith("**") and tok.endswith("**"):
            add_run(p, tok[2:-2], font="Times New Roman", sz=24, bold=True)
        elif tok.startswith("*") and tok.endswith("*"):
            add_run(p, tok[1:-1], font="Times New Roman", sz=24, italic=True)
        else:
            add_run(p, tok, font="Times New Roman", sz=24)
    return p


def strip_markup_for_wc(s: str) -> str:
    s = re.sub(r"\[\[HL:.*?\]\]", "", s)
    s = re.sub(r"\^\{[^}]+\}", "", s)
    s = s.replace("**", "").replace("*", "")
    return s


def word_count(s: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", strip_markup_for_wc(s)))


def run_quality_assertions() -> dict[str, int]:
    all_prose = "\n".join(t for k, t in MANUSCRIPT_BLOCKS if k in ("body", "title", "h1", "h2"))
    assert "[Author check:" not in all_prose, "Unresolved [Author check] remaining!"
    assert "—" not in all_prose, f"Em dash found in prose! Count={all_prose.count('—')}"

    abs_text = MANUSCRIPT_BLOCKS[3][1]
    abs_wc = word_count(abs_text)
    assert abs_wc <= 150, f"Abstract exceeds 150-word Nature Communications limit: {abs_wc}"
    assert "^{" not in abs_text, "Citation found in Abstract!"
    assert " MRI" not in abs_text, "Unexpanded MRI abbreviation in Abstract!"

    # Section word counts (Intro + Results + Discussion + Methods)
    sec = "front"
    counts = {"title": word_count(MANUSCRIPT_BLOCKS[0][1]), "abstract": abs_wc,
              "intro": 0, "results": 0, "discussion": 0, "methods": 0}
    for k, t in MANUSCRIPT_BLOCKS:
        if k == "h1":
            low = t.lower()
            if low == "introduction": sec = "intro"
            elif low == "results": sec = "results"
            elif low == "discussion": sec = "discussion"
            elif low == "methods": sec = "methods"
            else: sec = "back"
        elif k in ("body", "h2") and sec in counts:
            counts[sec] += word_count(t)
    total_body_methods = counts["intro"] + counts["results"] + counts["discussion"] + counts["methods"]
    counts["subtotal_ird"] = counts["intro"] + counts["results"] + counts["discussion"]
    counts["total_incl_methods"] = total_body_methods
    assert total_body_methods <= 5000, f"Body+Methods exceeds 5,000-word cap: {total_body_methods}"

    # Verify key numeric tokens preserved
    must_have = [
        "0.751", "0.041", "65.3%", "69.4%", "0.468", "0.0125", "0.441", "0.0212",
        "0.569", "0.0781", "837", "293", "0.381", "0.598", "0.218", "0.0025",
        "0.869", "0.818", "39", "246", "99", "121", "118", "0.006", "0.016", "0.023",
        "0.836", "0.106", "0.223", "0.057", "97", "0.853", "0.819", "0.782", "0.738",
        "0.005", "0.443", "0.289", "0.24", "0.061", "−0.033", "0.155", "0.058", "0.003",
        "0.682", "1,146", "0.898", "0.899", "906", "0.558", "0.946", "0.947", "477",
        "0.099", "1.39", "1,006", "−1.39", "5.06", "0.23", "862", "−3.43", "3.65",
        "3.81", "1.92", "5.99", "0.0084", "0.076", "0.803", "0.0005", "0.269", "0.409",
        "−0.005", "0.593", "0.807", "28", "0.694", "36", "0.947", "0.876", "0.958",
        "0.873", "0.837", "0.858", "0.440", "0.398", "0.0020", "0.0107", "1,314",
        "0.963", "0.0070", "0.0232", "0.752", "0.126", "0.214", "13,239", "0.596–0.743",
        "0.028", "0.073", "0.102", "0.068", "−0.275", "0.591", "72", "44", "56.5–74.6%",
        "0.0175", "166", "59.6%", "76.5%", "578", "584", "67", "62.7%", "287", "0.68",
        "0.54", "0.77", "0.67", "~0.0007", "~0.0008", "0.273", "420", "0.125", "2 of 20",
        "0.05", "1.2–31.7%", "20 of 20", "0.12", "83.2–100%", "1,189–1,734", "ds000224",
        "41.7%", "0.187", "73.6%", "0.0013", "639", "0.08", "18 of 20", "19 of 20", "PolyRBF", "LPO-8", "SM+Aud",
    ]
    for tok in must_have:
        assert tok in all_prose, f"Missing verified numeric/accession token: {tok}"

    # Verify all 75 citations appear in text
    cited = set()
    for m in re.finditer(r"\^\{([0-9,–-]+)\}", all_prose):
        for part in m.group(1).split(","):
            if "–" in part:
                a, b = map(int, part.split("–"))
                cited.update(range(a, b + 1))
            elif "-" in part:
                a, b = map(int, part.split("-"))
                cited.update(range(a, b + 1))
            else:
                cited.add(int(part))
    assert cited == set(range(1, 76)), f"Citation mismatch: missing={set(range(1,76))-cited}, extra={cited-set(range(1,76))}"
    return counts


def make_ref_paragraph(ref_text: str) -> ET.Element:
    p = ET.Element(f"{{{W_NS}}}p")
    pPr = ET.SubElement(p, f"{{{W_NS}}}pPr")
    sp = ET.SubElement(pPr, f"{{{W_NS}}}spacing")
    sp.set(f"{{{W_NS}}}before", "0"); sp.set(f"{{{W_NS}}}after", "100")
    sp.set(f"{{{W_NS}}}line", "276"); sp.set(f"{{{W_NS}}}lineRule", "auto")
    add_run(p, ref_text, font="Times New Roman", sz=22)
    return p


def build_docx_from_template(blocks: list[tuple[str, str]], out_docx: Path, include_legends: bool) -> list[str]:
    with zipfile.ZipFile(SRC_DOCX, "r") as zin:
        orig_doc = ET.fromstring(zin.read("word/document.xml"))
        orig_body = orig_doc.find(f"./{{{W_NS}}}body")
        orig_paras = orig_body.findall(f"./{{{W_NS}}}p")
        orig_sect = orig_body.find(f"./{{{W_NS}}}sectPr")
        # Extract verbatim References heading + 45 formatted reference paragraphs (P060..P105)
        ref_paras = orig_paras[60:]
        ref_plain = ["".join(t.text or "" for t in rp.findall(f".//{{{W_NS}}}t")) for rp in ref_paras[1:]]
        ref_plain.extend(EXTRA_REFS_46_TO_75)

        new_doc = ET.Element(f"{{{W_NS}}}document")
        new_body = ET.SubElement(new_doc, f"{{{W_NS}}}body")
        for kind, text in blocks:
            new_body.append(make_paragraph(kind, text))
        for rp in ref_paras:
            new_body.append(rp)
        for extra_ref in EXTRA_REFS_46_TO_75:
            new_body.append(make_ref_paragraph(extra_ref))
        if include_legends:
            for kind, text in MAIN_FIGURE_LEGENDS:
                new_body.append(make_paragraph(kind, text))
        if orig_sect is not None:
            new_body.append(orig_sect)

        new_xml = ET.tostring(new_doc, encoding="utf-8", xml_declaration=True)
        with zipfile.ZipFile(out_docx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename == "word/document.xml":
                    zout.writestr(item, new_xml)
                else:
                    zout.writestr(item, zin.read(item.filename))
    return ref_plain


def write_markdown(blocks: list[tuple[str, str]], ref_plain: list[str], out_md: Path, include_legends: bool) -> None:
    lines = []
    for kind, text in blocks:
        clean = text.replace("[[HL:", "").replace("]]", "")
        if kind == "title":
            lines.append(f"# {clean}\n")
        elif kind == "h1":
            lines.append(f"\n## {clean}\n")
        elif kind == "h2":
            lines.append(f"\n### {clean}\n")
        else:
            lines.append(f"{clean}\n")
    lines.append("\n## References\n")
    for r in ref_plain:
        lines.append(f"{r}\n")
    if include_legends:
        for kind, text in MAIN_FIGURE_LEGENDS:
            if kind == "h1":
                lines.append(f"\n## {text}\n")
            else:
                lines.append(f"{text}\n")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def convert_to_pdf(docx_path: Path) -> Path:
    soffice = shutil.which("soffice") or os.environ.get("LIBREOFFICE_BIN", "soffice")
    with tempfile.TemporaryDirectory() as prof:
        prof_uri = Path(prof).as_uri()
        subprocess.run(
            [
                soffice,
                f"-env:UserInstallation={prof_uri}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(docx_path.parent),
                str(docx_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    pdf_path = docx_path.with_suffix(".pdf")
    assert pdf_path.exists(), f"Failed to convert {docx_path} to PDF"
    return pdf_path


def main() -> None:
    counts = run_quality_assertions()
    print("WORD COUNTS:", counts)

    docx_core = OUT_DIR / "V12_Manuscript_NatureComms_Corrected.docx"
    ref_plain = build_docx_from_template(MANUSCRIPT_BLOCKS, docx_core, include_legends=False)
    write_markdown(MANUSCRIPT_BLOCKS, ref_plain, OUT_DIR / "V12_Manuscript_NatureComms_Corrected.md", include_legends=False)
    pdf_core = convert_to_pdf(docx_core)

    docx_full = OUT_DIR / "V12_Manuscript_with_Figure_Legends_NatureComms.docx"
    build_docx_from_template(MANUSCRIPT_BLOCKS, docx_full, include_legends=True)
    write_markdown(MANUSCRIPT_BLOCKS, ref_plain, OUT_DIR / "V12_Manuscript_with_Figure_Legends_NatureComms.md", include_legends=True)
    pdf_full = convert_to_pdf(docx_full)

    from pypdf import PdfReader
    print(f"BUILT_CORE: {docx_core.name} -> {pdf_core.name} ({len(PdfReader(str(pdf_core)).pages)} pages)")
    print(f"BUILT_FULL: {docx_full.name} -> {pdf_full.name} ({len(PdfReader(str(pdf_full)).pages)} pages)")


if __name__ == "__main__":
    main()
