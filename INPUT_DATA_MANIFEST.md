# Input Data Manifest (All Public Third-Party Repositories)

All 11 source datasets analyzed in this study are publicly available without custom access restrictions. Place downloaded files under `$ALLEN_DATA_ROOT`:

| # | Dataset | Repository / Official URL / Accession | Primary Reference | Relative Subpath under `ALLEN_DATA_ROOT` |
|---:|---|---|---|---|
| 1 | Zhuang whole-brain mouse MERFISH atlas (4 donors) | Allen Brain Cell Atlas — https://portal.brain-map.org/atlases-and-data/bkp/abc-atlas | Zhang et al., *Nature* 624, 343–354 (2023) | `merfish_zhuang/` |
| 2 | Allen Brain Cell Atlas mouse MERFISH specimen `638850` | Allen Brain Cell Atlas — https://portal.brain-map.org/atlases-and-data/bkp/abc-atlas | Yao et al., *Nature* 624, 317–332 (2023) | `mouse_external_validation/data/allen638850/` |
| 3 | Allen Mouse Brain Common Coordinate Framework v3 (CCFv3) | Allen Brain Atlas — https://portal.brain-map.org/atlases-and-data/bkp/abc-atlas | Wang et al., *Cell* 181, 936–953 (2020) | `ccfv3/` |
| 4 | Allen Adult Mouse Brain ISH Atlas | Allen Mouse Brain Atlas — https://mouse.brain-map.org/ | Lein et al., *Nature* 445, 168–176 (2007) | `allen_ish/` |
| 5 | Allen Mouse Brain Connectivity Atlas | Allen Connectivity Atlas — https://connectivity.brain-map.org/ | Oh et al., *Nature* 508, 207–214 (2014) | `allen_connectivity/` |
| 6 | Anesthetized mouse resting-state fMRI 5-IC masks (`IC0`–`IC4`) | GitHub — https://github.com/AllenInstitute/DMN | Whitesell et al., *Neuron* 109, 545–559 (2021) | `whitesell_dmn_masks/` |
| 7 | Awake mouse 7 T resting-state fMRI dataset v2 (`n = 10` mice) | Mendeley Data — https://doi.org/10.17632/np2fx99hn6.2 | Gutierrez-Barragan et al., *Curr. Biol.* 32, 631–644 (2022) | `mouse_external_validation/rabies_outputs/` |
| 8 | Allen Human Brain Atlas (AHBA, `n = 6` donors) | Allen Human Brain Atlas — https://human.brain-map.org/ | Hawrylycz et al., *Nature* 489, 391–399 (2012) | `human_imaging_extension/data/ahba/` |
| 9 | Adult BrainSpan RNA-sequencing atlas (`n = 8` adult donors) | BrainSpan — https://www.brainspan.org/static/download.html | Kang et al., *Nature* 478, 483–489 (2011) | `human_imaging_extension/data/brainspan/` |
| 10 | Yeo 7-network & Smith continuous templates + Midnight Scan Club (`n = 10`) | FreeSurfer / FMRIB / OpenNeuro `ds000224` (https://openneuro.org/datasets/ds000224) | Yeo et al. (2011); Smith et al. (2009); Gordon et al. (2017) | `human_imaging_extension/data/functional_templates/` & `midnight_scan_club/` |
| 11 | Human cytoarchitectonic, snRNA-seq & spatial references | Jülich Atlas; Jorstad et al. (*Science* 2023); Maynard et al. (*Nat. Neurosci.* 2021); Wei et al. (*Nat. Commun.* 2025) | Refs. 21, 43–45 | `human_imaging_extension/data/cellular_references/` |
