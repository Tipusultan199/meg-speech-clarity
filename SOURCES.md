# Sources, licenses and attribution

## Human data

I. M. Dushyanthi Karunathilake, Joshua P. Kulasingham and Jonathan Z. Simon (2023). *Neural tracking measures of speech intelligibility. Manipulating intelligibility while keeping acoustics unchanged.* Proceedings of the National Academy of Sciences, 120, e2309166120. [Paper](https://doi.org/10.1073/pnas.2309166120) and [data and code](https://doi.org/10.5061/dryad.sbcc2frd6).

The Dryad record identifies a CC0-1.0 dedication. Preparing the data locally retains pseudonymous IDs for alignment. This repository omits individual data. Avoid publishing identifiable metadata or trying to identify individuals. Follow institutional requirements for secondary research. This project redistributes no original speech recordings. Pseudonymous results, file names and environment details should be reviewed before an anonymous submission. The input hashes correspond to Dryad version ID 265373. Use the archived manifest to check against subsequent updates.

The 25-listener main analysis corresponds to the subjects in the released peak table and a matching list in results1.ipynb. The paper describes 25 main participants and two exclusions. The rating workbook includes 27. No exclusion reason is assigned to a particular ID. Confirm the final inclusion history with the study authors before claiming an exact replication. The paper reports the same 1.81, 0.52 and 1.28 point effects after rounding. We use different inferential procedures.

## Models and software

- Banville et al., [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/). [Official repository](https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed). The vendor directory contains the required runtime files of Meta's Python package from this version with its original MIT license. The release sizes and model repository revisions are recorded in inputs/checkpoints.json. Consult the terms of the individual checkpoints before redistribution.
- [Universal Brain Base](https://huggingface.co/facebook/universal-brain-base), [Small](https://huggingface.co/facebook/universal-brain-small), [Tiny](https://huggingface.co/facebook/universal-brain-tiny) and [XTiny](https://huggingface.co/facebook/universal-brain-xtiny).
- [BrainOmni](https://github.com/OpenTSLab/BrainOmni) and the [Braindecode checkpoint](https://huggingface.co/braindecode/brainomni-base-pretrained). The code uses the neuraltrain 0.5.0 wrapper. Check the linked terms before redistributing any weights.
- [MNE-Python](https://mne.tools/stable/) for FIF files, head geometry and events. Dependencies are listed in requirements-lock.txt. Use matching PyTorch, torchvision and torchaudio builds for the chosen backend. See README.md.
- Cortes, Mohri and Rostamizadeh (2012), [Algorithms for learning kernels based on centered alignment](https://jmlr.org/papers/v13/cortes12a.html). Kernel alignment, kernel ridge regression and nuisance regularization are established ideas. Our specific implementation combines these with control gain protection and listener-by-passage residuals. Priority remains unverified.
- [NeurIPS author resources](https://neurips.cc/). Review the current call, checklist, anonymization, compute and data disclosures when preparing an actual submission.

## Claim boundaries

A search of the released UBM paper and its MEG configuration found no obvious match by the first author's surname or dataset DOI. This cannot exclude a relabelled corpus, overlapping stimuli or prior exposure in any checkpoint. The term “unseen” applies to the downstream supervised splits. Confirm pretraining provenance with model providers before making a zero-exposure claim.
