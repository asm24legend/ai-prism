# resources/

`luad_tcga_cases_sequenced.txt` - the cBioPortal case list "Samples with mutation data" (230 samples) of the study
`luad_tcga` (TCGA Lung Adenocarcinoma, Firehose Legacy), from
https://github.com/cBioPortal/datahub/tree/master/public/luad_tcga/case_lists/cases_sequenced.txt
It is the list of SEQUENCED samples: a patient on this list with no qualifying mutation in the five genes is a real 0 for all five.

The matching mutation calls are NOT included (68 MB, Git LFS). Download them once (see README.md, "Labels"):
`data/luad_tcga_data_mutations.txt`.
