# BIOS 740 Final Project: Biomedical NER and Relation Extraction

This repository contains my final project for BIOS 740 Topic 2. The project trains and evaluates SpERT models for biomedical named entity recognition (NER) and relation extraction (RE) on the ADKG and MDKG datasets.

## Repository structure

- `notebooks/01_check_data.ipynb`: checks raw dataset structure and validates entity spans.
- `notebooks/02_eda.ipynb`: exploratory data analysis of dataset size, entity types, relation types, and sentence density.
- `notebooks/03_results_analysis.ipynb`: main SpERT benchmark results, type-level results, edge-case analysis, overlapping entity analysis, and transfer learning/domain adaptation experiments.
- `src/convert_to_spert.py`: converts the raw ADKG and MDKG data into SpERT format.
- `configs/`: SpERT training and evaluation configuration files.
- `results/`: summarized result tables, plots, and final metric logs.

## Main results

SpERT was trained separately on ADKG and MDKG for 3 epochs. MDKG performed better than ADKG overall. The transfer learning experiments showed that models performed worse when evaluated outside their training domain, while the combined ADKG+MDKG model improved cross-domain robustness.

## Notes

Raw dataset files and trained model checkpoints are not included in this repository. The `.gitignore` excludes raw data, model outputs, logs, and large checkpoint files.

