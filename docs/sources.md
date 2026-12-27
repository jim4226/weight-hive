# Data and model credits

The code uses four public research datasets and a local model checkpoint. The source archive includes derived score tables and one fully synthetic browser episode. Original natural-language requests, raw sensor recordings, activations, learned model dumps and downloaded checkpoint files stay outside the distribution.

## CLINC150

Stefan Larson, Anish Mahendran, Joseph J. Peper, Christopher Clarke, Andrew Lee, Parker Hill, Jonathan K. Kummerfeld, Kevin Leach, Michael A. Laurenzano, Lingjia Tang and Jason Mars. [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/). EMNLP-IJCNLP, 2019.

* [Original data, pinned release](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de) under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
* We subset and remap class labels into seven 20-way menus. The public tables retain intent names, split-relative IDs, numeric targets, method outputs and aggregates. The first two menus were reused for follow-up tests on different splits. The final five menus are mutually disjoint.
* Four labels per menu are known controls. The official out-of-scope category is excluded. Synthetic examples used to establish prototypes were generated locally by Qwen.

## Banking77

Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and Ivan Vulić. [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). Workshop on Natural Language Processing for Conversational AI, 2020.

* [Original CSV files](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) from PolyAI. [Dataset card](https://huggingface.co/datasets/PolyAI/banking77) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* We pair 76 intents into binary tasks using the official train and test partitions. Archived tables map file row indices to numeric decisions, tool-choice scores and derived statistics. The separate 1,216, 2,048 and 1,024 request samples exclude previous support and test messages by normalized text. A further 2,048 unused rows test the classifier after one-bit learning across all classes. That experiment repurposes the earlier 2,048 and 1,216 samples for practice and development. A follow-up reuses the rejection study for exploration and evaluates the selected strength on the remaining 2,327 previously unused messages. Selection and test access are separated in code. Treat all tool output as an experimental label.

## MASSIVE

Jack FitzGerald et al. [MASSIVE, a multilingual natural language understanding dataset](https://aclanthology.org/2023.acl-long.235/). ACL 2023. The [1.0 release](https://github.com/alexa/massive) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used the en-US file, split its intent names into three menus and assigned numbers within each. Only numeric decisions, split-relative identifiers, intent labels and derived scores appear in the released tables. No translation or change to the original utterances is distributed.

## UCI HAPT

Jorge-L. Reyes-Ortiz, Davide Anguita, Luca Oneto and Xavier Parra. [Smartphone-Based Recognition of Human Activities and Postural Transitions](https://doi.org/10.24432/C54G7M). UCI Machine Learning Repository, 2015, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We created nonoverlapping windows and summary features from raw signals. The study reports aggregate held-out results. Use is limited here to a laboratory activity-recognition evaluation.

## Qwen

[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) from the Qwen team. The pinned model files carry the [Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE). Weight Hive downloads a separate local copy when requested. No checkpoint or adapter weights accompany this archive.

## Interpretation

The methods, splits, observations and errors documented here belong to this independent project. The data and model creators did not review or endorse them. See the [literature notes](research.md) for prior work and the [replication guide](reproduce.md) for machine-readable checks.
