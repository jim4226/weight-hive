# Data and model credits

The experiments use public research datasets, documentation and locally loaded checkpoints. The source archive includes derived score tables and one fully synthetic browser episode. Original natural-language requests, raw sensor recordings, activations, learned model dumps and downloaded checkpoint files stay outside the distribution.

## Single-word extraction from service requests

We used Google’s [Schema-Guided Dialogue dataset and SGD-X](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78) under the [Creative Commons Attribution-ShareAlike 4.0 license](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/blob/e852981ae34990f4358979625854259302feaa78/LICENSE.txt). See [Rastogi et al., AAAI 2020](https://cdn.aaai.org/ojs/6394/6394-13-9619-1-10-20200517.pdf) and [Lee et al., AAAI 2022](https://cdn.aaai.org/ojs/21341/21341-13-25354-1-2-20220628.pdf). We pooled splits, filtered user turns by annotation and token length, removed repeats, sampled by domain, and aligned field descriptions with v5 by position. Only aggregate counts and digests accompany the code. Original data and any covered adaptations remain subject to [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), separate from the code license. [Study plan](../fieldtest/plan.md) and [selection counts](../fieldtest/inputs.json). A [second selection](../paired/plan.md) from the same archive excludes those dialogues and uses two original field descriptions with distinct spans per turn. Its [manifest](../paired/inputs.json) records 288 new pairs. The same attribution and license apply.

## External exam subjects

Dan Hendrycks et al. [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300), ICLR 2021. For the [outside transfer test](../beyond/README.md) we used a custom subset of subject test sets from [cais/mmlu](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe), labeled MIT on the dataset card. We pin [file digests](../beyond/inputs.json) and publish [sample indices and hashes](../results/beyond/sample.json). Source prompts, model activations, raw predictions and answer keys remain local. Consult the provider’s terms for original question materials.

## Super-NaturalInstructions and the three study models

Yizhong Wang et al. [Super-NaturalInstructions](https://aclanthology.org/2022.emnlp-main.340/), EMNLP 2022. For the new [test-and-fork study](../prospect/README.md) we took a custom subset from [this revision](https://github.com/allenai/natural-instructions/tree/55a365637381ce7f3748fa2eac7aef1a113bbb82/tasks). The [catalog](../results/prospect/tasks.json) lists all 60 original task IDs, source groups, reported terms and file digests. Five tasks were for development and 55 were scored. See [the cohort plan](../prospect/cohort.md) for filtering, deduplication, disjoint blocks and balancing. These scores are specific to our binary subset.

Each source's own terms govern its examples. Some restrict commercial use. The public records give counts, decisions and hashes. They do not contain the task inputs, reference answers, learned parameters or prompt features. The experiment uses the Qwen checkpoint below, [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951) from Hugging Face and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) from the Qwen team.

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

Jack FitzGerald et al. [MASSIVE, a multilingual natural language understanding dataset](https://aclanthology.org/2023.acl-long.235/). ACL 2023. The [1.0 release](https://github.com/alexa/massive) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The first study used the en-US file, split its intent names into three menus and assigned numbers within each. The later [scope](../scope/README.md) and [call-budget](../forwarding/README.md) studies also use es-ES, de-DE and fr-FR. They keep the four translations of each source ID together and include a clearly marked simulation of context-dependent action labels. Only numeric decisions, split-relative identifiers, intent labels and derived scores appear in the released tables. No translation or change to the original utterances is distributed.

## HINT3

Gaurav Arora, Chirag Jain, Manas Chaturvedi and Krupal Modi. [HINT3, Raising the bar for intent detection in the wild](https://aclanthology.org/2020.insights-1.16/). Insights 2020. Haptik's [version 2 data](https://github.com/hellohaptik/HINT3/tree/99965c892ea9a6801a87083d3861b0b04c91a4e7/dataset/v2) carry [ODbL 1.0 and DbCL 1.0](https://github.com/hellohaptik/HINT3/blob/99965c892ea9a6801a87083d3861b0b04c91a4e7/LICENSE.md). The [business update study](../transfercase/README.md) removes unsupported and overlapping requests and reports aggregate outcomes. No source messages are distributed.

## MInDS-14

Daniela Gerz et al. [Multilingual and Cross-Lingual Intent Detection from Spoken Data](https://aclanthology.org/2021.emnlp-main.591/). EMNLP 2021. The [split notes](../forwarding/minds.md) detail filtering, recording-group assignment and the difference between the dataset card and the license inside the source ZIP. We follow the embedded [CC BY-NC-SA 4.0 notice](https://creativecommons.org/licenses/by-nc-sa/4.0/) for this noncommercial experiment. We read only transcripts and publish aggregate measurements. No audio, requests or trained heads are distributed.

## GoEmotions

Dorottya Demszky and colleagues. [GoEmotions](https://aclanthology.org/2020.acl-main.372/). ACL 2020. We used the [individual annotations](../perspective/source.md) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), filtered single responses, removed duplicates and made new splits. Only aggregate scores and tests are published. The experiment predicts the choices of known anonymous raters. It does not assess the writer or reader.

## WikiText-2

Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher. [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). We used [raw Wikipedia text](https://huggingface.co/datasets/Salesforce/wikitext) for the [validation-split stress test](../forwarding/prose.md) and a [separate set of ordinary passages](../forwarding/context_results.md). The [article experiments](../articles/source.md) draw from the raw training split. The [pairing check](../blind/source.md) excludes all earlier evaluation articles. The repository contains aggregate results. The dataset card lists [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and GFDL in its metadata and also links to [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) in its licensing section. Review the [pinned card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) before reusing source text.

## UCI HAPT

Jorge-L. Reyes-Ortiz, Davide Anguita, Luca Oneto and Xavier Parra. [Smartphone-Based Recognition of Human Activities and Postural Transitions](https://doi.org/10.24432/C54G7M). UCI Machine Learning Repository, 2015, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We created nonoverlapping windows and summary features from raw signals. The study reports aggregate held-out results. Use is limited here to a laboratory activity-recognition evaluation.

## Python documentation

The [four-specialist test](../shelf/README.md) uses the Python Software Foundation's [3.13.7 documentation archive](https://www.python.org/ftp/python/doc/3.13.7/). See [selection and attribution](../shelf/source.md) for the exact file, filters and license references. The release contains decisions and aggregate measurements without any manual text.

The [equal-size study](../dose/design.md) uses later token positions in the Python documentation and the WikiText-2 raw training archives. It screens 64-token windows for duplicates and keeps the same attribution and download rules. The published record contains aggregate measurements and decisions.

The [third-window comparison](../veto/design.md) uses positions 1,024 through 1,535 of the same two archives and repeats the duplicate screen against earlier positions.

## Qwen

[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) from the Qwen team. The pinned model files carry the [Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE). Weight Hive downloads a separate local copy when requested. No checkpoint or adapter weights accompany this archive.

## Interpretation

The methods, splits, observations and errors documented here belong to this independent project. The data and model creators did not review or endorse them. See the [literature notes](research.md) for prior work and the [replication guide](reproduce.md) for machine-readable checks.
