# Published caption scores on CUB-200-2011

Captioning results that other papers report on CUB-200-2011 with the Reed et al. (2016) crowd-sourced
captions, placed next to our baselines and models. Every published number below was read from the
paper's own table, and the source table is named in each row.

## Units

Papers report scores ×100. Our `caption_scores` (`src/evaluation/captioning.py`) gives BLEU and ROUGE-L
in [0, 1] and CIDEr in [0, 10], the pycocoevalcap scale. So multiply all of ours by 100 to compare:
our CIDEr `0.779` is `77.9` here.

## Table (test images, scores ×100)

| Source | Model | Refs / image | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---|---|---|---|---|---|---|
| **Ours**: constant caption | one fixed sentence for every image | 7–10 | 87.4 | 57.6 | – | 70.6 | 37.7 |
| **Ours**: human | one reference scored against the others | 6–9 | 73.8 | 23.3 | – | 48.2 | 23.0 |
| **Ours**: same species | random train caption of the same species | 7–10 | 76.6 | 28.3 | – | 52.2 | 25.2 |
| **Ours**: GRU, beam 3 (final model) ¹ | frozen EfficientNet-B0 + GRU | 7–10 | 91.9 | 68.2 | – | 75.8 | 77.9 |
| **Ours**: GRU, greedy ¹ | same model | 7–10 | 90.6 | 55.6 | – | 66.6 | 54.2 |
| **Ours**: Transformer, beam 3 ¹ | frozen EfficientNet-B0 + Transformer | 7–10 | 91.8 | 68.0 | – | 75.7 | 76.6 |
| **Ours**: Transformer, greedy ¹ | same model | 7–10 | 90.5 | 57.8 | – | 68.0 | 57.3 |
| **Ours**: LSTM, beam 3 ¹ | frozen EfficientNet-B0 + LSTM | 7–10 | 91.8 | 67.2 | – | 75.2 | 72.2 |
| **Ours**: LSTM, greedy ¹ | same model | 7–10 | 90.0 | 56.3 | – | 67.1 | 53.3 |
| Choudhury et al. 2023, Table 5 | SAT: ResNet-34 + LSTM | 10 | 87.0 | 45.5 | 31.3 | 62.2 | 40.7 |
| Choudhury et al. 2023, Table 5 | AoANet: Faster R-CNN regions + attention on attention | 10 | 91.3 | 65.4 | 38.8 | 73.8 | 75.9 |
| Choudhury et al. 2023, Table 5 | OFA-base, fine-tuned | 10 | 92.4 | 62.3 | 38.0 | 72.9 | 70.2 |
| Choudhury et al. 2023, Table 5 | BLIP-2 2.7B, fine-tuned | 10 | 93.6 | 63.3 | 39.5 | 73.8 | 75.5 |
| Chen et al. 2017, Table 1 | CNN-RNN pre-trained on MSCOCO, fine-tuned on CUB ² | not stated | 91.3 | 59.0 | 36.1 | 69.7 | 61.1 |
| Hendricks et al. 2016, Table 1 | LSTM on fine-grained classifier features ("Description") | 5 | – | – | 27.7 | – | 42.0 |
| Hendricks et al. 2016, Table 1 | same, given the class label too ("Explanation") | 5 | – | – | 29.2 | – | 56.7 |
| Hendricks et al. 2016, Table 1 | class label only, same sentence for the whole class ("Definition") | 5 | – | – | 27.9 | – | 43.8 |
| Vedantam et al. 2017, Sec. 4 | Show-Attend-Tell style, image only (**validation**) | 5 | – | – | – | – | 49.1 |

¹ From `outputs/tables/captioning/decoder_comparison.csv`.
² Their "Fine-tuning" row: trained on paired CUB data. The paper calls it the upper bound of their captioner.

Splits: our test split is the official CUB test set (5,794 images), the same one Choudhury et al. use.
Hendricks et al. use the "standard CUB test set". Vedantam et al. report a validation score. We did not
check which split Chen et al. test on.

## What the comparison says

1. **The constant sentence is a strong baseline in published work too.** Our fixed sentence
   (BLEU-4 57.6) beats the published SAT LSTM (45.5) on BLEU-4, and on CIDEr it is close (37.7 vs 40.7).
   Hendricks et al. show the same effect: their "Definition" model, which writes one sentence per class,
   scores a higher CIDEr (43.8) than their image-based "Description" model (42.0).
   So on CUB, BLEU alone can't show that a model looks at the image. CIDEr and our baselines can.
2. **Our scores are in the range of the best published ones.** With beam 3, our GRU's CIDEr (77.9) is close to
   AoANet (75.9) and BLIP-2 (75.5), and above the published LSTM results listed here (40.7–61.1).
   Don't call this "state of the art", for two reasons:
   - with beam 3, fewer than 1% of test images get a caption of their own; most captions follow one template;
   - our references and text cleaning differ from theirs (see below).
3. **The decoding matters as much as the decoder.** With greedy decoding our three models score CIDEr 53–57,
   inside the range of the published LSTMs.

## Why the numbers are only roughly comparable

- **References per image:** 5 (Hendricks, Vedantam), 10 (Choudhury), and 7–10 for us after cleaning.
  More references usually raise BLEU and CIDEr.
- **Text processing:** papers tokenize with the COCO toolkit (PTB tokenizer). We score our cleaned,
  lowercased captions with our own BLEU, ROUGE-L and CIDEr-D. These follow the pycocoevalcap definitions,
  and `tests/test_caption_metrics.py` checks them on hand-worked examples.
- **CIDEr document frequencies** come from the references of the scored set, so they change with the
  split and the number of references.
- **METEOR:** we don't compute it, so those cells are empty.
- **Encoders differ:** ResNet-34, Faster R-CNN regions, large pre-trained vision-language models, or a
  CUB-trained bilinear classifier, against our frozen EfficientNet-B0 (78.2% test accuracy in Milestone 1).

## Sources

- Choudhury, Laina, Rupprecht, Vedaldi. *The Curious Layperson: Fine-Grained Image Recognition Without
  Expert Labels.* IJCV 132, 2023. Tables 5–6. <https://pmc.ncbi.nlm.nih.gov/articles/PMC10827940/>
  (doi:10.1007/s11263-023-01885-9). The arXiv/BMVC 2021 version has no captioning table.
- Chen, Liao, Chuang, Hsu, Fu, Sun. *Show, Adapt and Tell: Adversarial Training of Cross-domain Image
  Captioner.* ICCV 2017. Table 1. <https://arxiv.org/abs/1705.00930>
- Hendricks, Akata, Rohrbach, Donahue, Schiele, Darrell. *Generating Visual Explanations.* ECCV 2016.
  Table 1. <https://arxiv.org/abs/1603.08507>
- Vedantam, Bengio, Murphy, Parikh, Chechik. *Context-aware Captions from Context-agnostic Supervision.*
  CVPR 2017. Section 4. <https://arxiv.org/abs/1701.02870>
- Reed, Akata, Lee, Schiele. *Learning Deep Representations of Fine-Grained Visual Descriptions.* CVPR 2016
  (the caption annotations).
