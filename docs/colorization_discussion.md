# University discussion guide

## What each task did

| Task | What to explain |
| --- | --- |
| COL-01 | Made one aligned grayscale/RGB pair per CUB image. Transforming the original once keeps the picture and its target aligned. |
| COL-02 | Reused the Phase 1 bird classifier's EfficientNet-B0 backbone. Its features already represent bird shapes and textures, and freezing keeps those features fixed while the decoder learns. |
| COL-03 | Copied the grayscale channel three times and applied the Phase 1 input normalization. This makes the input compatible with the pretrained first layer. |
| COL-04 | Implemented train and validation passes. Training updates weights; the validation pass compares each completed model on a separate set of images. |
| COL-05 | Chose mean L1 to penalize color error linearly, AdamW for adaptive decoder updates and separate weight decay, and a plateau scheduler to shrink the step size when validation stalls. |
| COL-06 | Saved best and latest checkpoints and logged the history to TensorBoard, so a crash can be recovered and model selection can be checked later. |
| COL-07 | Ran the full 30-epoch MPS experiment and selected epoch 30 by validation L1. |
| COL-08 | Connected the pieces through a CLI and YAML, so a run can be configured, recorded, and resumed consistently. |
| COL-09 | Checked the original artifacts, model compatibility, split isolation, and regression tests, then documented the evidence and handoff. |

## Likely questions

**What happens when a grayscale picture enters the model?**  
A batch of one-channel images becomes three-channel input after copying and
normalizing the luminance. The encoder creates five spatial feature maps. The
decoder starts from the smallest map and upsamples, adding detail from the
larger maps through skip connections. The last convolution produces three
channels and sigmoid scales them to `[0, 1]`. Where grayscale is ambiguous,
the decoder predicts colors it learned to associate with similar features.

**What exactly is frozen, and how does backpropagation still work?**  
The encoder parameters have `requires_grad=False`, and the encoder stays
in evaluation mode to preserve BatchNorm running statistics. Its forward
pass still produces features. Backpropagation uses the RGB loss and the
chain rule to compute gradients for the decoder layers that acted on those
features. AdamW updates those decoder parameters. The checkpoint audit
compared the encoder parameters and buffers exactly with Phase 1.

**What does L1 mean, and what does AdamW do with it?**  
If one predicted red value is 0.6 and its target is 0.4, its absolute
error is 0.2. L1 averages that error over all channels and pixels in the
batch. Autograd computes how changing each decoder weight would affect
the loss. AdamW uses moving averages of gradients and squared gradients
to adapt updates per weight and separately applies a small weight decay.

**When does the learning rate change?**  
After validation each epoch, the plateau scheduler checks for a new low
validation loss. Patience 3 tolerates three consecutive non-improving
epochs. The fourth triggers a halving. In the actual run, it halved the
rate after epoch 21 for epoch 22, and after epoch 26 for epoch 27.

**Why use validation to select the model?**  
The decoder optimized its weights on the training images. A separate
validation set tells us which saved epoch reconstructed examples outside
that training set most closely. Here epoch 30 had the lowest validation
L1. The held-out test set is reserved for evaluating the fixed selection.

**Which checkpoint do I choose after an interruption?**  
For inference use `best.pth`, which holds the selected whole model. To
continue training use `latest.pth`, which holds the latest completed epoch,
current and best weights, optimizer and scheduler state, logging history,
and supported random states. For example, resuming epoch 12 with a goal of
30 starts at epoch 13. TensorBoard replays the original epochs in the
new run directory so the continued curve is readable from epoch 1.

**How do I read the actual curves?**  
Training L1 went from 0.083029 to 0.040885. Validation L1 went from
0.059315 to 0.046546, with small increases between improvements. Look for
the large early gains, the slower improvements later, and the rate steps
at epochs 22 and 27. The final gap reflects measurements on different
splits and under different conditions: the train curve uses augmentation
and changing weights, while validation uses center crops and fixed
end-of-epoch weights. The [production artifact record](colorization_col07.md#artifacts)
links to the curves and full epoch data.

**How do validation L1, test MAE, and PSNR differ?**  
Validation L1 chooses an epoch from the 30 completed candidates. Held-out
MAE also averages absolute RGB error and can use the same formula as L1
when scaling and aggregation are identical. It answers how the fixed model
performs on the test split. Lower MAE is better. PSNR is based on mean
squared error. In decibels it is `10 × log10(MAX² / MSE)`, where `MAX = 1`
for normalized RGB. Higher PSNR is better. Because it squares errors,
large differences have more influence than in MAE. Neither metric, by
itself, resolves which of several plausible colors a human would prefer.
Member 2 will report the test metrics and visual examples.
