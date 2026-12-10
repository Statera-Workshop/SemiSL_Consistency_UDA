# SemiSL_Consistency_UDA

**Unsupervised Data Augmentation (UDA) semi-supervised classification on Crop36 (FashionLetters36), 10 % labels - PAI-SG SemiSL**

Part of the *Physical AI* reference series of the **Statera Working Group**. Track C of the semi-supervised Wave 3
comparison in [SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36), next to the Wave 2 methods in
[SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36) (supervised, Pseudo-Label, Mean Teacher,
FixMatch, FlexMatch).

## Method

Unsupervised Data Augmentation (UDA) (Xie et al. 2020). CE between the strong view and the weak-view prediction sharpened with temperature 0.4, only where the weak prediction's max probability is at least 0.8; uratio 7, no TSA. `[Unified]` the target is sharpened as in the paper (USB's hook returns it unsharpened). `[Unified]` FixMatch layout of Wave 2: the weak unlabeled view goes through its own no-grad forward so that 64 + 448 + 448 crops fit in 8 GB.

**Common setup** (identical for the seven Track C repositories and the Wave 2 runs). Crop36 = FashionLetters36 object
crops, 36 classes, 26,716 train / 6,699 test, 96 x 96 grayscale repeated to 3 channels. Labeled = the crops of the
labeled images of the 10 % image split of [SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36)
(410 images, 2,653 crops; lists in `splits/`); unlabeled = all train crops, labels never read. ResNet-18 from scratch,
SGD lr 0.03, momentum 0.9, nesterov, weight decay 5e-4, cosine schedule, labeled batch 64, 10k steps, fp32, seed 777
(Microsoft USB classic_cv defaults). Weak augmentation: random translation +-12.5 % (no flip: letters are not
mirror-invariant); strong: + RandAugment and Cutout. Test top-1 of the online model and of the EMA model (0.999) after
the last step.

## Results (Crop36 test top-1)

| Method | top-1 online | top-1 EMA | macro F1 online | minutes (RTX 4070 Laptop) |
| --- | --- | --- | --- | --- |
| **UDA** (this repository) | 0.918 | 0.921 | 0.915 | 64 |
| Wave 2 supervised (labeled only) | - | 0.873 | - | - |
| Wave 2 FixMatch | - | 0.919 | - | - |
| Wave 2 FlexMatch | - | 0.913 | - | - |

| step | 1k | 2k | 3k | 4k | 5k | 6k | 7k | 8k | 9k | 10k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EMA top-1 | 0.552 | 0.849 | 0.895 | 0.874 | 0.909 | 0.903 | 0.915 | 0.917 | 0.915 | 0.921 |

One run (seed 777): it shows that the method works in this setting; it is not a ranking against the other methods. The
minutes are wall-clock: this run shared the GPU with another job for most of its time.
All seven Track C methods side by side:
[SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36).

## Run

```bash
python code/make_label_splits.py          # nested labeled splits (needs FL36 at ~/SSL_Wave1/datasets)
python code/semisl_cls.py --method uda --ratio p10 --init scratch --tag cls_p10_uda_scratch --out ~/SSL_Wave3
python code/semisl_cls.py --method uda --ratio p01 --init scratch --tag smoke --smoke --out ~/SSL_Wave3   # CPU check
python code/wave3_tests.py C              # unit tests of the Track C losses (CPU)
```

Crop36 is built by `prep_ssl_data.py` of [SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36).
`code/semisl_cls.py` is the shared file of Waves 2 and 3 (all twelve methods, `--method`); `results/cls/` has the
result JSON (EMA curve, pseudo-label mask and accuracy diagnostics - true labels read for the log only) and the log
of the run. Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md) (USB MIT notice in `licenses/`).
