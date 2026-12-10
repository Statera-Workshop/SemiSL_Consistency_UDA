# Third-party code and data

| Component | Use here | License |
| --- | --- | --- |
| [USB - Unified Semi-supervised Learning Benchmark](https://github.com/microsoft/Semi-supervised-learning) (Microsoft) | default hyper-parameters of all methods in `code/semisl_cls.py`; the BN freeze of unlabeled forwards (bn_controller), the FreeMatch / SoftMatch hooks and the VAT / MixMatch helpers follow its code | MIT |
| Pi-Model (Laine & Aila 2017), VAT (Miyato et al. 2018), UDA (Xie et al. 2020), MixMatch (Berthelot et al. 2019), ReMixMatch (Berthelot et al. 2020), FreeMatch (Wang et al. 2023), SoftMatch (Chen et al. 2023) | algorithms re-implemented from the papers | - |
| [solo-learn](https://github.com/vturrisi/solo-learn) | not used by this method; its notice is kept because `licenses/` is shared by the Wave 3 repositories | MIT |
| [torchvision](https://github.com/pytorch/vision) | ResNet-18 definition | BSD-3-Clause |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | macro F1 (library call) | BSD-3-Clause |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) | glyphs of FashionLetters36 | MIT / NIST terms of use |

No weights are published for Track C (classification runs from scratch; the result files are enough to check them).
