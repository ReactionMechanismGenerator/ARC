# Automated Rate Calculator | ARC

[![CI](https://github.com/ReactionMechanismGenerator/ARC/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ReactionMechanismGenerator/ARC/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/ReactionMechanismGenerator/ARC/branch/main/graph/badge.svg)](https://codecov.io/gh/ReactionMechanismGenerator/ARC)
[![MIT license](http://img.shields.io/badge/license-MIT-brightgreen.svg)](http://opensource.org/licenses/MIT)
[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-blue)](https://deepwiki.com/ReactionMechanismGenerator/ARC)
![Release](https://img.shields.io/badge/version-2.0.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.14-blue.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.3356849.svg)](https://doi.org/10.5281/zenodo.3356849)

<img src="https://github.com/ReactionMechanismGenerator/ARC/blob/main/logo/ARC-logo-small.jpg" alt="ARC logo" width="200"/>

**ARC** (Automated Rate Calculator) automates electronic structure calculations and extracts high-quality thermodynamic and kinetic data for use in chemical kinetic modeling.

ARC has many [advanced features](https://reactionmechanismgenerator.github.io/ARC/advanced.html), but its core functionality is simple:

> It takes 2D graph-based molecular representations—such as  
> [SMILES](https://en.wikipedia.org/wiki/Simplified_molecular-input_line-entry_system), [InChI](https://www.inchi-trust.org/), or [RMG adjacency lists](https://reactionmechanismgenerator.github.io/RMG-Py/reference/molecule/adjlist.html)—and automatically executes, tracks, and processes the relevant electronic structure jobs on user-defined computing resources.

ARC's key outputs are:
- Thermodynamic properties (H, S, Cp)
- High-pressure limit rate coefficients

---

## 🚀 Mission

ARC's mission is to provide the chemical kinetics community with a well-documented, user-friendly, and extensible framework for automatically computing species thermochemistry and reaction kinetics.

---

## 📚 Documentation

See our [documentation site](https://reactionmechanismgenerator.github.io/ARC/index.html) for:

- Installation instructions
- Examples and tutorials
- API reference
- Advanced usage guides

---

## 📜 License

ARC is released under the [MIT License](https://github.com/ReactionMechanismGenerator/ARC/blob/main/LICENSE).

---

## 🤝 Contributing

We welcome contributions!

- To get started, visit the [Developer's Guide](https://github.com/ReactionMechanismGenerator/ARC/wiki)
- Found a bug or have a feature request? [Open an issue](https://github.com/ReactionMechanismGenerator/ARC/issues)

---

## ❓ Questions & Support

For help using ARC, please [open an issue](https://github.com/ReactionMechanismGenerator/ARC/issues) and we’ll do our best to assist.

---

## 📘 Citation

If you use ARC in your work, please cite:

**Text form:**

> K. Kaplan, C. Pieters, L. Naamat, L. Fahoum, J. Wu, H. Wu, X. Dong, D. Ranasinghe, C. Grambow, M. Johnson, W.H. Green, A. Grinberg Dana,
> *ARC - Automated Rate Calculator*, version 2.0.0, https://github.com/ReactionMechanismGenerator/ARC.

**BibTeX form:**

```bibtex
@misc{ARC,
  author = {Kaplan, K. and Pieters, C. and Naamat, L. and Fahoum, L. and Wu, J. and Wu, H. and Dong, X. and Ranasinghe, D. and Grambow, C. and Johnson, M. and Green, W.H. and Grinberg Dana, A.},
  title = {ARC - Automated Rate Calculator, version 2.0.0},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/ReactionMechanismGenerator/ARC}}
}
