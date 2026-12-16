# Verification code for "Measuring How Well Imagination Fits Reality"

This repository contains the numerical checks reported in Appendix B of the manuscript
*Notes Toward Measuring How Well Imagination Fits Reality* by Athaillah Farrel Inandra
(Universitas Pelita Harapan, ORCID [0009-0005-5729-5457](https://orcid.org/0009-0005-5729-5457)).

The manuscript is theoretical. Its results are proved analytically in Appendix A. The code here does not
replace those proofs; it checks the key formulas independently by simulation and by exhaustive testing on
random instances, so that algebraic slips would show up as mismatches.

## Contents

| File | Purpose |
|---|---|
| `verify.py` | Runs all 76 checks, prints one line per check, and writes `results.json` |
| `fid.c` | Fast C simulator for the long fidelity-balance runs, compiled automatically on first use |
| `reference/verify_output.txt` | Output of the run used for the manuscript |
| `reference/results.json` | The same results in machine-readable form |
| `make_figs.py` | Regenerates Figures 1 to 4 of the paper (requires matplotlib and mpmath).

## Requirements

- Python 3.10 or newer, with the packages in `requirements.txt` (NumPy, SciPy, mpmath)
- A C compiler available as `gcc` (on Windows, for example through MinGW-w64)

## Running

```
pip install -r requirements.txt
python verify.py
```

The script finishes in well under a minute on an ordinary laptop. It ends with a line of the form
`TOTAL checks: 76, failures: 0` and exits with status 0 when every check passes and 1 otherwise.
All random draws use fixed seeds, so the output should match `reference/verify_output.txt`.

## What is checked

The output is grouped into sixteen sections:

1. Repeated binary symmetric channel (degradation of fidelity over copies)
2. Information inequalities (data processing inequality, Gibbs inequality) on random distributions
3. The copying model for contaminated renders
4. Entropy bounds, the Hamming metric and the fragility decomposition
5. The vertex theorem for accuracy over mixtures of question distributions
6. The fidelity balance (exponential and power-law decay, partial recovery, renewal-reward)
7. The Bayesian agent and the update efficiency
8. Chained (serial) reproduction
9. Stage-wise variance decomposition
10. Identification of recovery and ceiling parameters, and attenuation
11. The randomisation theorem and the within-subject design
12. Discriminability, net sensitivity and the three-way decision rule
13. Multiplicativity of fidelity across stages
14. The signature of echo under rehearsal without feedback
15. The echo theorem: information about reality cannot grow without contact
16. The descent lemma

## Use of AI assistance

As stated in the manuscript, the author used Claude (Anthropic) to help derive and check the proofs and to
write this code. The author reviewed the code and its output and takes responsibility for it.

## License

MIT. See `LICENSE`. Citation metadata is in `CITATION.cff`.
