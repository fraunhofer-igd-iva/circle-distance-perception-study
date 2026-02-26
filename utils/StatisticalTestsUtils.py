from dataclasses import dataclass
from typing import Tuple, Dict

from IPython.display import display, HTML
from scipy import stats
import numpy as np


@dataclass
class MannWhitneyUResult:
    U1: float
    U2: float
    p: float
    z: float
    r: float
    eta_squared: float


@dataclass
class ChiTestResult:
    """
    This data class describes a Chi-Squared test result
    """
    sample_size_a: int         # Size of sample set A
    sample_size_b: int         # Size of sample set B

    mean_a: float              # Mean of sample set A
    mean_b: float              # Mean of sample set B

    chi2: float                # Chi-Squared value
    p: float                   # p-value
    dof: float                 # Degrees of freedoms
    expected: float            # Expected frequencies

    phi: float                 # effect size phi


@dataclass
class MwuTestRoutineResult:
    sample_size_a: int                           # Size of sample set A
    sample_size_b: int                           # Size of sample set B

    mean_a: float                                # Mean of sample set A
    mean_b: float                                # Mean of sample set B

    # Normal Distribution?
    shapiro_a: stats._morestats.ShapiroResult    # Test result for normal distribution in A
    shapiro_b: stats._morestats.ShapiroResult    # Test result for normal distribution in B

    # Direction
    mwu_less: MannWhitneyUResult                 # single-tailed Mann Whitney U Test Results


def phi_coefficient(a: np.ndarray, b: np.array, chi: float) -> float:
    """
    Computes the Phi-Coefficient as described here: https://en.wikipedia.org/wiki/Phi_coefficient

    Computes Effect Size for Chi-Square Tests. Range from -1 to 1, where:
        -1 is perfect disagreement (inversely related)
        0 is no relationship
        1 is perfect agreement

    One can crudely say:
        +/- .1 is a small effect
        +/- .3 is a medium effect
        +/- .5 is a large effect

    :param a: Dataset of test group 1
    :param b: Dataset of test group 2
    :param chi: Chi-Square-Statistic

    :return: Phi coefficient for the given test groups
    """
    return np.sqrt(chi / (a.count() + b.count()))


def sig_interpreter(p: float, sig_level: float = 0.05) -> str:
    """
    Returns ✓ if the p-value is within the signifiance level, otherwise x.

    :param p: p-value
    :param sig_level: Significance level
    :return: ✓ if the p-value is within the signifiance level, otherwise x.
    """
    if p > sig_level:
        return '\x1b[31;1mx\x1b[0m'
    else:
        return '\033[01m\033[92m✓\x1b[0m'

def eff_interpreter(effect_size: float, eff_level: float = .1) -> str:
    """
    Returns ✓ if the effect size is larger or equal to the effect size level, otherwise x.

    :param effect_size: effect size
    :param eff_level: effect size level
    :return: ✓ if the p-value is within the signifiance level, otherwise x.
    """
    if effect_size < eff_level:
        return '\x1b[31;1mx\x1b[0m'
    else:
        return '\033[01m\033[92m✓\x1b[0m'


####################################################################################################
####################################################################################################
##                                                                                                ##
##        Chi-Square related functions                                                            ##
##                                                                                                ##
####################################################################################################
####################################################################################################

def chi_phi(set_a: np.ndarray, set_b: np.ndarray) -> ChiTestResult:
    """
    Runs a Chi-Squared test comparing set A with set B.

    :param set_a: Set A
    :param set_b: Set B
    :return: the result of the Chi-Squared test as a ChiTestResult.
    """
    table = np.array([
        [(set_a != 1).sum(), (set_b != 1).sum()],
        [(set_a == 1).sum(), (set_b == 1).sum()]
    ])

    chi = stats.chi2_contingency(table)
    phi = phi_coefficient(set_a, set_b, chi[0])

    return ChiTestResult(
        sample_size_a=len(set_a),
        sample_size_b=len(set_b),

        mean_a=set_a.mean(),
        mean_b=set_b.mean(),

        chi2= chi[0],
        p= chi[1],
        dof= chi[2],
        expected= chi[3],

        phi= phi,
    )


def print_chi_square_results(result_dict: Dict[str, ChiTestResult]):
    """
    Prints a human-readable table to the console, displaying the test results in the dictionary.
    The key of the dictionary is a descriptive string for the test condition, the value should be the test result.

    :param result_dict: The dictionary to print as described above.
    """
    print(f'{"Chi-Square".ljust(35)} | {"p-Value".ljust(10)} | {"χ² stat".ljust(10)} | {"Effect Size (φ)".ljust(15)} | {"Mean(B)".ljust(9)} | {"Mean(A)".ljust(9)} | {"Direction".ljust(9)} | {"p < .006?".ljust(9)} | {"φ ≥ .1?".ljust(7)}' )
    print(f'{"-"*35}-|-{"-"*10}-|-{"-"*10}-|-{"-"*15}-|-{"-"*9}-|-{"-"*9}-|-{"-"*9}-|-{"-"*9}-|-{"-"*9}--')

    for key, value in result_dict.items():
        print(f'{key.rjust(35)} | ' , end='')
        print(f'{"{0:.5f}".format(value.p).rjust(10)} | ' , end='')
        print(f'{"{0:.5f}".format(value.chi2).rjust(10)} | ' , end='')
        print(f'{"{0:.5f}".format(value.phi).rjust(15)} | ' , end='')
        print(f'{"{0:.5f}".format(value.mean_b).rjust(9)} | ' , end='')
        print(f'{"{0:.5f}".format(value.mean_a).rjust(9)} | ' , end='')
        print(f'{"{0:.5f}".format(value.mean_a - value.mean_b).rjust(9)} | ' , end='')
        print(f'    {sig_interpreter(value.p, .006)}     | ' , end='')
        print(f'   {eff_interpreter(value.phi, .1)}   ')

    print()
    print('\033[01m\033[92m✓\x1b[0m = There is a correlation between the two groups / Effect size is at least "small"')
    print('\x1b[31;1mx\x1b[0m = There is no correlation between the two groups / Effect size is smaller than "small"')
    print()
    print("Direction: ")
    print("\tPositive: A is higher than B")
    print("\tNegative: B is higher than A")


####################################################################################################
####################################################################################################
##                                                                                                ##
##        MWU related functions                                                                   ##
##                                                                                                ##
####################################################################################################
####################################################################################################

def mwu_test_routine(set_a: np.ndarray, set_b: np.ndarray) -> MwuTestRoutineResult:
    """
    Runs a Mann Whitney U test routine on the given two sets.
    The routine consists of:
        1. testing for normal distribution with the Shapiro-Wilk test
        2. testing with a one-tailed, continuity-corrected Mann Whitney U test.

    :param set_a: Set A
    :param set_b: Set B
    :return: the result of the one-tailed, continuity-corrected Mann Whitney U test as a MwuTestRoutineResult
    """
    return MwuTestRoutineResult(
        sample_size_a=len(set_a),
        sample_size_b=len(set_b),

        mean_a=set_a.mean(),
        mean_b=set_b.mean(),

        # Normal Distribution?
        shapiro_a=stats.shapiro(set_a),
        shapiro_b=stats.shapiro(set_b),

        # Direction
        mwu_less=mannwhitneyu(set_a, set_b, alternative="less"),
    )

def mannwhitneyu(x, y, use_continuity=True, alternative="two-sided",  axis=0, method="auto") -> MannWhitneyUResult:
    """
    Modified and shortened from scipy (https://github.com/scipy/scipy/blob/main/scipy/stats/_mannwhitneyu.py) to return an extended
    test result.

    Docs from SciPy: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html

    LICENSE of SciPy: https://github.com/scipy/scipy/blob/main/LICENSE.txt
        Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
        All rights reserved.

        Redistribution and use in source and binary forms, with or without
        modification, are permitted provided that the following conditions
        are met:

        1. Redistributions of source code must retain the above copyright
           notice, this list of conditions and the following disclaimer.

        2. Redistributions in binary form must reproduce the above
           copyright notice, this list of conditions and the following
           disclaimer in the documentation and/or other materials provided
           with the distribution.

        3. Neither the name of the copyright holder nor the names of its
           contributors may be used to endorse or promote products derived
           from this software without specific prior written permission.

        THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
        "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
        LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
        A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
        OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
        SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
        LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
        DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
        THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
        (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
        OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

    :param x:
    :param y:
    :param use_continuity:
    :param alternative:
    :param axis:
    :param method: Does nothing!
    :return:
    """
    x, y, use_continuity, alternative, axis_int, method = (stats._mannwhitneyu._mwu_input_validation(x, y, use_continuity, alternative, axis, method))

    x, y, xy = stats._mannwhitneyu._broadcast_concatenate(x, y, axis)

    n1, n2 = x.shape[-1], y.shape[-1]

    # Follows [2]
    ranks, t = stats._mannwhitneyu._rankdata(xy, 'average', return_ties=True)  # method 2, step 1
    R1 = ranks[..., :n1].sum(axis=-1)                      # method 2, step 2
    U1 = R1 - n1*(n1+1)/2                                  # method 2, step 3
    U2 = n1 * n2 - U1                                      # as U1 + U2 = n1 * n2

    if alternative == "greater":
        U, f = U1, 1  # U is the statistic to use for p-value, f is a factor
    elif alternative == "less":
        U, f = U2, 1  # Due to symmetry, use SF of U2 rather than CDF of U1
    else:
        U, f = np.maximum(U1, U2), 2  # multiply SF by two for two-sided test

    z = stats._mannwhitneyu._get_mwu_z(U, n1, n2, t, continuity=use_continuity)
    p = stats.norm.sf(z) * f

    # Ensure that test statistic is not greater than 1
    # This could happen for exact test when U = m*n/2
    p = np.clip(p, 0, 1)

    real_z =  stats._mannwhitneyu._get_mwu_z(np.minimum(U1, U2), n1, n2, t, continuity=use_continuity)
    if alternative == "greater":
        real_z =  stats._mannwhitneyu._get_mwu_z(U1, n1, n2, t, continuity=use_continuity)
    if alternative == "less":
        real_z =  stats._mannwhitneyu._get_mwu_z(U2, n1, n2, t, continuity=use_continuity)

    r = np.abs(real_z) / np.sqrt(n1 + n2)
    eta_squared = (real_z ** 2) / (n1 + n2)

    return MannWhitneyUResult(
        U1=U1,
        U2=U2,
        p=p,
        z=real_z,
        r=r,
        eta_squared=eta_squared
    )


def print_mwu_test_result(result_dict: Dict[str, MannWhitneyUResult]):
    """
    Prints a human-readable table to the console, displaying the test results in the dictionary.
    The key of the dictionary is a descriptive string for the test condition, the value should be the test result.

    :param result_dict: The dictionary to print as described above.
    """
    print(f'{"Is normal distribution?".ljust(45)} | {"Statistics".ljust(12)} | {"p-Value".ljust(10)} | {"< .05?".ljust(6)}' )
    print(f'{"-"*45}-|-{"-"*12}-|-{"-"*10}-|-{"-"*6}--')

    for key, value in result_dict.items():
        print(f'{key.rjust(35)} {"Dist. A".rjust(9)} | {"{0:.5f}".format(value.shapiro_a.statistic).rjust(12)} | {"{0:.5f}".format(value.shapiro_a.pvalue).rjust(10)} |   {sig_interpreter(value.shapiro_a.pvalue)} ')
        print(f'{" "*35} {"Dist. B".rjust(9)} | {"{0:.5f}".format(value.shapiro_b.statistic).rjust(12)} | {"{0:.5f}".format(value.shapiro_b.pvalue).rjust(10)} |   {sig_interpreter(value.shapiro_b.pvalue)} ')
        print(f'{"-"*45}-|-{"-"*12}-|-{"-"*10}-|-{"-"*6}--')

    print()
    print('\x1b[31;1mx\x1b[0m = normal distribution')
    print('\033[01m\033[92m✓\x1b[0m = no normal distribution')
    print('\n\n\n')

    display(HTML('<br><br><br>'))

    print(f'{"MWU-Less".ljust(33)} | {"p-Value".ljust(10)} | {"Statistics (U)".ljust(15)} | {"z-value".ljust(15)} | {"eta²".ljust(17)} | {"∆".center(7)} | {"< .006?".ljust(7)} | {"eta² ≥ .01?".ljust(7)}' )
    print(f'{"-"*33}-|-{"-"*10}-|-{"-"*15}-|-{"-"*15}-|-{"-"*17}-|-{"-"*7}-|-{"-"*7}-|-{"-"*8}--')

    for key, value in result_dict.items():
        print(f'{key.rjust(33)} | ', end='')
        print(f'{"{0:.5f}".format(value.mwu_less.p).rjust(10)} | ', end='')
        print(f'{"{0:.3f}".format(min(value.mwu_less.U1, value.mwu_less.U2)).rjust(15)} | ', end='')
        print(f'{"{0:.5f}".format(value.mwu_less.z).rjust(15)} | ', end='')
        print(f'{"{0:.5f}".format(value.mwu_less.eta_squared).rjust(17)} | ', end='')
        print(f'{"{0:.0f}".format((value.mean_a - value.mean_b) * 1000).rjust(7)} | ', end='')
        print(f'   {sig_interpreter(value.mwu_less.p, .006)}    | ', end='')
        print(f'    {eff_interpreter(value.mwu_less.eta_squared, .01)}')

    print()
    print('\033[01m\033[92m✓\x1b[0m = There is a significant difference between Distribution A and Distribution B in this tail')
    print('\x1b[31;1mx\x1b[0m = There is no significant difference between Distribution A and Distribution B in this tail')
