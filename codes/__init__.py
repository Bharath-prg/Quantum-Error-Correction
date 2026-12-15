"""
Quantum Error-Correcting Codes package.

Contains architectural definitions and (planned) circuit builders for the four
benchmark codes evaluated in this project:
- 3-Qubit Repetition Code ([[3, 1, 3]] bit-flip / phase-flip)
- 5-Qubit Perfect Code ([[5, 1, 3]])
- 7-Qubit Steane CSS Code ([[7, 1, 3]])
- 9-Qubit Shor Code ([[9, 1, 3]])
"""

from codes.five_qubit import FiveQubitCode
from codes.repetition_3 import Repetition3Code
from codes.shor_9 import Shor9Code
from codes.steane_7 import Steane7Code

CODE_CLASSES = {
    "repetition_3": Repetition3Code,
    "five_qubit": FiveQubitCode,
    "steane_7": Steane7Code,
    "shor_9": Shor9Code,
}

__all__ = [
    "Repetition3Code",
    "FiveQubitCode",
    "Steane7Code",
    "Shor9Code",
    "CODE_CLASSES",
]
