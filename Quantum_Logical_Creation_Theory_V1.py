# Quantum_Logical_Creation_Theory 



# ================================================================
# Quantum_Logical_Creation_Theory_V1.py
# ================================================================
#
# Quantum Logical Creation Theory V1
#
# Temporal AND / OR / IF-THEN Relations
# Stable Logical Structures
# Discrete Pancharatnam-Berry Phase
# Quantum Controlled Logic
# Coherent Alternative Paths
# Exact Mixture Distribution
# Exact Parametric Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# ================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import csv
import math
import random
import hashlib

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator


random.seed(39)
np.random.seed(39)


# ================================================================
# CONFIGURATION
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4738_k100.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4738_k100_loto_2991.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4738_k100_loto_plus_1747.csv"),
)



N = 39
K = 7

MAX_RUN = 4

PAIR_COUNT = math.comb(N, 2)

TOTAL_COMBINATIONS = math.comb(N, K)

TRAIN_RATIO = 0.65
VALIDATION_RATIO = 0.175

LOGIC_QUBITS = 5
ADDRESS_QUBITS = 6

TOTAL_QUBITS = (
    LOGIC_QUBITS
    + ADDRESS_QUBITS
)

LOGIC_DIMENSION = 1 << LOGIC_QUBITS
ADDRESS_DIMENSION = 1 << ADDRESS_QUBITS

TOTAL_DIMENSION = 1 << TOTAL_QUBITS

STABILITY_BLOCK = 32
REFRESH_INTERVAL = 16

PHASE_HISTORY = 12

RELATION_SCALE = 3.0
SUPPORT_SCALE = 24.0

PATH_STRENGTH = 0.24

POWER_GRID = (
    0.01,
    0.025,
    0.05,
    0.10,
    0.20,
    0.35,
    0.50,
    0.75,
    1.00,
    1.50,
    2.00,
)

MIXTURE_GRID = (
    0.10,
    0.25,
    0.40,
    0.50,
    0.60,
    0.75,
    0.90,
)

EPS = 1.0e-14

DETAILS = False


# ================================================================
# PAIR INDEX
# ================================================================

PAIR_LEFT, PAIR_RIGHT = np.triu_indices(
    N,
    k=1,
)

PAIR_INDEX = np.full(
    (N, N),
    -1,
    dtype=np.int64,
)

PAIR_INDEX[
    PAIR_LEFT,
    PAIR_RIGHT,
] = np.arange(
    PAIR_COUNT,
    dtype=np.int64,
)

PAIR_INDEX[
    PAIR_RIGHT,
    PAIR_LEFT,
] = np.arange(
    PAIR_COUNT,
    dtype=np.int64,
)

DRAW_LEFT, DRAW_RIGHT = np.triu_indices(
    K,
    k=1,
)


# ================================================================
# DATA STRUCTURES
# ================================================================

@dataclass
class LogicalRelations:

    first: np.ndarray
    second: np.ndarray

    and_strength: np.ndarray
    or_strength: np.ndarray

    stability: np.ndarray


@dataclass
class QuantumOutput:

    log_first: np.ndarray
    log_second: np.ndarray

    amplitudes: np.ndarray


@dataclass
class Calibration:

    power: float
    mixture: float
    validation_nll: float


@dataclass
class LearningResult:

    calibration: Calibration

    test_nll: float
    control_nll: float

    next_output: QuantumOutput
    next_control: QuantumOutput

    relations: LogicalRelations

    transitions: int


@dataclass
class MapResult:

    combination: tuple
    log_probability: float

    unrestricted: tuple
    unrestricted_log_probability: float

    inspected: int


@dataclass
class FileResult:

    filename: str
    digest: str

    combination: tuple

    log_first: np.ndarray
    log_second: np.ndarray

    power: float
    mixture: float

    log_probability: float


# ================================================================
# CSV INPUT
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl nije pronadjen: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        lines = [
            line.strip()
            for line in file
            if line.strip()
        ]

    if not lines:

        raise ValueError(
            f"Prazan CSV: {path.name}"
        )

    first = lines[0]

    if ";" in first:
        delimiter = ";"

    elif "," in first:
        delimiter = ","

    elif "\t" in first:
        delimiter = "\t"

    else:
        delimiter = None

    rows = []

    for line_number, line in enumerate(
        lines,
        start=1,
    ):

        if delimiter is None:

            fields = line.split()

        else:

            fields = next(
                csv.reader(
                    [line],
                    delimiter=delimiter,
                )
            )

        fields = [
            field.strip()
            for field in fields
        ]

        if len(fields) != K:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Ocekivano je sedam brojeva."
            )

        try:

            values = [
                int(field)
                for field in fields
            ]

        except ValueError as exc:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Neispravan celobrojni podatak."
            ) from exc

        if len(set(values)) != K:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Duplirani brojevi."
            )

        if min(values) < 1 or max(values) > N:

            raise ValueError(
                f"{path.name} | Red {line_number} | "
                "Broj izvan intervala 1-39."
            )

        rows.append(
            sorted(values)
        )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    if len(draws) < 150:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws


def encode_draws(draws):

    binary = np.zeros(
        (len(draws), N),
        dtype=np.uint8,
    )

    binary[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1

    if not np.all(
        binary.sum(axis=1) == K
    ):

        raise RuntimeError(
            "Neispravno kodiranje istorije."
        )

    return binary


# ================================================================
# BASIC UTILITIES
# ================================================================

def format_combination(values):

    return " ".join(
        f"{int(value):02d}"
        for value in values
    )


def maximum_run(values):

    values = tuple(
        sorted(values)
    )

    if not values:
        return 0

    current = 1
    longest = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1

        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def first_forbidden_run(
    values,
    max_run,
):

    values = tuple(
        sorted(values)
    )

    if not values:
        return None

    current = [values[0]]

    for number in values[1:]:

        if number == current[-1] + 1:

            current.append(number)

        else:

            current = [number]

        if len(current) > max_run:

            return tuple(current)

    return None


def check_combination(
    values,
    enforce_run=True,
):

    if len(values) != K:

        raise RuntimeError(
            "NEXT nema sedam brojeva."
        )

    if len(set(values)) != K:

        raise RuntimeError(
            "NEXT sadrzi duplikate."
        )

    if min(values) < 1 or max(values) > N:

        raise RuntimeError(
            "NEXT je izvan intervala 1-39."
        )

    if tuple(sorted(values)) != tuple(values):

        raise RuntimeError(
            "NEXT nije sortiran."
        )

    if enforce_run:

        if maximum_run(values) > MAX_RUN:

            raise RuntimeError(
                "Prekoracen maksimalni uzastopni niz."
            )


# ================================================================
# LOGICAL RELATION BANK
# ================================================================
#
# Za svaki istorijski prelaz:
#
# prethodno kolo -> naredno kolo
#
# ucimo odnose:
#
# A AND B -> Y
#
# A OR B -> Y
#
# A i B pripadaju prethodnom kolu.
# Y pripada narednom kolu.
#
# Ukupno:
#
# 741 moguci ulazni par
# 39 mogucih izlaza
# 2 logicka operatora
#
# ================================================================

class LogicalRelationBank:

    def __init__(self):

        self.count = 0

        self.source = np.zeros(
            N,
            dtype=np.float64,
        )

        self.target = np.zeros(
            N,
            dtype=np.float64,
        )

        self.and_support = np.zeros(
            PAIR_COUNT,
            dtype=np.float64,
        )

        self.single_joint = np.zeros(
            (N, N),
            dtype=np.float64,
        )

        self.and_joint = np.zeros(
            (PAIR_COUNT, N),
            dtype=np.float64,
        )

    def observe(
        self,
        source_indices,
        target_indices,
    ):

        source_indices = np.asarray(
            source_indices,
            dtype=np.int64,
        )

        target_indices = np.asarray(
            target_indices,
            dtype=np.int64,
        )

        active_pairs = PAIR_INDEX[
            source_indices[DRAW_LEFT],
            source_indices[DRAW_RIGHT],
        ]

        self.count += 1

        self.source[
            source_indices
        ] += 1.0

        self.target[
            target_indices
        ] += 1.0

        self.and_support[
            active_pairs
        ] += 1.0

        self.single_joint[
            np.ix_(
                source_indices,
                target_indices,
            )
        ] += 1.0

        self.and_joint[
            np.ix_(
                active_pairs,
                target_indices,
            )
        ] += 1.0

    def relation_arrays(self):

        # OR(A,B) = A + B - AND(A,B)

        or_support = (
            self.source[PAIR_LEFT]
            + self.source[PAIR_RIGHT]
            - self.and_support
        )

        or_joint = (
            self.single_joint[PAIR_LEFT]
            + self.single_joint[PAIR_RIGHT]
            - self.and_joint
        )

        return (
            self.and_support,
            self.and_joint,
            or_support,
            or_joint,
        )

    def signed_dependence(
        self,
        support,
        joint,
    ):

        if self.count < 2:

            return np.zeros_like(
                joint
            )

        count = float(self.count)

        input_probability = (
            support[:, None]
            / count
        )

        output_probability = (
            self.target[None, :]
            / count
        )

        expected = (
            count
            * input_probability
            * output_probability
        )

        variance = (
            count
            * input_probability
            * (1.0 - input_probability)
            * output_probability
            * (1.0 - output_probability)
        )

        result = np.zeros_like(
            joint
        )

        valid = variance > EPS

        np.divide(
            joint - expected,
            np.sqrt(
                np.maximum(
                    variance,
                    0.0,
                )
            ),
            out=result,
            where=valid,
        )

        # Umanjivanje uticaja slabo podrzanih
        # i gotovo konstantnih logickih dogadjaja.

        effective_support = (
            support
            * (count - support)
            / count
        )

        reliability = np.sqrt(
            np.maximum(
                effective_support,
                0.0,
            )
            / (
                np.maximum(
                    effective_support,
                    0.0,
                )
                + SUPPORT_SCALE
            )
        )

        result *= (
            reliability[:, None]
        )

        return result

    def strengths(self):

        (
            and_support,
            and_joint,
            or_support,
            or_joint,
        ) = self.relation_arrays()

        and_score = self.signed_dependence(
            and_support,
            and_joint,
        )

        or_score = self.signed_dependence(
            or_support,
            or_joint,
        )

        return (
            and_score,
            or_score,
        )


# ================================================================
# STABLE LOGICAL STRUCTURE
# ================================================================
#
# Istorijski prelazi dele se na dva skupa
# naizmenicnih hronoloskih blokova.
#
# Relacija je stabilna kada ima isti smer
# u oba skupa.
#
# Jacina stabilne relacije je harmonijska
# sredina apsolutnih jacina sa sacuvanim znakom.
#
# ================================================================

def stable_signed_relation(
    first,
    second,
):

    same_direction = (
        first * second > 0.0
    )

    denominator = (
        np.abs(first)
        + np.abs(second)
    )

    result = np.zeros_like(
        first
    )

    valid = (
        same_direction
        & (denominator > EPS)
    )

    result[valid] = (
        np.sign(first[valid])
        * 2.0
        * np.abs(first[valid])
        * np.abs(second[valid])
        / denominator[valid]
    )

    return result


class LogicalCreationLearner:

    def __init__(self):

        self.banks = (
            LogicalRelationBank(),
            LogicalRelationBank(),
        )

        self.transitions = 0

    def observe(
        self,
        source_indices,
        target_indices,
    ):

        bank_index = (
            self.transitions
            // STABILITY_BLOCK
        ) % 2

        self.banks[
            bank_index
        ].observe(
            source_indices,
            target_indices,
        )

        self.transitions += 1

    def extract_relations(self):

        first_and, first_or = (
            self.banks[0].strengths()
        )

        second_and, second_or = (
            self.banks[1].strengths()
        )

        stable_and = stable_signed_relation(
            first_and,
            second_and,
        )

        stable_or = stable_signed_relation(
            first_or,
            second_or,
        )

        # Zajednicki kriterijum bira jedan
        # antecedentni par za svaki izlazni broj.

        merit = np.hypot(
            stable_and,
            stable_or,
        )

        best_pair = np.argmax(
            merit,
            axis=0,
        )

        target = np.arange(
            N,
            dtype=np.int64,
        )

        selected_and = stable_and[
            best_pair,
            target,
        ]

        selected_or = stable_or[
            best_pair,
            target,
        ]

        stability = merit[
            best_pair,
            target,
        ]

        # Pozitivan i negativan smer relacije
        # prenosi se u znak kvantne amplitude.

        and_strength = np.tanh(
            selected_and
            / RELATION_SCALE
        )

        or_strength = np.tanh(
            selected_or
            / RELATION_SCALE
        )

        return LogicalRelations(
            first=PAIR_LEFT[
                best_pair
            ].copy(),
            second=PAIR_RIGHT[
                best_pair
            ].copy(),
            and_strength=and_strength,
            or_strength=or_strength,
            stability=stability,
        )


# ================================================================
# DISCRETE PANCHARATNAM-BERRY PHASE
# ================================================================
#
# Tri logicka stanja:
#
# 0  nijedan ulaz nije aktivan
# 1  jedan ulaz je aktivan
# 2  oba ulaza su aktivna
#
# Stanja se predstavljaju neortogonalnim
# kvantnim spinorima.
#
# Geometrijska faza zatvorene putanje:
#
# gamma = -arg(
#     <psi_0|psi_1>
#     <psi_1|psi_2>
#     ...
#     <psi_m|psi_0>
# )
#
# Promena pojedinacnih globalnih faza
# ne menja geometrijsku fazu.
#
# Obrtanje putanje menja znak faze
# po modulu 2*pi.
#
# ================================================================

SPINORS = np.asarray(
    [
        [1.0, 0.0],
        [
            1.0 / math.sqrt(2.0),
            1.0 / math.sqrt(2.0),
        ],
        [
            1.0 / math.sqrt(2.0),
            1j / math.sqrt(2.0),
        ],
    ],
    dtype=np.complex128,
)

SPINOR_OVERLAP = (
    SPINORS.conj()
    @ SPINORS.T
)


def geometric_phase_from_symbols(
    symbols,
):

    symbols = np.asarray(
        symbols,
        dtype=np.int64,
    )

    if symbols.ndim == 1:

        symbols = symbols[
            :,
            None,
        ]

    length, width = (
        symbols.shape
    )

    if length < 3:

        return np.zeros(
            width,
            dtype=np.float64,
        )

    following = np.roll(
        symbols,
        -1,
        axis=0,
    )

    overlaps = SPINOR_OVERLAP[
        symbols,
        following,
    ]

    modulus = np.abs(
        overlaps
    )

    if np.any(modulus <= EPS):

        raise RuntimeError(
            "Nedefinisana geometrijska faza."
        )

    # Cuva se samo faza svakog preklopa.
    # Time se izbegava opadanje modula proizvoda.

    normalized = (
        overlaps / modulus
    )

    product = np.prod(
        normalized,
        axis=0,
    )

    return -np.angle(
        product
    )


def historical_geometric_phase(
    binary,
    known_count,
    relations,
):

    start = max(
        0,
        known_count - PHASE_HISTORY,
    )

    history = binary[
        start:known_count
    ]

    symbols = (
        history[
            :,
            relations.first,
        ]
        + history[
            :,
            relations.second,
        ]
    )

    phase = (
        geometric_phase_from_symbols(
            symbols
        )
    )

    phase[
        relations.stability <= EPS
    ] = 0.0

    return phase


# ================================================================
# QISKIT CONTROLLED LOGIC
# ================================================================
#
# q0  AND putanja
# q1  OR putanja
# q2  logicki ulaz A
# q3  logicki ulaz B
# q4  pomocni logicki kubit
#
# q5-q10  identitet izlaznog broja
#
# AND:
#
# work = A AND B
#
# OR:
#
# work = (A AND B) XOR A XOR B
#
# IF-THEN:
#
# kontrolisana promena faze odgovarajuce
# prediktivne putanje.
#
# Zavrsna interferencija:
#
# H(q0), H(q1)
#
# ================================================================

class QuantumLogicalCircuit:

    def __init__(self):

        circuit = QuantumCircuit(
            LOGIC_QUBITS
        )

        # AND(A,B)

        circuit.ccx(
            2,
            3,
            4,
        )

        # IF AND THEN promena faze AND putanje.

        circuit.cz(
            4,
            0,
        )

        # AND -> OR

        circuit.cx(
            2,
            4,
        )

        circuit.cx(
            3,
            4,
        )

        # IF OR THEN promena faze OR putanje.

        circuit.cz(
            4,
            1,
        )

        # Vracanje pomocnog kubita u |0>.

        circuit.cx(
            3,
            4,
        )

        circuit.cx(
            2,
            4,
        )

        circuit.ccx(
            2,
            3,
            4,
        )

        # Koherentna interferencija putanja.

        circuit.h(0)
        circuit.h(1)

        self.circuit = circuit

        # Kompajlirana Qiskit transformacija.
        # Ista logicka operacija deluje na
        # svih 39 adresiranih izlaznih brojeva.

        self.operator = Operator(
            circuit
        )

        self.qargs = list(
            range(LOGIC_QUBITS)
        )

    def prepare_state(
        self,
        current_draw,
        relations,
        phase,
    ):

        first = current_draw[
            relations.first
        ].astype(
            np.int64
        )

        second = current_draw[
            relations.second
        ].astype(
            np.int64
        )

        logical_index = (
            (first << 2)
            | (second << 3)
        )

        input_data = np.zeros(
            (
                ADDRESS_DIMENSION,
                LOGIC_DIMENSION,
            ),
            dtype=np.complex128,
        )

        address = np.arange(
            N,
            dtype=np.int64,
        )

        # Referentna putanja.

        input_data[
            address,
            logical_index,
        ] = 1.0

        # AND putanja.
        #
        # Geometrijska faza zavisi od redosleda
        # prethodnih logickih konfiguracija.

        and_amplitude = (
            -PATH_STRENGTH
            * relations.and_strength
            * np.exp(
                1j
                * (
                    phase
                    + math.pi / 6.0
                )
            )
        )

        # OR putanja sa suprotnom orijentacijom.

        or_amplitude = (
            -PATH_STRENGTH
            * relations.or_strength
            * np.exp(
                1j
                * (
                    -phase
                    - math.pi / 5.0
                )
            )
        )

        input_data[
            address,
            logical_index | 1,
        ] = and_amplitude

        input_data[
            address,
            logical_index | 2,
        ] = or_amplitude

        flat = np.ascontiguousarray(
            input_data.reshape(-1),
            dtype=np.complex128,
        )

        norm = float(
            np.linalg.norm(
                flat
            )
        )

        if norm <= EPS:

            raise RuntimeError(
                "Nulta norma logickog stanja."
            )

        flat /= norm

        return (
            flat,
            logical_index,
        )

    def predict(
        self,
        current_draw,
        relations,
        phase,
        verify=False,
    ):

        (
            initial_data,
            logical_index,
        ) = self.prepare_state(
            current_draw,
            relations,
            phase,
        )

        initial = Statevector(
            initial_data
        )

        # Qiskit direktno izvrsava prediktivnu
        # logicku transformaciju na 11 kubita.

        evolved = initial.evolve(
            self.operator,
            qargs=self.qargs,
        )

        output = evolved.data.reshape(
            ADDRESS_DIMENSION,
            LOGIC_DIMENSION,
        )

        address = np.arange(
            N,
            dtype=np.int64,
        )

        # Dva izlazna interferenciona sektora.

        first_amplitude = output[
            address,
            logical_index,
        ]

        second_amplitude = output[
            address,
            logical_index | 1,
        ]

        first_probability = (
            np.abs(
                first_amplitude
            ) ** 2
        )

        second_probability = (
            np.abs(
                second_amplitude
            ) ** 2
        )

        if (
            np.any(
                first_probability <= 0.0
            )
            or np.any(
                second_probability <= 0.0
            )
        ):

            raise RuntimeError(
                "Nulta prediktivna amplituda."
            )

        if verify:

            total_norm = float(
                np.vdot(
                    evolved.data,
                    evolved.data,
                ).real
            )

            if abs(total_norm - 1.0) > 1.0e-10:

                raise RuntimeError(
                    "Kvantna evolucija nije normalizovana."
                )

            inactive_mass = float(
                np.sum(
                    np.abs(
                        output[N:]
                    ) ** 2
                )
            )

            if inactive_mass > 1.0e-12:

                raise RuntimeError(
                    "Curenje kvantnih adresa."
                )

            work_indices = np.arange(
                LOGIC_DIMENSION
            )

            work_mask = (
                work_indices & 16
            ) != 0

            work_mass = float(
                np.sum(
                    np.abs(
                        output[
                            :,
                            work_mask,
                        ]
                    ) ** 2
                )
            )

            if work_mass > 1.0e-12:

                raise RuntimeError(
                    "Pomocni kubit nije vracen u nulu."
                )

            original = initial_data.reshape(
                ADDRESS_DIMENSION,
                LOGIC_DIMENSION,
            )

            a = current_draw[
                relations.first
            ].astype(
                np.int64
            )

            b = current_draw[
                relations.second
            ].astype(
                np.int64
            )

            and_sign = (
                1.0
                - 2.0 * (a & b)
            )

            or_sign = (
                1.0
                - 2.0 * (a | b)
            )

            reference = original[
                address,
                logical_index,
            ]

            branch_and = (
                and_sign
                * original[
                    address,
                    logical_index | 1,
                ]
            )

            branch_or = (
                or_sign
                * original[
                    address,
                    logical_index | 2,
                ]
            )

            expected_first = (
                reference
                + branch_and
                + branch_or
            ) / 2.0

            expected_second = (
                reference
                - branch_and
                + branch_or
            ) / 2.0

            if not np.allclose(
                first_amplitude,
                expected_first,
                atol=1.0e-11,
                rtol=1.0e-11,
            ):

                raise RuntimeError(
                    "Neispravan prvi logicki sektor."
                )

            if not np.allclose(
                second_amplitude,
                expected_second,
                atol=1.0e-11,
                rtol=1.0e-11,
            ):

                raise RuntimeError(
                    "Neispravan drugi logicki sektor."
                )

        # Zajednicka konstanta svakog sektora
        # ne menja raspodelu fiksne kardinalnosti.

        log_first = np.log(
            first_probability
        )

        log_second = np.log(
            second_probability
        )

        log_first -= log_first.mean()
        log_second -= log_second.mean()

        amplitudes = np.column_stack(
            (
                first_amplitude,
                second_amplitude,
            )
        )

        return QuantumOutput(
            log_first=log_first,
            log_second=log_second,
            amplitudes=amplitudes,
        )


# ================================================================
# EXACT CONDITIONAL DISTRIBUTION
# ================================================================
#
# Za izlazni sektor j:
#
# P_j(S) =
#
# product_(i in S) p_(j,i)^beta / Z_j
#
# Z_j je koeficijent z^7 u polinomu:
#
# product_i (1 + p_(j,i)^beta z)
#
# Zajednicka raspodela:
#
# P(S) = alpha P_0(S) + (1-alpha) P_1(S)
#
# Oba sektora poticu iz Qiskit interferencije.
#
# ================================================================

def log_partition(
    log_values,
    cardinality=K,
):

    log_values = np.asarray(
        log_values,
        dtype=np.float64,
    )

    if log_values.ndim == 1:

        log_values = log_values[
            None,
            :,
        ]

    batch, size = log_values.shape

    if cardinality > size:

        raise ValueError(
            "Kardinalnost veca od prostora."
        )

    shift = np.max(
        log_values,
        axis=1,
        keepdims=True,
    )

    weights = np.exp(
        log_values - shift
    )

    polynomial = np.zeros(
        (
            batch,
            cardinality + 1,
        ),
        dtype=np.float64,
    )

    polynomial[:, 0] = 1.0

    for position in range(size):

        maximum = min(
            cardinality,
            position + 1,
        )

        polynomial[
            :,
            1:maximum + 1,
        ] += (
            weights[
                :,
                position,
            ][:, None]
            * polynomial[
                :,
                :maximum,
            ].copy()
        )

    partition = polynomial[
        :,
        cardinality,
    ]

    if np.any(
        partition <= 0.0
    ):

        raise RuntimeError(
            "Nulta particiona funkcija."
        )

    result = (
        np.log(partition)
        + cardinality
        * shift[:, 0]
    )

    if not np.all(
        np.isfinite(result)
    ):

        raise RuntimeError(
            "Neispravan log Z."
        )

    return result


def component_log_likelihood(
    log_values,
    outcomes,
    power,
):

    scaled = (
        power * log_values
    )

    log_z = log_partition(
        scaled
    )

    observed = np.einsum(
        "bn,bn->b",
        scaled,
        outcomes,
        optimize=False,
    )

    return (
        observed - log_z
    )


def mixture_log_likelihood(
    first,
    second,
    mixture,
):

    if not (
        0.0 < mixture < 1.0
    ):

        raise ValueError(
            "Neispravan udeo sektora."
        )

    result = np.logaddexp(
        math.log(mixture)
        + first,
        math.log1p(-mixture)
        + second,
    )

    if np.any(
        result > 1.0e-10
    ):

        raise RuntimeError(
            "Verovatnoca prelazi jedan."
        )

    return result


# ================================================================
# CHRONOLOGICAL CALIBRATION
# ================================================================

def calibrate(
    first,
    second,
    outcomes,
):

    best = None

    for power in POWER_GRID:

        first_ll = (
            component_log_likelihood(
                first,
                outcomes,
                power,
            )
        )

        second_ll = (
            component_log_likelihood(
                second,
                outcomes,
                power,
            )
        )

        for mixture in MIXTURE_GRID:

            log_likelihood = (
                mixture_log_likelihood(
                    first_ll,
                    second_ll,
                    mixture,
                )
            )

            loss = float(
                -np.mean(
                    log_likelihood
                )
            )

            if (
                best is None
                or loss < best.validation_nll
            ):

                best = Calibration(
                    power=float(power),
                    mixture=float(mixture),
                    validation_nll=loss,
                )

    if best is None:

        raise RuntimeError(
            "Validacija nije izabrala parametre."
        )

    return best


def evaluate_test(
    first,
    second,
    outcomes,
    calibration,
):

    first_ll = (
        component_log_likelihood(
            first,
            outcomes,
            calibration.power,
        )
    )

    second_ll = (
        component_log_likelihood(
            second,
            outcomes,
            calibration.power,
        )
    )

    log_likelihood = (
        mixture_log_likelihood(
            first_ll,
            second_ll,
            calibration.mixture,
        )
    )

    return float(
        -np.mean(
            log_likelihood
        )
    )


# ================================================================
# PREQUENTIAL HISTORY
# ================================================================
#
# Relacije za predikciju kola t koriste samo:
#
# 0 -> 1
# ...
# t-2 -> t-1
#
# Ishod t se dodaje modelu nakon predikcije.
#
# Stabilne strukture osvezavaju se na svakih
# REFRESH_INTERVAL poznatih prelaza.
#
# Zavrsni NEXT koristi sve istorijske prelaze.
#
# ================================================================

def learn_history(
    draws,
    binary,
):

    count = len(draws)

    train_end = int(
        count * TRAIN_RATIO
    )

    validation_end = int(
        count
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        1 < train_end
        < validation_end
        < count
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    learner = LogicalCreationLearner()

    quantum = QuantumLogicalCircuit()

    evaluation_count = (
        count - train_end
    )

    first = np.empty(
        (evaluation_count, N),
        dtype=np.float64,
    )

    second = np.empty_like(
        first
    )

    control_first = np.empty_like(
        first
    )

    control_second = np.empty_like(
        first
    )

    zero_phase = np.zeros(
        N,
        dtype=np.float64,
    )

    relations = None

    zero_based = draws - 1

    for t in range(
        1,
        count,
    ):

        if t >= train_end:

            if (
                relations is None
                or (
                    t - train_end
                ) % REFRESH_INTERVAL == 0
                or t == validation_end
            ):

                relations = (
                    learner.extract_relations()
                )

            phase = (
                historical_geometric_phase(
                    binary,
                    t,
                    relations,
                )
            )

            current_draw = binary[
                t - 1
            ]

            output = quantum.predict(
                current_draw,
                relations,
                phase,
                verify=(
                    t == train_end
                    or t == validation_end
                ),
            )

            # Kontrolni model koristi identicne
            # naucene relacije bez istorijske
            # geometrijske faze.

            control = quantum.predict(
                current_draw,
                relations,
                zero_phase,
                verify=False,
            )

            position = (
                t - train_end
            )

            first[position] = (
                output.log_first
            )

            second[position] = (
                output.log_second
            )

            control_first[position] = (
                control.log_first
            )

            control_second[position] = (
                control.log_second
            )

        # Tek posle predikcije rezultat t
        # postaje deo naucenih relacija.

        learner.observe(
            zero_based[t - 1],
            zero_based[t],
        )

    if learner.transitions != count - 1:

        raise RuntimeError(
            "Nisu obradjeni svi istorijski prelazi."
        )

    validation_size = (
        validation_end
        - train_end
    )

    outcomes = binary[
        train_end:
    ].astype(
        np.float64
    )

    # Glavni model sa geometrijskom fazom.

    calibration = calibrate(
        first[:validation_size],
        second[:validation_size],
        outcomes[:validation_size],
    )

    test_nll = evaluate_test(
        first[validation_size:],
        second[validation_size:],
        outcomes[validation_size:],
        calibration,
    )

    # Kontrolni model zasebno bira parametre
    # na istom validacionom periodu.

    control_calibration = calibrate(
        control_first[:validation_size],
        control_second[:validation_size],
        outcomes[:validation_size],
    )

    control_nll = evaluate_test(
        control_first[validation_size:],
        control_second[validation_size:],
        outcomes[validation_size:],
        control_calibration,
    )

    # Zavrsne relacije se ponovo racunaju
    # iz svih dostupnih istorijskih prelaza.

    final_relations = (
        learner.extract_relations()
    )

    final_phase = (
        historical_geometric_phase(
            binary,
            count,
            final_relations,
        )
    )

    next_output = quantum.predict(
        binary[-1],
        final_relations,
        final_phase,
        verify=True,
    )

    next_control = quantum.predict(
        binary[-1],
        final_relations,
        zero_phase,
        verify=True,
    )

    if DETAILS:

        print(
            f"TRENING    | {train_end}"
        )

        print(
            f"VALIDACIJA | {validation_size}"
        )

        print(
            f"TEST       | {count - validation_end}"
        )

        print(
            f"FAZE       | "
            f"{np.count_nonzero(np.abs(final_phase) > 1.0e-12)}"
        )

        print(
            f"STABILNE   | "
            f"{np.count_nonzero(final_relations.stability > EPS)}"
        )

    return LearningResult(
        calibration=calibration,
        test_nll=test_nll,
        control_nll=control_nll,
        next_output=next_output,
        next_control=next_control,
        relations=final_relations,
        transitions=learner.transitions,
    )


# ================================================================
# EXACT PARAMETRIC GLOBAL MAP
# ================================================================
#
# Za svaku sedmorku:
#
# X(S) = sum_(i in S) x_i
# Y(S) = sum_(i in S) y_i
#
# Ciljna funkcija:
#
# F(S) = log(exp(X(S)+c0) + exp(Y(S)+c1))
#
# F je konveksna funkcija dve koordinate.
#
# Maksimum na konveksnom omotacu dostize se
# u jednom od njegovih temena.
#
# Kandidati se dobijaju iz:
#
# lambda * x_i + (1-lambda) * y_i
#
# za sve intervale izmedju preseka pravih.
#
# Time se izbegava aproksimativno trazenje
# i nasumicno generisanje sedmorki.
#
# ================================================================

class ExactParametricMAP:

    def __init__(
        self,
        first,
        second,
        mixture,
        cardinality=K,
        max_run=MAX_RUN,
    ):

        self.first = np.asarray(
            first,
            dtype=np.float64,
        )

        self.second = np.asarray(
            second,
            dtype=np.float64,
        )

        self.n = len(self.first)

        self.k = int(
            cardinality
        )

        self.max_run = int(
            max_run
        )

        if self.second.shape != (
            self.n,
        ):

            raise ValueError(
                "Neispravna dimenzija drugog sektora."
            )

        self.constant_first = (
            math.log(mixture)
            - float(
                log_partition(
                    self.first,
                    self.k,
                )[0]
            )
        )

        self.constant_second = (
            math.log1p(-mixture)
            - float(
                log_partition(
                    self.second,
                    self.k,
                )[0]
            )
        )

        self.inspected = 0

        self.cache = {}

        self.best_score = -math.inf
        self.best_values = None

    def score(
        self,
        selected,
    ):

        indices = np.asarray(
            selected,
            dtype=np.int64,
        )

        first_score = (
            self.constant_first
            + float(
                self.first[
                    indices
                ].sum()
            )
        )

        second_score = (
            self.constant_second
            + float(
                self.second[
                    indices
                ].sum()
            )
        )

        return float(
            np.logaddexp(
                first_score,
                second_score,
            )
        )

    def candidate_sets(
        self,
        available,
    ):

        available = np.asarray(
            available,
            dtype=np.int64,
        )

        count = len(
            available
        )

        if count < self.k:

            return np.empty(
                (0, self.k),
                dtype=np.int64,
            )

        if count == self.k:

            return np.sort(
                available
            )[None, :]

        first = self.first[
            available
        ]

        second = self.second[
            available
        ]

        slope = (
            first - second
        )

        left, right = np.triu_indices(
            count,
            k=1,
        )

        denominator = (
            slope[left]
            - slope[right]
        )

        numerator = (
            second[right]
            - second[left]
        )

        valid = (
            denominator != 0.0
        )

        with np.errstate(
            over="ignore",
            divide="ignore",
            invalid="ignore",
        ):

            crossings = (
                numerator[valid]
                / denominator[valid]
            )

        crossings = crossings[
            np.isfinite(crossings)
            & (crossings > 0.0)
            & (crossings < 1.0)
        ]

        boundaries = np.unique(
            np.concatenate(
                (
                    np.array([0.0]),
                    crossings,
                    np.array([1.0]),
                )
            )
        )

        midpoints = (
            boundaries[:-1]
            + (
                boundaries[1:]
                - boundaries[:-1]
            ) * 0.5
        )

        # Ukljuceni su i sami preseci
        # radi numericke provere granica.

        probes = np.unique(
            np.concatenate(
                (
                    boundaries,
                    midpoints,
                )
            )
        )

        linear_scores = (
            second[None, :]
            + probes[:, None]
            * slope[None, :]
        )

        ordering = np.argsort(
            -linear_scores,
            axis=1,
            kind="stable",
        )

        selected = available[
            ordering[:, :self.k]
        ]

        selected.sort(
            axis=1
        )

        unique = np.unique(
            selected,
            axis=0,
        )

        self.inspected += len(
            unique
        )

        return unique

    def unrestricted_subproblem(
        self,
        forbidden,
    ):

        if forbidden in self.cache:

            return self.cache[
                forbidden
            ]

        available = np.asarray(
            [
                index
                for index in range(self.n)
                if not (
                    forbidden
                    & (1 << index)
                )
            ],
            dtype=np.int64,
        )

        if len(available) < self.k:

            return (
                -math.inf,
                None,
            )

        candidates = (
            self.candidate_sets(
                available
            )
        )

        if not len(candidates):

            return (
                -math.inf,
                None,
            )

        first = (
            self.first[
                candidates
            ].sum(axis=1)
            + self.constant_first
        )

        second = (
            self.second[
                candidates
            ].sum(axis=1)
            + self.constant_second
        )

        scores = np.logaddexp(
            first,
            second,
        )

        best_index = int(
            np.argmax(
                scores
            )
        )

        result = (
            float(scores[best_index]),
            tuple(
                int(value)
                for value in candidates[
                    best_index
                ]
            ),
        )

        self.cache[
            forbidden
        ] = result

        return result

    def solve(self):

        free_score, free_values = (
            self.unrestricted_subproblem(
                0
            )
        )

        if free_values is None:

            raise RuntimeError(
                "Nije pronadjen slobodni maksimum."
            )

        queue = [
            (
                -free_score,
                0,
                free_values,
            )
        ]

        seen = {0}

        import heapq

        while queue:

            (
                negative_score,
                forbidden,
                values,
            ) = heapq.heappop(
                queue
            )

            score = -negative_score

            invalid = first_forbidden_run(
                values,
                self.max_run,
            )

            if invalid is None:

                self.best_score = score
                self.best_values = values

                break

            # Ako maksimum sadrzi pet uzastopnih
            # brojeva, svako dozvoljeno resenje
            # mora izostaviti bar jedan od njih.
            #
            # Svaka grana zabranjuje jedan broj
            # iz konkretnog nedozvoljenog niza.

            for number in invalid:

                new_forbidden = (
                    forbidden
                    | (1 << number)
                )

                if new_forbidden in seen:
                    continue

                seen.add(
                    new_forbidden
                )

                (
                    child_score,
                    child_values,
                ) = self.unrestricted_subproblem(
                    new_forbidden
                )

                if child_values is None:
                    continue

                heapq.heappush(
                    queue,
                    (
                        -child_score,
                        new_forbidden,
                        child_values,
                    ),
                )

        if self.best_values is None:

            raise RuntimeError(
                "Nije pronadjen dozvoljeni maksimum."
            )

        direct = self.score(
            self.best_values
        )

        if not math.isclose(
            direct,
            self.best_score,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ):

            raise RuntimeError(
                "Neispravan direktni MAP skor."
            )

        return MapResult(
            combination=tuple(
                value + 1
                for value in self.best_values
            ),
            log_probability=direct,
            unrestricted=tuple(
                value + 1
                for value in free_values
            ),
            unrestricted_log_probability=free_score,
            inspected=self.inspected,
        )


# ================================================================
# INTERNAL MATHEMATICAL CHECKS
# ================================================================

def check_logical_truth_table():

    quantum = QuantumLogicalCircuit()

    for first in (0, 1):

        for second in (0, 1):

            logical_index = (
                (first << 2)
                | (second << 3)
            )

            initial = np.zeros(
                LOGIC_DIMENSION,
                dtype=np.complex128,
            )

            initial[
                logical_index
            ] = 1.0

            initial[
                logical_index | 1
            ] = 0.31 + 0.17j

            initial[
                logical_index | 2
            ] = -0.23 + 0.11j

            initial /= np.linalg.norm(
                initial
            )

            evolved = Statevector(
                initial
            ).evolve(
                quantum.operator
            )

            and_sign = (
                1.0
                - 2.0
                * (first & second)
            )

            or_sign = (
                1.0
                - 2.0
                * (first | second)
            )

            for port in range(4):

                branch_and = (
                    -1.0
                    if port & 1
                    else 1.0
                )

                branch_or = (
                    -1.0
                    if port & 2
                    else 1.0
                )

                expected = (
                    initial[logical_index]
                    + branch_and
                    * and_sign
                    * initial[
                        logical_index | 1
                    ]
                    + branch_or
                    * or_sign
                    * initial[
                        logical_index | 2
                    ]
                ) / 2.0

                actual = evolved.data[
                    logical_index | port
                ]

                if not np.allclose(
                    actual,
                    expected,
                    atol=1.0e-11,
                ):

                    raise RuntimeError(
                        "Neispravna kvantna logicka tabela."
                    )


def check_geometric_phase():

    path = np.asarray(
        [0, 1, 2],
        dtype=np.int64,
    )

    forward = float(
        geometric_phase_from_symbols(
            path
        )[0]
    )

    reverse = float(
        geometric_phase_from_symbols(
            path[::-1]
        )[0]
    )

    if abs(forward) < 1.0e-8:

        raise RuntimeError(
            "Geometrijska faza je izgubila orijentaciju."
        )

    if not np.allclose(
        np.exp(1j * forward),
        np.exp(-1j * reverse),
        atol=1.0e-11,
    ):

        raise RuntimeError(
            "Obrtanje putanje ne menja znak faze."
        )

    phases = np.asarray(
        [0.23, -0.71, 1.13],
        dtype=np.float64,
    )

    transformed = (
        SPINORS
        * np.exp(
            1j * phases
        )[:, None]
    )

    product = (
        np.vdot(
            transformed[0],
            transformed[1],
        )
        * np.vdot(
            transformed[1],
            transformed[2],
        )
        * np.vdot(
            transformed[2],
            transformed[0],
        )
    )

    transformed_phase = (
        -np.angle(product)
    )

    if not np.allclose(
        np.exp(1j * forward),
        np.exp(1j * transformed_phase),
        atol=1.0e-11,
    ):

        raise RuntimeError(
            "Geometrijska faza zavisi od lokalnog izbora faze."
        )


def check_phase_prediction():

    quantum = QuantumLogicalCircuit()

    relations = LogicalRelations(
        first=np.arange(N) % 7,
        second=(
            np.arange(N) + 7
        ) % N,
        and_strength=np.linspace(
            -0.8,
            0.8,
            N,
        ),
        or_strength=np.linspace(
            0.7,
            -0.4,
            N,
        ),
        stability=np.ones(
            N
        ),
    )

    draw = np.zeros(
        N,
        dtype=np.uint8,
    )

    draw[
        [0, 2, 4, 7, 9, 11, 13]
    ] = 1

    phase = np.linspace(
        -0.8,
        0.9,
        N,
    )

    first = quantum.predict(
        draw,
        relations,
        phase,
        verify=True,
    )

    second = quantum.predict(
        draw,
        relations,
        -phase,
        verify=True,
    )

    if (
        np.allclose(
            first.log_first,
            second.log_first,
            atol=1.0e-12,
        )
        and np.allclose(
            first.log_second,
            second.log_second,
            atol=1.0e-12,
        )
    ):

        raise RuntimeError(
            "Geometrijska faza ne utice na predikciju."
        )


def check_logical_statistics():

    bank = LogicalRelationBank()

    source = np.asarray(
        [0, 2, 4, 6, 8, 10, 12],
        dtype=np.int64,
    )

    target = np.asarray(
        [1, 3, 5, 7, 9, 11, 13],
        dtype=np.int64,
    )

    bank.observe(
        source,
        target,
    )

    (
        and_support,
        and_joint,
        or_support,
        or_joint,
    ) = bank.relation_arrays()

    first = PAIR_INDEX[0, 2]

    second = PAIR_INDEX[0, 1]

    third = PAIR_INDEX[1, 3]

    if (
        and_support[first] != 1.0
        or or_support[first] != 1.0
    ):

        raise RuntimeError(
            "Neispravan AND dogadjaj."
        )

    if (
        and_support[second] != 0.0
        or or_support[second] != 1.0
    ):

        raise RuntimeError(
            "Neispravan OR dogadjaj."
        )

    if (
        and_support[third] != 0.0
        or or_support[third] != 0.0
    ):

        raise RuntimeError(
            "Neispravan neaktivni logicki dogadjaj."
        )

    if (
        and_joint[first, 1] != 1.0
        or or_joint[second, 1] != 1.0
        or or_joint[third, 1] != 0.0
    ):

        raise RuntimeError(
            "Neispravna temporalna implikacija."
        )


def check_neutral_partition():

    values = np.zeros(
        N,
        dtype=np.float64,
    )

    computed = float(
        log_partition(
            values,
            K,
        )[0]
    )

    expected = math.log(
        TOTAL_COMBINATIONS
    )

    if not math.isclose(
        computed,
        expected,
        rel_tol=1.0e-11,
        abs_tol=1.0e-11,
    ):

        raise RuntimeError(
            "Neispravna neutralna particiona funkcija."
        )


def check_small_distribution():

    size = 12
    cardinality = 5

    index = np.arange(
        size,
        dtype=np.float64,
    )

    first = (
        0.7
        * np.sin(
            0.4 * index
        )
    )

    second = (
        0.6
        * np.cos(
            0.3 * index
        )
    )

    solver = ExactParametricMAP(
        first,
        second,
        mixture=0.37,
        cardinality=cardinality,
        max_run=MAX_RUN,
    )

    total = math.fsum(
        math.exp(
            solver.score(values)
        )
        for values in combinations(
            range(size),
            cardinality,
        )
    )

    if not math.isclose(
        total,
        1.0,
        rel_tol=1.0e-10,
        abs_tol=1.0e-10,
    ):

        raise RuntimeError(
            "Zajednicka raspodela nije normalizovana."
        )


def check_small_map():

    size = 13
    cardinality = 7

    index = np.arange(
        size,
        dtype=np.float64,
    )

    for variant in range(4):

        first = (
            0.6
            * np.sin(
                (
                    0.19
                    + 0.13 * variant
                )
                * index
            )
        )

        second = (
            0.8
            * np.cos(
                (
                    0.31
                    + 0.09 * variant
                )
                * index
            )
        )

        if variant == 2:

            first[:7] += 2.5
            second[:7] += 2.0

        if variant == 3:

            first = np.zeros(
                size,
                dtype=np.float64,
            )

            second = np.zeros_like(
                first
            )

        mixture = (
            0.20
            + 0.15 * variant
        )

        solver = ExactParametricMAP(
            first,
            second,
            mixture,
            cardinality=cardinality,
            max_run=MAX_RUN,
        )

        result = solver.solve()

        best_valid = -math.inf
        best_free = -math.inf

        for values in combinations(
            range(size),
            cardinality,
        ):

            score = solver.score(
                values
            )

            best_free = max(
                best_free,
                score,
            )

            if maximum_run(values) <= MAX_RUN:

                best_valid = max(
                    best_valid,
                    score,
                )

        if not math.isclose(
            best_free,
            result.unrestricted_log_probability,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ):

            raise RuntimeError(
                "Slobodni MAP nije saglasan "
                "sa potpunom enumeracijom."
            )

        if not math.isclose(
            best_valid,
            result.log_probability,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ):

            raise RuntimeError(
                "Ograniceni MAP nije saglasan "
                "sa potpunom enumeracijom."
            )


def run_internal_checks():

    if PAIR_COUNT != 741:

        raise RuntimeError(
            "Neispravan broj logickih parova."
        )

    if TOTAL_COMBINATIONS != 15380937:

        raise RuntimeError(
            "Neispravan broj kombinacija."
        )

    if TOTAL_DIMENSION != 2048:

        raise RuntimeError(
            "Neispravna dimenzija kvantnog registra."
        )

    check_logical_statistics()

    check_logical_truth_table()

    check_geometric_phase()

    check_phase_prediction()

    check_neutral_partition()

    check_small_distribution()

    check_small_map()


# ================================================================
# FINAL PREDICTION
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    binary = encode_draws(
        draws
    )

    print()
    print(path.name)

    learning = learn_history(
        draws,
        binary,
    )

    calibration = (
        learning.calibration
    )

    print(
        f"VALIDACIJA | NLL "
        f"{calibration.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{learning.test_nll:.8f}"
    )

    print(
        f"BEZ FAZE   | NLL "
        f"{learning.control_nll:.8f}"
    )

    delta_nll = (
        learning.control_nll
        - learning.test_nll
    )

    print(
        f"DELTA NLL  | {delta_nll:+.8f}"
    )

    first = (
        calibration.power
        * learning.next_output.log_first
    )

    second = (
        calibration.power
        * learning.next_output.log_second
    )

    if (
        np.ptp(first) <= 1.0e-13
        and np.ptp(second) <= 1.0e-13
    ):

        raise RuntimeError(
            f"{path.name} | "
            "Degenerisana zavrsna kvantna raspodela."
        )

    solver = ExactParametricMAP(
        first,
        second,
        calibration.mixture,
        cardinality=K,
        max_run=MAX_RUN,
    )

    result = solver.solve()

    check_combination(
        result.combination,
        enforce_run=True,
    )

    check_combination(
        result.unrestricted,
        enforce_run=False,
    )

    if (
        result.log_probability
        > result.unrestricted_log_probability
        + 1.0e-10
    ):

        raise RuntimeError(
            "Ograniceni maksimum prelazi slobodni."
        )

    if (
        result.log_probability
        > 1.0e-10
    ):

        raise RuntimeError(
            "NEXT verovatnoca prelazi jedan."
        )

    if (
        maximum_run(
            result.unrestricted
        ) <= MAX_RUN
    ):

        if not math.isclose(
            result.log_probability,
            result.unrestricted_log_probability,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ):

            raise RuntimeError(
                "Pogresan dozvoljeni maksimum."
            )

    # Nezavisna provera zavrsne verovatnoce.

    observed = np.zeros(
        (1, N),
        dtype=np.float64,
    )

    selected = (
        np.asarray(
            result.combination,
            dtype=np.int64,
        )
        - 1
    )

    observed[
        0,
        selected,
    ] = 1.0

    direct_first = (
        component_log_likelihood(
            learning.next_output.log_first[
                None,
                :,
            ],
            observed,
            calibration.power,
        )
    )

    direct_second = (
        component_log_likelihood(
            learning.next_output.log_second[
                None,
                :,
            ],
            observed,
            calibration.power,
        )
    )

    direct_log_probability = float(
        mixture_log_likelihood(
            direct_first,
            direct_second,
            calibration.mixture,
        )[0]
    )

    if not math.isclose(
        direct_log_probability,
        result.log_probability,
        rel_tol=1.0e-10,
        abs_tol=1.0e-10,
    ):

        raise RuntimeError(
            "Direktna verovatnoca nije saglasna "
            "sa MAP rezultatom."
        )

    print(
        f"NEXT       | "
        f"{format_combination(result.combination)}"
    )

    if (
        maximum_run(
            result.unrestricted
        ) > MAX_RUN
    ):

        print(
            "PROVERA    | Slobodni maksimum "
            "ima vise od 4 uzastopna broja."
        )

        print(
            f"SLOBODNI   | "
            f"{format_combination(result.unrestricted)}"
        )

    if DETAILS:

        print(
            f"KOLA       | {len(draws)}"
        )

        print(
            f"PRELAZI    | {learning.transitions}"
        )

        print(
            f"POWER      | {calibration.power:.8f}"
        )

        print(
            f"MIXTURE    | {calibration.mixture:.8f}"
        )

        print(
            f"MAP PROBE  | {result.inspected}"
        )

        print(
            f"LOG P      | {result.log_probability:.12f}"
        )

        print(
            f"P NEXT     | "
            f"{math.exp(result.log_probability):.12e}"
        )

        relations = learning.relations

        print("LOGICKE RELACIJE NEXT")

        for number in result.combination:

            index = number - 1

            first_number = (
                int(
                    relations.first[index]
                ) + 1
            )

            second_number = (
                int(
                    relations.second[index]
                ) + 1
            )

            print(
                f"{first_number:02d} "
                f"{second_number:02d} "
                f"-> {number:02d} | "
                f"AND {relations.and_strength[index]:+.6f} | "
                f"OR {relations.or_strength[index]:+.6f}"
            )

    digest = hashlib.sha256(
        draws.tobytes()
    ).hexdigest()

    return FileResult(
        filename=path.name,
        digest=digest,
        combination=result.combination,
        log_first=first.copy(),
        log_second=second.copy(),
        power=calibration.power,
        mixture=calibration.mixture,
        log_probability=result.log_probability,
    )


# ================================================================
# DUPLICATE NEXT DIAGNOSTICS
# ================================================================

def inspect_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if (
            first.combination
            != second.combination
        ):

            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.filename)
        print(second.filename)

        if first.digest == second.digest:

            print(
                "Identicni ulazni podaci."
            )

            continue

        difference_first = float(
            np.max(
                np.abs(
                    first.log_first
                    - second.log_first
                )
            )
        )

        difference_second = float(
            np.max(
                np.abs(
                    first.log_second
                    - second.log_second
                )
            )
        )

        mixture_difference = abs(
            first.mixture
            - second.mixture
        )

        probability_difference = abs(
            first.log_probability
            - second.log_probability
        )

        if (
            difference_first <= 1.0e-12
            and difference_second <= 1.0e-12
            and mixture_difference <= 1.0e-12
        ):

            print(
                "Razlicite istorije daju prakticno "
                "iste prediktivne faktore."
            )

            print(
                "Potrebna provera degeneracije modela."
            )

        else:

            print(
                "Razliciti kvantni faktori "
                "imaju isti NEXT maksimum."
            )

        print(
            f"DELTA AND  | {difference_first:.12e}"
        )

        print(
            f"DELTA OR   | {difference_second:.12e}"
        )

        print(
            f"DELTA MIX  | {mixture_difference:.12e}"
        )

        print(
            f"DELTA LOG P| {probability_difference:.12e}"
        )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 66)

    print(
        "Quantum Logical Creation Theory V1"
    )

    print(
        "AND | OR | IF-THEN | Stable Temporal Relations"
    )

    print(
        "Qiskit 11 Qubits | Pancharatnam-Berry Phase"
    )

    print(
        "Coherent Logic Paths | Exact Parametric MAP"
    )

    print("=" * 66)

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV fajl nije pronadjen: {path}"
            )

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

    inspect_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Logical Creation Theory V1
AND | OR | IF-THEN | Stable Temporal Relations
Qiskit 11 Qubits | Pancharatnam-Berry Phase
Coherent Logic Paths | Exact Parametric MAP
==================================================================

loto7_4738_k100.csv
VALIDACIJA | NLL 16.54711732
TEST       | NLL 16.55303974
BEZ FAZE   | NLL 16.55284850
DELTA NLL  | -0.00019124
NEXT       | 02 05 09 12 15 19 22

loto7_4738_k100_loto_2991.csv
VALIDACIJA | NLL 16.54807115
TEST       | NLL 16.54821890
BEZ FAZE   | NLL 16.54820316
DELTA NLL  | -0.00001574
NEXT       | 08 10 20 26 30 36 37

loto7_4738_k100_loto_plus_1747.csv
VALIDACIJA | NLL 16.54878360
TEST       | NLL 16.54842531
BEZ FAZE   | NLL 16.54842457
DELTA NLL  | -0.00000074
NEXT       | 03 12 14 21 25 31 34

==================================================================
"""



"""
1. Information Geometry — Ahmed M. Hala
Berry Phase. 
Omogućava modelovanje uticaja prethodne putanje na trenutno kvantno stanje, čak i kada se sistem vrati u istu konfiguraciju.

2. How Things Got To Be — Oren S. Clark
Tri osnovna logička operatora:
- AND — zajedničko pojavljivanje događaja.
- OR — alternativni putevi razvoja.
- IF-THEN — uslovni prelazi između kola.

3. Logical Creation Theory — Oren S. Clark
- Lokalno širenje promena kroz povezane elemente.
- Formiranje stabilnih struktura.
- Relacije koje opstaju kroz različite konfiguracije.
- Nastanak složenih obrazaca iz jednostavnih logičkih pravila.


Objedinjujemo ove ideje u jedan originalni model:
- Učenje temporalnih logičkih veza između 39 brojeva.
- Otkrivanje stabilnih istorijskih relacija.
- Kvantna realizacija logičkih operacija pomoću Qiskit kontrolisanih kapija.
- Geometrijska faza za razlikovanje istorijskih putanja.
- Interferencija amplituda alternativnih logičkih puteva.
- Zajednička prediktivna raspodela sedam brojeva.
Clarkovu teoriju koristim kao inspiraciju za konstrukciju algoritma, bez pretpostavke da su njegove fizičke tvrdnje potvrđene.


Za svaki od 39 brojeva program traži par istorijskih ulaza čija se veza sa sledećim kolom ponavlja u dva odvojena skupa vremenskih blokova. 
Fazu računam iz zatvorene putanje kvantnih stanja. Provera da obrtanje putanje menja znak faze.


Objedinjujemo Clarkovu Logical Creation Theory i geometrijsku fazu iz Information Geometry.
- AND — učenje zajedničkog uticaja dva istorijska broja.
- OR — učenje alternativnih puteva uticaja.
- IF-THEN — veza između logičkog događaja i narednog izvlačenja.
- Stabilne relacije — odvojeno učenje u dva skupa hronoloških blokova.
- Geometrijska faza — diskretna Pancharatnam-Berry faza zatvorene istorijske putanje.
- Qiskit — 11 kubita, kontrolisane logičke operacije i interferencija amplituda.
- NEXT — egzaktna optimizacija zajedničke raspodele sedam brojeva.


DELTA NLL pokazuje doprinos geometrijske faze na nezavisnom testnom periodu. 
Pozitivna vrednost znači da je model sa fazom ostvario niži NLL.

Qiskit direktno izvršava logičke operacije i proizvodi prediktivne amplitude. 
Učenje stabilnih relacija, kalibracija raspodele i MAP optimizacija izvršavaju se klasično.

Matematički sam pregledao logičke operacije, geometrijsku fazu, normalizaciju raspodele i konstrukciju maksimuma. 
Ugrađene su numeričke provere.
"""
