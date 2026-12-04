# SPDX-License-Identifier: Apache-2.0
"""
WFR-Architecture — public API of the research repository.

- :mod:`wfr.core` — WPE, resonance, spikes, ``WFRNetwork``
- :mod:`wfr.losses` — composite Phase 1 loss (CE + RC + energy)

Root modules ``wfr_lm``, ``wfr_rfp`` (package + ``pip install -e .``) — LM and RFP.

Recommended from repository root: ``pip install -e .`` — then ``import wfr.core`` is always up to date.
"""

from __future__ import annotations

from . import core
from . import losses

__all__ = ["core", "losses", "WFRNetwork"]

WFRNetwork = core.WFRNetwork
