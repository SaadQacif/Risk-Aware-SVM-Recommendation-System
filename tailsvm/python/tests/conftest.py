# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Hypothesis settings for every test: no per-example deadline, since shared CI machines can
stall for longer than the default 200 ms, and the failing example is printed for replay."""

from hypothesis import settings

settings.register_profile("tailsvm", deadline=None, print_blob=True)
settings.load_profile("tailsvm")
