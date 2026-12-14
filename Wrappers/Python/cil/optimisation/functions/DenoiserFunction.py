#  Copyright 2019 United Kingdom Research and Innovation
#  Copyright 2019 The University of Manchester
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
# Authors:
# CIL Developers, listed at: https://github.com/TomographicImaging/CIL/blob/master/NOTICE.txt
# Jonah Loughlin, jonah.loughlin@stfc.ac.uk
# 
# References:
# Venkatakrishnan, S.V., Bouman, C.A. and Wohlberg, B., 2013, December. Plug-and-play priors for model based reconstruction. In 2013 IEEE global conference on signal and information processing (pp. 945-948). IEEE.
# Kamilov, U.S., Bouman, C.A., Buzzard, G.T. and Wohlberg, B., 2023. Plug-and-play methods for integrating physical and learned models in computational imaging: Theory, algorithms, and applications. IEEE Signal Processing Magazine, 40(1), pp.85-97.

from cil.optimisation.functions import Function
from cil.framework import DataContainer
import warnings
import numpy as np

try:
    from sirf.SIRF import DataContainer as SIRFDataContainer
except ImportError:
    pass


class DenoiserFunction(Function):
    def __init__(self, denoiser, device="cuda"):
        if not callable(denoiser):
            raise TypeError(f"denoiser must be callable, got {type(denoiser).__name__}")

        self.denoiser = denoiser
        super().__init__(L=None)

    def __call__(self, x):
        if not self._warned_call:
            warnings.warn(
                "DenoiserFunction does not define objective value; returning 0.0.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_call = True
        return 0.0

    def _denoise(self, x_array: np.ndarray, tau: float, **kwargs) -> np.ndarray:
        return self.denoiser(x_array, tau, **kwargs)

    def proximal(self, x: DataContainer | SIRFDataContainer, tau, out=None, **kwargs):
        x_array = (
            x.as_array()
        )  # using as_array() works for CIL and SIRF data containers

        if out is None:
            out = x.geometry.allocate(None)

        out.fill(self._denoise(x_array, tau, **kwargs))

        return out
