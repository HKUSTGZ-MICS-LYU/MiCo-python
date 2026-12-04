"""End-to-end parity of the PyTorch Needle port against the reference engine.

This is the strongest check available without JAX: the engine forces ``<think>``
and then generates its ``reasoning`` freely, so the reasoning string is raw model
output and must match character for character.  It requires three artifacts that
are not in git:

* ``data/needle/needle3.cact`` — via ``python examples/needle_fetch.py``
* ``data/needle/tokenizer/tokenizer.model`` — same command
* ``project/tests/data/needle/oracle.json`` — via ``python examples/needle_oracle.py``

so the whole module skips when any of them is unavailable.  The full seven-case
run takes a few minutes because the port re-forwards the whole sequence for every
generated token; the test keeps to the fast cases.
"""

import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

ARCHIVE = os.path.join(REPO, "data", "needle", "needle3.cact")
TOKENIZER = os.path.join(REPO, "data", "needle", "tokenizer", "tokenizer.model")
ORACLE = os.path.join(REPO, "project", "tests", "data", "needle", "oracle.json")

#: Kept small so the test stays near a minute.  These cover a single call, two
#: calls in order, a numeric argument and an enum argument.
FAST_CASES = "single_call,two_calls,brightness,enum_arg"


def _missing():
    return [p for p in (ARCHIVE, TOKENIZER, ORACLE) if not os.path.exists(p)]


class TestEngineParity(unittest.TestCase):
    @unittest.skipIf(_missing(), f"missing artifacts: {_missing()}")
    def test_reasoning_matches_the_engine(self):
        from examples.needle_parity import compare

        rc = compare(ARCHIVE, ORACLE, only=FAST_CASES)
        self.assertEqual(
            rc, 0,
            "greedy reasoning diverged from the engine on at least one case; "
            "run `python examples/needle_parity.py --skip long_context` for detail")


class TestNumpyReferenceAgreement(unittest.TestCase):
    """The numpy reference must agree with the engine-validated torch port.

    ``needle_ref.py`` is an independent second implementation, so agreement is
    much stronger evidence than either alone.  It is also the oracle behind the
    tiny C fixture, which is why a divergence here must fail loudly rather than
    be discovered later through a mysterious C mismatch.
    """

    @unittest.skipUnless(os.path.exists(ARCHIVE), "needle3.cact not downloaded")
    @unittest.skipUnless(os.path.exists(os.path.join(REPO, "needle_ref.py")),
                         "needle_ref.py not present")
    def test_numpy_reference_agrees_with_torch_port(self):
        import numpy as np
        import torch

        from MiCoCact import CactArchive
        from models.Needle import SimpleAttentionNetwork
        from needle_ref import NeedleRef

        ids = [2, 10, 20, 30, 40]
        archive = CactArchive(ARCHIVE)
        ref = NeedleRef(archive).forward(np.asarray(ids))

        model = SimpleAttentionNetwork.from_archive(ARCHIVE).eval()
        with torch.no_grad():
            port = model(torch.tensor([ids]), quant=True)[0].numpy()

        self.assertEqual(ref.shape, port.shape)
        for pos in range(ref.shape[0]):
            a, b = ref[pos].astype(np.float64), port[pos].astype(np.float64)
            cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            self.assertGreater(
                cosine, 0.999,
                f"position {pos}: numpy reference and torch port cosine {cosine:.6f}; "
                f"models/Needle.py is engine-validated, so needle_ref.py is suspect")


if __name__ == "__main__":
    unittest.main()
