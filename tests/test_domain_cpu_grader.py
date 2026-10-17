import unittest
from tests.test_domain_bundle import BundleTests
from scripts.lfm_domain_cpu_grader import validate_bundle
from src.mixed_domain_pruning.calibration import canonical_hash


class GraderAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.fixture=BundleTests('test_complete')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.bundle=self.fixture.build()

    def reseal(self):
        self.bundle['bundle_sha256']=canonical_hash({k:v for k,v in self.bundle.items() if k!='bundle_sha256'})

    def test_complete(self): self.assertEqual(len(validate_bundle(self.bundle)),128)

    def test_missing(self):
        self.bundle['cases'].pop(); self.reseal()
        with self.assertRaises(ValueError): validate_bundle(self.bundle)

    def test_duplicate(self):
        self.bundle['cases'][1]=self.bundle['cases'][0]; self.reseal()
        with self.assertRaises(ValueError): validate_bundle(self.bundle)

    def test_tampered_test(self):
        self.bundle['cases'][0]['example']['raw']['test']='tamper'; self.reseal()
        with self.assertRaises(ValueError): validate_bundle(self.bundle)

    def test_cross_domain(self):
        self.bundle['domain']='coding'; self.reseal()
        with self.assertRaises(ValueError): validate_bundle(self.bundle)

if __name__=='__main__': unittest.main()
