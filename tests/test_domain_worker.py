import unittest
from scripts.lfm_domain_worker import verify_prepared, schedule
from src.mixed_domain_pruning.calibration import canonical_hash, token_hash
from src.mixed_domain_pruning.domain_screen import select_examples


class DomainWorkerTests(unittest.TestCase):
    def test_rotation(self):
        conditions=["unpruned","replaceability","reap","least_frequency"]
        pairs=list(schedule(conditions))
        self.assertEqual(len(pairs),128)
        self.assertEqual(len(set(pairs)),128)
        self.assertEqual([pairs[i*4][1] for i in range(4)],conditions)

    def test_prepared_integrity(self):
        config={"model_revision":"a"*40}
        blocks=[[1]*1028 for _ in range(512)]
        examples=select_examples("math","a"*40,"test",[{"id":i,"prompt":"Q"} for i in range(32)])
        p={"domain":"math","protocol_sha256":canonical_hash(config),"model_revision":"a"*40,
           "blocks":blocks,"block_sha256":[token_hash(b) for b in blocks],"evaluation":examples}
        self.assertTrue(verify_prepared(p,config,"math"))
        p["evaluation"][0]["example"]["prompt"]="changed"
        with self.assertRaises(ValueError): verify_prepared(p,config,"math")


if __name__=="__main__": unittest.main()
