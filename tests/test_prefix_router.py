"""
Unit tests for Prefix Router and Load Balancers.
"""

import pytest
from adapt_runtime.router.prefix_router import PrefixAwareRouter
from adapt_runtime.router.load_balancer import (
    PrefixLocalityPolicy,
    WeightedLocalityPolicy,
    AdaptiveLoadBalancedPolicy,
)


def test_prefix_router_matching():
    router = PrefixAwareRouter()
    r1 = router.add_replica("replica_1")
    r2 = router.add_replica("replica_2")

    tokens = [101, 102, 103, 104, 105]
    router.register_prefix("replica_1", tokens)

    # Replica 1 should have 5 matching tokens
    m1, ratio1 = router.match_replica_prefix("replica_1", tokens)
    assert m1 == 5
    assert ratio1 == 1.0

    # Replica 2 should have 0
    m2, ratio2 = router.match_replica_prefix("replica_2", tokens)
    assert m2 == 0
    assert ratio2 == 0.0


def test_routing_policies():
    router = PrefixAwareRouter()
    r1 = router.add_replica("replica_1")
    r2 = router.add_replica("replica_2")

    tokens = [101, 102, 103]
    router.register_prefix("replica_1", tokens)

    # PrefixLocality should route to replica_1
    policy_locality = PrefixLocalityPolicy()
    selected_r, score = policy_locality.select_replica(router, tokens)
    assert selected_r.replica_id == "replica_1"

    # WeightedLocality should also select replica_1
    policy_weighted = WeightedLocalityPolicy()
    selected_w, _ = policy_weighted.select_replica(router, tokens)
    assert selected_w.replica_id == "replica_1"
