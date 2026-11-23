"""Explicit unordered old-value assertions for nondeterministic warp ordering."""
from collections import Counter
def verify_unordered(actual,regions):
    for region in regions:
        lo=region['base_word'];expected=region['expected']
        if Counter(actual[lo:lo+len(expected)])!=Counter(expected):
            raise ValueError('Atomic unordered output differs from expected multiset: '+region['name'])
