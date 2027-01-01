# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest

from swift.loss_scale.utils import calculate_loss_scale


class TestCalculateLossScaleNoMutation(unittest.TestCase):

    def test_scalar_query_loss_scale_not_mutated(self):
        query_loss_scale_map = {'hello': 0.5, 'world': 2.0}
        parts, weights = calculate_loss_scale(
            'hello world', 'response', {' Thought:': [1.]}, query_loss_scale_map)
        self.assertEqual(parts, ['response'])
        self.assertEqual(weights, [0.5])
        self.assertEqual(query_loss_scale_map, {'hello': 0.5, 'world': 2.0})

    def test_scalar_query_loss_scale_second_key(self):
        query_loss_scale_map = {'hello': 0.5, 'world': 2.0}
        parts, weights = calculate_loss_scale(
            'say world', 'response', {' Thought:': [1.]}, query_loss_scale_map)
        self.assertEqual(parts, ['response'])
        self.assertEqual(weights, [2.0])
        self.assertEqual(query_loss_scale_map, {'hello': 0.5, 'world': 2.0})

    def test_list_query_loss_scale_still_works(self):
        query_loss_scale_map = {'hello': [0.25]}
        parts, weights = calculate_loss_scale(
            'hello world', 'response', {' Thought:': [1.]}, query_loss_scale_map)
        self.assertEqual(parts, ['response'])
        self.assertEqual(weights, [0.25])
        self.assertEqual(query_loss_scale_map, {'hello': [0.25]})


if __name__ == '__main__':
    unittest.main()
