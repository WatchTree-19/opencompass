import random

import pandas as pd

from opencompass.summarizers.subjective.compass_arena_bradley_terry import \
    compute_bootstrap_style_control


def _matches(n=60):
    rnd = random.Random(1)
    models = ['model_x', 'model_y', 'model_z']
    rows = []
    for _ in range(n):
        a, b = rnd.sample(models, 2)
        metadata = {}
        for side in ('a', 'b'):
            metadata[f'sum_assistant_tokens_{side}'] = rnd.randint(50, 500)
            metadata[f'header_count_{side}'] = rnd.randint(0, 3)
            metadata[f'list_count_{side}'] = rnd.randint(0, 5)
            metadata[f'bold_count_{side}'] = rnd.randint(0, 4)
        rows.append({
            'model_a': a,
            'model_b': b,
            'winner': rnd.choice(['model_a', 'model_b', 'tie']),
            'conv_metadata': metadata,
            'group': 'default',
        })
    return pd.DataFrame(rows)


def test_style_control_bootstrap_is_reproducible():
    # The same matches must give the same intervals, and so the same
    # ranking_ub, every time the leaderboard is recomputed.
    matches = _matches()
    first, _ = compute_bootstrap_style_control(df=matches,
                                               num_round=20,
                                               control_variables=['group'],
                                               num_cpu=1)
    second, _ = compute_bootstrap_style_control(df=matches,
                                                num_round=20,
                                                control_variables=['group'],
                                                num_cpu=1)

    pd.testing.assert_frame_equal(first.quantile([0.025, 0.975]),
                                  second.quantile([0.025, 0.975]))
