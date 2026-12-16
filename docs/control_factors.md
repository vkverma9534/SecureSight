## Control Factors
1. category_coverage_threshold
Controls the minimum cumulative proportion of observations that must be covered by retained categories.

Categories are ranked in descending order of occurrence frequency, and their cumulative appearance percentages are calculated. Categories are retained until the cumulative coverage reaches or exceeds the specified threshold. All remaining categories are mapped to -1.

This parameter allows the retention strategy to adapt to the frequency distribution of each feature rather than relying on an arbitrary number of categories.

2. min_category_frequency
Defines the minimum number of observations required for a category to be retained as an independent entity.

Categories occurring fewer times than the specified minimum frequency are grouped under the sentinel value (-1). This prevents the model from learning potentially unreliable entity-specific patterns from insufficient observations.

This parameter provides direct control over the minimum statistical support required for an entity to receive an independent representation.