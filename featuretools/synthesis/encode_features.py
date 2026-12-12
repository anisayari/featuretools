import logging
from numbers import Integral

import pandas as pd

from featuretools.utils.gen_utils import make_tqdm_iterator
from featuretools.variable_types.variable import Discrete

logger = logging.getLogger('featuretools')


def encode_features(feature_matrix, features, top_n=10, include_unknown=True,
                    to_encode=None, inplace=False, verbose=False):
    """Encode categorical features

        Args:
            feature_matrix (pd.DataFrame): Dataframe of features.
            features (list[PrimitiveBase]): Feature definitions in feature_matrix.
            top_n (int): Number of observed values to include, most frequent first.
            include_unknown (bool): Encode missing and remaining values as an unknown class.
                defaults to True
            to_encode (list[str]): List of feature names to encode.
                features not in this list are unencoded in the output matrix
                defaults to encode all necessary features.
            inplace (bool): Encode feature_matrix in place. Defaults to False.
            verbose (str): Print progress info.

        Returns:
            (pd.Dataframe, list) : encoded feature_matrix, encoded features

        Raises:
            ValueError: If the limit is invalid, input columns repeat, or generated
                column names would overwrite other data.

        Ties are broken by descending category order. Unobserved categories are
        skipped. A limit of zero encodes only the optional unknown indicator.

        Example:
            .. ipython:: python
                :suppress:

                from featuretools.tests.testing_utils import make_ecommerce_entityset
                import featuretools as ft
                es = make_ecommerce_entityset()

            .. ipython:: python

                f1 = ft.Feature(es["log"]["product_id"])
                f2 = ft.Feature(es["log"]["purchased"])
                f3 = ft.Feature(es["log"]["value"])

                features = [f1, f2, f3]
                ids = [0, 1, 2, 3, 4, 5]
                feature_matrix = ft.calculate_feature_matrix(features, es,
                                                             instance_ids=ids)

                fm_encoded, f_encoded = ft.encode_features(feature_matrix,
                                                           features)
                f_encoded

                fm_encoded, f_encoded = ft.encode_features(feature_matrix,
                                                           features, top_n=2)
                f_encoded

                fm_encoded, f_encoded = ft.encode_features(feature_matrix, features,
                                                           include_unknown=False)
                f_encoded

                fm_encoded, f_encoded = ft.encode_features(feature_matrix, features,
                                                           to_encode=['purchased'])
                f_encoded
    """
    if isinstance(top_n, bool) or not isinstance(top_n, Integral) or top_n < 0:
        raise ValueError("top_n must be a non-negative integer")
    if not feature_matrix.columns.is_unique:
        raise ValueError("Feature matrix columns must be unique")

    features = list(features)
    feature_names = set()
    for feature in features:
        for name in feature.get_feature_names():
            if name not in feature_matrix.columns:
                raise AssertionError("Feature %s not found in feature matrix" % name)
            feature_names.add(name)

    extra_columns = [col for col in feature_matrix.columns if col not in feature_names]
    passthrough = set(extra_columns)
    encoded = []
    plans = []
    reserved = set(feature_matrix.columns)

    # Resolve all output names before changing data, including in-place calls.
    def reserve(feature):
        name = feature.get_name()
        if name in reserved:
            raise ValueError("Encoded feature column already exists: %s" % name)
        reserved.add(name)
        encoded.append(feature)
        return name

    iterator = features
    if verbose:
        iterator = make_tqdm_iterator(iterable=features,
                                      total=len(features),
                                      desc="Encoding pass 1",
                                      unit="feature")
    for feature in iterator:
        if feature.number_output_features > 1:
            logger.warning("Feature %s has multiple columns and will not be encoded.", feature)
            passthrough.update(feature.get_feature_names())
            encoded.append(feature)
            continue

        source = feature.get_name()
        if not issubclass(feature.variable_type, Discrete):
            encoded.append(feature)
            continue
        if to_encode is not None and source not in to_encode:
            passthrough.add(source)
            encoded.append(feature)
            continue

        # pandas 2 changed the default names returned by value_counts(). Give
        # both axes internal names, independent of user labels such as "count".
        counts = feature_matrix[source].value_counts()
        counts = counts[counts > 0].rename_axis("category").reset_index(name="frequency")
        ranked = counts.sort_values(["frequency", "category"], ascending=False)
        labels = ranked["category"].head(top_n).tolist()
        targets = [reserve(feature == value) for value in labels]
        unknown = None
        if include_unknown:
            unknown = reserve(feature.isin(labels).NOT().rename(source + " is unknown"))
        plans.append((source, labels, targets, unknown))

    matrix = feature_matrix if inplace else feature_matrix.copy()
    for source, labels, targets, unknown in plans:
        values = matrix[source]
        for label, target in zip(labels, targets):
            matrix[target] = values.eq(label).fillna(False).astype(int)
        if unknown is not None:
            matrix[unknown] = (~values.isin(labels)).astype(int)
        matrix.drop(source, axis=1, inplace=True)

    columns = [name for feature in encoded for name in feature.get_feature_names()]
    result = matrix.reindex(columns=columns + extra_columns)
    iterator = result.columns
    if verbose:
        iterator = make_tqdm_iterator(iterable=result.columns,
                                      total=len(result.columns),
                                      desc="Encoding pass 2",
                                      unit="feature")
    for name in iterator:
        if name in passthrough:
            continue
        try:
            result[name] = pd.to_numeric(result[name], errors='raise')
        except (TypeError, ValueError):
            pass

    return result, encoded
